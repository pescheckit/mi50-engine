# The kernels of nodes/ltx_vae_fast.py (what runs between the convolutions of the LTX video VAE's decoder, and the
# opt-in Winograd transforms): written next to GPU-Tuning's and built here. -ffp-contract=off is needed for bit
# equality: no multiply and add may fuse that PyTorch rounds one by one.
import subprocess
D = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/arch/gfx906/kernels/"
SRC = '''// The small kernels of the LTX video VAE's decoder in fp32, merged; every add, multiply, division and exp is the one
// PyTorch's own kernels do, in the same order and each rounded on its own (build with -ffp-contract=off).
// Tensors are D frames of C planes of HW pixels, contiguous.
#include <hip/hip_runtime.h>
#include <cstdint>

template <int NP> __device__ __forceinline__ float taps(const float* const* p, int64_t o, float b) {
  float v = p[0][o];
  if (NP == 3) { v = v + p[1][o]; v = v + p[2][o]; v = v + b; }
  return v;
}

// y = silu(x / sqrt(mean_c(x^2) + 1e-8)), x = ((p0 + p1) + p2) + bias or p0.
// mean_c adds up in the order of PyTorch's reduce_kernel (ATen/native/cuda/Reduce.cuh) for a strided reduction with
// 128 threads a block, 4 outputs a vector and 4 accumulators a thread. Plain: accumulator a[c % 8] per thread y = c % 2
// and slot c / 2 % 4, slots added in order, then thread 0 + thread 1. G (512 channels and up with few outputs): the
// same inside each of 64 blocks k (c = y + 2 k + 128 j), then blocks of even and odd k added up apart, then together.
template <int NP, bool G> __global__ void k_ns(const float* p0, const float* p1, const float* p2, const float* b,
                                               float* y, int C, int HW, float f) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= HW) return;
  const float* p[3] = {p0, p1, p2};
  const int64_t o = (int64_t)blockIdx.y * C * HW + i;
  auto sq = [&](int c) {
    float v = taps<NP>(p, o + (int64_t)c * HW, NP == 3 ? b[c] : 0.f);
    if (NP == 3) y[o + (int64_t)c * HW] = v;
    return v * v;
  };
  float s;
  if (!G) {
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = 0; c < C; c += 8) {
#pragma unroll
      for (int j = 0; j < 8; j++) a[j] = a[j] + sq(c + j);
    }
    float t0 = ((a[0] + a[2]) + a[4]) + a[6], t1 = ((a[1] + a[3]) + a[5]) + a[7];
    s = t0 + t1;
  } else {
    float u[2] = {0, 0};
    for (int k = 0; k < 64; k++) {
      float t[2];
#pragma unroll
      for (int q = 0; q < 2; q++) {
        float a[4] = {0, 0, 0, 0};
        for (int j = 0; j < C / 128; j += 4) {
#pragma unroll
          for (int n = 0; n < 4; n++) a[n] = a[n] + sq(q + 2 * k + 128 * (j + n));
        }
        t[q] = ((a[0] + a[1]) + a[2]) + a[3];
      }
      u[k & 1] = u[k & 1] + (t[0] + t[1]);
    }
    s = u[0] + u[1];
  }
  float d = sqrtf(s * f + 1e-8f);
  const float* x = NP == 3 ? y : p0;
#pragma unroll 4
  for (int c = 0; c < C; c++) {
    float v = x[o + (int64_t)c * HW] / d;
    y[o + (int64_t)c * HW] = v / (1.f + expf(-v));
  }
}

// out = ((p0 + p1) + p2) + bias [+ r]
template <bool R> __global__ void k_sum(const float* p0, const float* p1, const float* p2, const float* b,
                                        const float* r, float* out, int C, int HW) {
  const float* p[3] = {p0, p1, p2};
  int64_t o = ((int64_t)blockIdx.z * C + blockIdx.y) * HW;
  float bc = b[blockIdx.y];
  for (int i = blockIdx.x * 1024 + threadIdx.x, n = 0; n < 4 && i < HW; n++, i += 256) {
    float v = taps<3>(p, o + i, bc);
    if (R) v = v + r[o + i];
    out[o + i] = v;
  }
}

// ((p0 + p1) + p2) + bias with the channels spread over time, height and width:
// SW = 0: b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3);  SW = 1: the last two swapped (unpatchify)
template <int NP> __global__ void k_shuf(const float* p0, const float* p1, const float* p2, const float* b, float* out, int C, int H,
                       int W, int s1, int s2, int s3, int drop, int sw, int CO, int64_t fs, int64_t cs) {
  const float* p[3] = {p0, p1, p2};
  int w = blockIdx.x * 256 + threadIdx.x, h = blockIdx.y, c = blockIdx.z % CO, fo = blockIdx.z / CO;
  if (w >= W * s3) return;
  int f = fo + drop, i1 = f % s1, i2 = h % s2, i3 = w % s3;
  int ci = ((c * s1 + i1) * s2 * s3) + (sw ? i3 * s2 + i2 : i2 * s3 + i3);
  int64_t o = (((int64_t)(f / s1) * C + ci) * H + h / s2) * W + w / s3;
  out[fo * fs + c * cs + (int64_t)h * W * s3 + w] = taps<NP>(p, o, NP == 3 ? b[ci] : 0.f);
}

// Winograd F(4x4, 3x3) in fp32 with points 0, +-A, +-B, infinity. Input and output transforms only; the products are
// 36 GEMMs. x: T frames of C planes H x W. V: [36][C][T * tiles], tiles row by row. Y: [36][C'][D * tiles].
#define A2 0.5f
#define B2 2.0f
#define A1 0.70710678118654752f
#define B1 1.41421356237309505f
#define A3 (A2 * A1)
#define B3 (B2 * B1)
__device__ __forceinline__ void bt(float* d, int s) {
  float d0 = d[0], d1 = d[s], d2 = d[2 * s], d3 = d[3 * s], d4 = d[4 * s], d5 = d[5 * s];
  float ea = d4 - B2 * d2, oa = A1 * (d3 - B2 * d1), eb = d4 - A2 * d2, ob = B1 * (d3 - A2 * d1);
  d[0] = (d0 * (A2 * B2) + d4) - (A2 + B2) * d2;
  d[s] = ea + oa; d[2 * s] = ea - oa; d[3 * s] = eb + ob; d[4 * s] = eb - ob;
  d[5 * s] = (d1 * (A2 * B2) + d5) - (A2 + B2) * d3;
}
__device__ __forceinline__ void at(const float* m, int s, float* y, int q) {
  float pa = m[s] + m[2 * s], na = m[s] - m[2 * s], pb = m[3 * s] + m[4 * s], nb = m[3 * s] - m[4 * s];
  y[0] = m[0] + pa + pb;
  y[q] = A1 * na + B1 * nb;
  y[2 * q] = A2 * pa + B2 * pb;
  y[3 * q] = A3 * na + B3 * nb + m[5 * s];
}
__global__ void k_in(const float* x, float* V, int T, int C, int H, int W, int nh, int nw) {
  int64_t tile = (int64_t)blockIdx.x * 256 + threadIdx.x, M = (int64_t)T * nh * nw;
  if (tile >= M) return;
  int c = blockIdx.y, tw = tile % nw, th = tile / nw % nh, t = tile / nw / nh;
  const float* p = x + ((int64_t)t * C + c) * H * W;
  float d[36];
  for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) {
    int h = th * 4 + i - 1, w = tw * 4 + j - 1;
    bool in = h >= 0 && h < H && w >= 0 && w < W;
    d[i * 6 + j] = in ? p[h * W + w] : 0.f;
  }
  for (int j = 0; j < 6; j++) bt(d + j, 6);
  for (int i = 0; i < 6; i++) bt(d + 6 * i, 1);
  for (int k = 0; k < 36; k++) V[(k * (int64_t)C + c) * M + tile] = d[k];
}
__global__ void k_out(const float* Y, const float* b, float* y, int D, int C, int H, int W, int nh, int nw) {
  int64_t tile = (int64_t)blockIdx.x * 256 + threadIdx.x, M = (int64_t)D * nh * nw;
  if (tile >= M) return;
  int c = blockIdx.y, tw = tile % nw, th = tile / nw % nh, t = tile / nw / nh;
  float m[36], u[24], o[16];
  for (int k = 0; k < 36; k++) m[k] = Y[(k * (int64_t)C + c) * M + tile];
  for (int j = 0; j < 6; j++) at(m + j, 6, u + j, 6);
  for (int i = 0; i < 4; i++) at(u + 6 * i, 1, o + 4 * i, 1);
  float* p = y + ((int64_t)t * C + c) * H * W;
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
    int h = th * 4 + i, w = tw * 4 + j;
    if (h < H && w < W) p[h * W + w] = o[i * 4 + j] + b[c];
  }
}

#define T256 dim3(256), 0, st
extern "C" {
int ltxvae_ns(const float* p0, const float* p1, const float* p2, const float* b, float* y, int D, int C, int HW,
              int G, hipStream_t st) {
  dim3 g((HW + 255) / 256, D);
  float f = (float)(1.0 / C);
  if (p1) {
    if (G) k_ns<3, true><<<g, T256>>>(p0, p1, p2, b, y, C, HW, f);
    else k_ns<3, false><<<g, T256>>>(p0, p1, p2, b, y, C, HW, f);
  } else {
    if (G) k_ns<1, true><<<g, T256>>>(p0, p1, p2, b, y, C, HW, f);
    else k_ns<1, false><<<g, T256>>>(p0, p1, p2, b, y, C, HW, f);
  }
  return (int)hipGetLastError();
}
int ltxvae_sum(const float* p0, const float* p1, const float* p2, const float* b, const float* r, float* out, int D,
               int C, int HW, hipStream_t st) {
  dim3 g((HW + 1023) / 1024, C, D);
  if (r) k_sum<true><<<g, T256>>>(p0, p1, p2, b, r, out, C, HW);
  else k_sum<false><<<g, T256>>>(p0, p1, p2, b, r, out, C, HW);
  return (int)hipGetLastError();
}
// DO: frames written (D * s1 - drop); fs, cs: elements between frames and between channels of the output
int ltxvae_shuf(const float* p0, const float* p1, const float* p2, const float* b, float* out, int DO, int C, int H,
                int W, int s1, int s2, int s3, int drop, int sw, int64_t fs, int64_t cs, hipStream_t st) {
  int CO = C / (s1 * s2 * s3);
  dim3 g((W * s3 + 255) / 256, H * s2, CO * DO);
  if (p1) k_shuf<3><<<g, T256>>>(p0, p1, p2, b, out, C, H, W, s1, s2, s3, drop, sw, CO, fs, cs);
  else k_shuf<1><<<g, T256>>>(p0, p1, p2, b, out, C, H, W, s1, s2, s3, drop, sw, CO, fs, cs);
  return (int)hipGetLastError();
}
int ltxvae_wino_in(const float* x, float* V, int T, int C, int H, int W, hipStream_t st) {
  int nh = (H + 3) / 4, nw = (W + 3) / 4;
  k_in<<<dim3(((int64_t)T * nh * nw + 255) / 256, C), dim3(256), 0, st>>>(x, V, T, C, H, W, nh, nw);
  return (int)hipGetLastError();
}
int ltxvae_wino_out(const float* Y, const float* b, float* y, int D, int C, int H, int W, hipStream_t st) {
  int nh = (H + 3) / 4, nw = (W + 3) / 4;
  k_out<<<dim3(((int64_t)D * nh * nw + 255) / 256, C), dim3(256), 0, st>>>(Y, b, y, D, C, H, W, nh, nw);
  return (int)hipGetLastError();
}
}
'''
open(D + "ltx_vae.cu", "w").write(SRC)
subprocess.run(["hipcc", "-O3", "-std=c++17", "-ffp-contract=off", "--offload-arch=gfx906", "-shared", "-fPIC",
                D + "ltx_vae.cu", "-o", D + "libgfx906_ltx_vae.so"], check=True)
print("built: libgfx906_ltx_vae.so")
