# The kernel of nodes/ltx_text_projection_gpu.py for 48 tokens and more (the Triton one in the node stays for fewer).
# One dot product has 188160 terms, added one after another as the CPU does; 712 tokens: 873 -> 366 ms for the video half.
import subprocess

D = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/arch/gfx906/kernels/"
SRC = r'''// x [M, K] fp32, w [N, K] bf16, bias [N] bf16 -> out [M, N] fp32 with the CPU's rounding: four lane sums (k = 4j + l), each
// a chain of separately rounded products and additions, then ((l0 + l1) + l2) + l3, then bias + sum.
// x goes through scalar registers: a wave takes R rows and 64 columns, a lane reads 8 of its column's weights at a time.
#include <hip/hip_runtime.h>
#include <cstdint>
#pragma clang fp contract(off)
#define R 7   // rows a wave: the most without spilling scalar registers
typedef __attribute__((address_space(4))) const float* cfp;
// weights of 64 columns side by side: [tile][K / 8][64 columns][8 weights]. In the file's layout a wave's lanes read 376 KB apart.
__global__ void __launch_bounds__(64) lin4_pack(const uint4* w, uint4* pw, int K8, int J) {
    const int t = threadIdx.x; const uint4* s = w + (int64_t)(blockIdx.y * 64 + t) * K8; uint4* d = pw + ((int64_t)blockIdx.y * K8) * 64 + t;
    for (int j = blockIdx.x * J; j < (blockIdx.x + 1) * J && j < K8; ++j) d[(int64_t)j * 64] = s[j];
}
__global__ void __launch_bounds__(64) lin4(const float* x, const uint4* w, const uint16_t* bias, float* out, int M, int N, int K) {
    const int n = blockIdx.y * 64 + threadIdx.x, m0 = blockIdx.x * R;
    float a[R][4] = {};
    const uint4* wn = w + (int64_t)blockIdx.y * (K / 8) * 64 + threadIdx.x;
    cfp xs[R];
#pragma unroll
    for (int r = 0; r < R; ++r) xs[r] = (cfp)(x + (int64_t)(m0 + r < M ? m0 + r : M - 1) * K);
    for (int j = 0; j < K / 8; ++j) {
        const uint4 q = wn[(int64_t)j * 64]; const uint32_t v[4] = {q.x, q.y, q.z, q.w};
        float f[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { f[2 * i] = __builtin_bit_cast(float, v[i] << 16); f[2 * i + 1] = __builtin_bit_cast(float, v[i] & 0xffff0000u); }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < 8; ++i) { const float p = xs[r][8 * j + i] * f[i]; a[r][i & 3] = a[r][i & 3] + p; }
    }
    const float b = bias ? __builtin_bit_cast(float, (uint32_t)bias[n] << 16) : 0.f;
#pragma unroll
    for (int r = 0; r < R; ++r) if (m0 + r < M) {
        float s = ((a[r][0] + a[r][1]) + a[r][2]) + a[r][3];
        if (bias) s = b + s;
        out[(int64_t)(m0 + r) * N + n] = s;
    }
}
// pw: scratch for S columns (a multiple of 64), S * K * 2 bytes
extern "C" int gfx906_lin4(const void* x, const void* w, const void* bias, void* out, void* pw, int M, int N, int K, int S, void* stream) {
    if (N % 64 || K % 8 || S % 64 || S < 64) return -1;
    auto st = (hipStream_t)stream;
    for (int n = 0; n < N; n += S) {
        const int c = N - n < S ? N - n : S;
        lin4_pack<<<dim3((K / 8 + 63) / 64, c / 64), 64, 0, st>>>((const uint4*)w + (int64_t)n * (K / 8), (uint4*)pw, K / 8, 64);
        lin4<<<dim3((M + R - 1) / R, c / 64), 64, 0, st>>>((const float*)x, (const uint4*)pw, bias ? (const uint16_t*)bias + n : nullptr, (float*)out + n, M, N, K);
    }
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
'''
open(D + "ltx_text_projection.cu", "w").write(SRC)
subprocess.run(["hipcc", "-O3", "-std=c++17", "-ffp-contract=off", "--offload-arch=gfx906", "-shared", "-fPIC",
                D + "ltx_text_projection.cu", "-o", D + "libgfx906_ltx_text_projection.so"], check=True)
print("built: libgfx906_ltx_text_projection.so")
