"""Entries for nodes/ltx_fused_block.py: a whole LTX-2.5 video block without the small kernels in between. Same bits.

Next to patch 13's fp16 GEMM (k loops untouched, x packed already, a bias allowed):
- kind 0: the plain product. q, k and v are one [12288, 4096] weight in packed form, so x is repacked and read once.
- gfx906_ltx_gates: to_gate_logits (32 columns) from the same packed x. rocBLAS did it, which adds one product at a time
  (v_fma_mix_f32, low half first) where patch 13 adds pairs (v_dot2_f32_f16): other bits, so a kernel of its own in that order.
- kind 1: GELU (tanh) of the product, written as the next GEMM's packed x.
- kind 2, 3: x += gate * result, one gate row per latent frame. 2 rounds as addcmul_, 3 as out * gate followed by add_.
Next to patch 16's attention:
- gfx906_ltx_norm_rope: the RMS norm over all heads (PyTorch's sums, in its order: 256 threads, 4 values each at a time),
  then the split-half rope and patch 16's repacking of q or k in the same pass as the scaling.
- gfx906_ltx_attn: patch 16's kernel on those, v read with a row stride, every head times its gate, out in patch 13's x layout.
Derived from the text of patches 13 and 16, so it follows changes there. Runs after patches 13, 16 and 18.
"""
import re

ROOT = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/"


def sub(s, *pairs):
    for a, b in pairs:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    return s


def block(s, start):
    assert s.count(start) == 1, (s.count(start), start)
    i = s.index(start)
    return s[i:s.index("\n}\n", i) + 3]


GELU = r'''    // 64 columns at a time through 4 KB a wave: with 8 KB a wave the LDS would hold four groups a CU instead of six
    const float acc[R * C] = {LIST_ACC};
    uint4* o = out + ((int64_t)g * KSo + b * 64) * (R / 4) + h * T;
#pragma unroll
    for (int j = 0; j < C; ++j) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float a = __half2float(__float2half(acc[i * C + j])), a3 = a * a * a;
            L[wv][i][lane] = __half_as_ushort(__float2half(0.5f * a * (1.f + tanhf(GELU_BETA * (a + 0.044715f * a3)))));
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");   // a wave reads back only what it wrote itself
#pragma unroll
        for (int q = 0; q < 4; ++q) { const int p = lane + 64 * q, r = p & 31, c = p >> 5; if (!small || r < T) o[(j * 8 + c) * 32 + r] = *(const uint4*)&L[wv][r][c * 8]; }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
}
'''

RES = r'''    int ln = lane; asm volatile("" : "+v"(ln));   // 84 VGPRs, as in patch 18
    const float acc[R * C] = {LIST_ACC};
    const int m0 = g * R + h * T, rows = min(M - m0, small ? T : R), f0 = m0 / P, next = (f0 + 1) * P - m0;   // a tile touches two frames at most
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const int n = (b * C + j) * 64 + ln; const float bv = bias ? __half2float(bias[n]) : 0.f;
        const __half* gp = gate + (int64_t)f0 * gstride + n; const float g0 = __half2float(*gp), g1 = next < rows ? __half2float(gp[gstride]) : g0;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            int k = i; asm volatile("" : "+s"(k));
            if (k >= rows) continue;
            __half* p = x + (int64_t)(m0 + i) * N + n; float t = __half2float(__float2half(bias ? acc[i * C + j] + bv : acc[i * C + j])) * (k < next ? g0 : g1);
            if (twice) t = __half2float(__float2half(t));
            float v = __half2float(*p) + t; asm volatile("" : "+v"(v));   // rounded to fp32 first, as PyTorch's kernels do
            *p = __float2half(v);
            if (i % 8 == 7) asm volatile("" ::: "memory");   // not all 64 loads at once: registers
        }
    }
}
'''

KERNEL = "__global__ void __launch_bounds__(64 * NW)\nsg_kernel("


def gemm(s):
    k = block(s, KERNEL)
    head = k[:k.index("    const float acc[R * C] = ")]
    wv = ("wv = threadIdx.x >> 6;", "wv = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 6));")
    gelu = sub(head, ("sg_kernel(", "ltx_gelu_kernel("), ("const __half* bias, __half* out,", "uint4* out, int KSo,"), wv,
               ("    const int lane = ", "    __shared__ __align__(16) uint16_t L[NW][R][64];\n    const int lane = ")) + GELU
    res = sub(head, ("sg_kernel(", "ltx_res_kernel("), wv,
              ("const __half* bias, __half* out,", "const __half* bias, const __half* gate, int gstride, int P, int twice, __half* x,")) + RES
    return r'''// ---- LTX-2.5 blocks (mi50-engine patch 20) ----
#define GELU_BETA ((float)(1.41421356237309504880 * 1.12837916709551257390 * 0.5f))
''' + gelu + res + r'''
// 64 rows x GW gates a wave: 8 from some 7700 rows on, where the waves fill the card, 4 below (3072 rows 0.35 -> 0.24 ms). px: pack_x's layout, w [32, K], out [M, 32]. K a multiple of 64.
template <int GW>
__global__ void __launch_bounds__(64) ltx_gate_kernel(const uint4* __restrict__ px, const uint4* __restrict__ w, const __half* __restrict__ bias, __half* __restrict__ out, int M, int KC, int KSx) {
    const int lane = threadIdx.x, j0 = blockIdx.y * GW, m = blockIdx.x * 64 + lane; const int64_t at = (int64_t)(m >> 5) * KSx * 8 + (m & 31);
    const bool live = m < M; float acc[GW] = {};
    for (int c = 0; c < KC; c += 8) {
        uint4 xv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) xv[u] = live ? px[at + (c + u) * 32] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t xw[4] = {xv[u].x, xv[u].y, xv[u].z, xv[u].w};
#pragma unroll
            for (int j = 0; j < GW; ++j) {
                const uint4 wv = w[(j0 + j) * KC + c + u]; const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc[j] = __builtin_fmaf((float)__builtin_bit_cast(_Float16, (uint16_t)xw[q]), (float)__builtin_bit_cast(_Float16, (uint16_t)ww[q]), acc[j]);
                    acc[j] = __builtin_fmaf((float)__builtin_bit_cast(_Float16, (uint16_t)(xw[q] >> 16)), (float)__builtin_bit_cast(_Float16, (uint16_t)(ww[q] >> 16)), acc[j]);
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int j = 0; j < GW; ++j) { float v = acc[j] + __half2float(bias[j0 + j]); asm volatile("" : "+v"(v)); out[(int64_t)m * 32 + j0 + j] = __float2half(v); }
}
extern "C" int gfx906_ltx_gates(const void* px, const void* w, const void* bias, void* out, int M, int K, void* stream) {
    if (M <= 0 || K <= 0 || K % 64 || !bias) return -2;
    auto d = sg_dims(M, 64, K);
    auto st = (hipStream_t)stream; const int G = cdiv(M, 64);
    if (G > 120) ltx_gate_kernel<8><<<dim3(G, 4), 64, 0, st>>>((const uint4*)px, (const uint4*)w, (const __half*)bias, (__half*)out, M, d.KC, d.KSx);
    else ltx_gate_kernel<4><<<dim3(G, 8), 64, 0, st>>>((const uint4*)px, (const uint4*)w, (const __half*)bias, (__half*)out, M, d.KC, d.KSx);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
extern "C" int64_t gfx906_ltx_w_group(int K) { return (int64_t)sg_dims(1, 128, K).KSw * C * 1024; }   // bytes of 64 * C packed columns
extern "C" int gfx906_ltx_pack_w(const void* w, void* pw, int N, int K, void* stream) {
    if (N <= 0 || K <= 0 || N % (64 * C) || K % 8) return -2;
    auto d = sg_dims(1, N, K); pack_w<<<dim3(cdiv(d.KSw, 8), d.B), 256, 0, (hipStream_t)stream>>>((const uint4*)w, (uint4*)pw, N, d.KC, d.KSw);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
// kind: 0 plain, 1 gelu into a packed x, 2 and 3 residual with a gate row per P rows
extern "C" int gfx906_ltx_gemm(const void* px, const void* pw, const void* bias, void* out, int M, int N, int K, int kind, const void* gate, int gstride, int P, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || N % (64 * C) || K % 8 || kind < 0 || kind > 3 || (kind == 1 && bias) || (kind > 1 && (!gate || P < R))) return -2;
    auto d = sg_dims(M, N, K); auto st = (hipStream_t)stream;
    const int tn = cdiv(d.B, C * NW), s = tail_blocks(d.G, tn), tm = d.G - s, grid = (tm + s * (R / T)) * tn;   // as patch 13
    const uint32_t *x = (const uint32_t*)px, *w = (const uint32_t*)pw; const __half* bi = (const __half*)bias;
    if (kind == 0) sg_kernel<<<grid, 64 * NW, 0, st>>>(x, w, bi, (__half*)out, M, N, d.loops, d.KSx, d.KSw, tm);
    else if (kind == 1) ltx_gelu_kernel<<<grid, 64 * NW, 0, st>>>(x, w, (uint4*)out, sg_dims(M, 64, N).KSx, M, N, d.loops, d.KSx, d.KSw, tm);
    else ltx_res_kernel<<<grid, 64 * NW, 0, st>>>(x, w, bi, (const __half*)gate, gstride, P, kind == 3, (__half*)out, M, N, d.loops, d.KSx, d.KSw, tm);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
'''


ATTN = r'''
// x [M rows, stride] holds 32 heads of 128 at every row. First 1 / rms of every row, the sum of squares exactly as PyTorch's
// vectorized_layer_norm_kernel makes it: 256 threads, 4 values each at a time, then lanes, then waves. Separate from the packing:
// a row's 32 heads go to 32 places megabytes apart, and one pass that wrote them row by row took 2.2 ms instead of 0.8.
__global__ void __launch_bounds__(256) ltx_row_rms(const __half* __restrict__ x, int stride, float* __restrict__ out, float eps) {
    __shared__ float S[4];
    const int t = threadIdx.x, row = blockIdx.x; const ushort4* xv = (const ushort4*)(x + (int64_t)row * stride);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const ushort4 d = xv[t + 256 * i];
        const float a = __half2float(__ushort_as_half(d.x)), b = __half2float(__ushort_as_half(d.y)), c = __half2float(__ushort_as_half(d.z)), e = __half2float(__ushort_as_half(d.w));
        s = s + a * a; s = s + b * b; s = s + c * c; s = s + e * e;
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s = s + __shfl_down(s, o, 64);
    if ((t & 63) == 0) S[t >> 6] = s;
    __syncthreads();
    if (t == 0) out[row] = rsqrtf(((S[0] + S[2]) + (S[1] + S[3])) / 4096.f + eps);
}
// One head of a tile of 128 rows or 64 keys: norm, split-half rope (dims 8c..8c+7 with those 64 further), patch 16's layouts.
template <bool KEYS, bool ROPE>
__global__ void __launch_bounds__(256) ltx_norm_rope(const __half* __restrict__ x, int stride, const float* __restrict__ rms, const u4* __restrict__ gamma, const uint4* __restrict__ freqs, u4* __restrict__ out, int M, int NT_) {
    const int h = blockIdx.x, tile = blockIdx.y; constexpr int ROWS = KEYS ? 64 : 128;
#pragma unroll
    for (int it = 0; it < ROWS * 8 / 256; ++it) {
        const int id = threadIdx.x + 256 * it, lr = id >> 3, c = id & 7, row = tile * ROWS + lr;
        if (row >= M) break;
        const u4* xr = (const u4*)(x + (int64_t)row * stride) + h * 16 + c; const u4* gr = gamma + h * 16 + c; const float r = rms[row];
        const u4 xa = xr[0], xb = xr[8], ga = gr[0], gb = gr[8];
        const uint32_t xs[2][4] = {{xa.x, xa.y, xa.z, xa.w}, {xb.x, xb.y, xb.z, xb.w}}, gs[2][4] = {{ga.x, ga.y, ga.z, ga.w}, {gb.x, gb.y, gb.z, gb.w}};
        _Float16 v[2][8]; uint32_t o[2][4];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t xw = (uint16_t)(xs[p][i >> 1] >> (16 * (i & 1))), gw = (uint16_t)(gs[p][i >> 1] >> (16 * (i & 1)));
                float y = (float)__builtin_bit_cast(_Float16, gw) * (r * (float)__builtin_bit_cast(_Float16, xw));
                asm volatile("" : "+v"(y)); v[p][i] = (_Float16)y;   // fp32 first, as PyTorch: or v_fma_mixlo_f16 rounds once
            }
        if (ROPE) {   // freqs: [row][head][64 pairs][2][2]; in fp16, the first product fused, as Triton compiles apply_rope_kernel
            const uint4* f = freqs + ((int64_t)row * 32 + h) * 32 + c * 4;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 w = f[q]; const uint32_t fw[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const int i = 2 * q + z; const _Float16 a = v[0][i], b = v[1][i];
                    const _Float16 f0 = __builtin_bit_cast(_Float16, (uint16_t)fw[2 * z]), f1 = __builtin_bit_cast(_Float16, (uint16_t)(fw[2 * z] >> 16)),
                                   f2 = __builtin_bit_cast(_Float16, (uint16_t)fw[2 * z + 1]), f3 = __builtin_bit_cast(_Float16, (uint16_t)(fw[2 * z + 1] >> 16));
                    v[0][i] = ROPE_OP(f0, a, f1, b); v[1][i] = ROPE_OP(f2, a, f3, b);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) o[p][i] = __builtin_bit_cast(uint16_t, v[p][2 * i]) | (uint32_t)__builtin_bit_cast(uint16_t, v[p][2 * i + 1]) << 16;
        // NT_: tiles of a head, see sg_pack_kv and sg_pack_q
        const int64_t at = KEYS ? ((int64_t)h * NT_ + tile) * 1024 + (lr >> 4) * 256 + (lr & 15) : ((int64_t)h * NT_ + tile) * 2048 + lr;
        const int st = KEYS ? 16 : 128;
        out[at + c * st] = make_uint4(o[0][0], o[0][1], o[0][2], o[0][3]); out[at + (c + 8) * st] = make_uint4(o[1][0], o[1][1], o[1][2], o[1][3]);
    }
}
// rms: scratch, M floats. keys: tiles of 64 keys in front of tmp; else the queries, behind k and v (the places of gfx906_attn_sg)
extern "C" int gfx906_ltx_norm_rope(const void* x, int stride, const void* gamma, const void* freqs, void* rms, void* tmp, int M, int SK, int keys, float eps, void* stream) {
    hipStream_t st = (hipStream_t)stream; const int T = (SK + 63) / 64, G = (M + 127) / 128;
    u4* out = (u4*)((char*)tmp + (keys ? 0 : 2 * ((int64_t)32 * T * 16384 + 4096)));
    ltx_row_rms<<<dim3(M), 256, 0, st>>>((const __half*)x, stride, (float*)rms, eps);
#define GO(K_, R_) ltx_norm_rope<K_, R_><<<dim3(32, keys ? T : G), 256, 0, st>>>((const __half*)x, stride, (const float*)rms, (const u4*)gamma, (const uint4*)freqs, out, M, keys ? T : G)
    if (keys) { if (freqs) GO(true, true); else GO(true, false); } else { if (freqs) GO(false, true); else GO(false, false); }
#undef GO
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
extern "C" int gfx906_ltx_attn(const void* v, int vstride, const void* gates, void* px, void* tmp, int SQ, int SK, int H, int KSo, float scale, void* stream) {
    const int T = (SK + 63) / 64, G = (SQ + 127) / 128; hipStream_t st = (hipStream_t)stream;
    if (vstride % 8 || !gates) return -2;
    char *pk = (char*)tmp, *pv = pk + (int64_t)H * T * 16384 + 4096, *pq = pv + (int64_t)H * T * 16384 + 4096;
    ltx_pack_v<<<dim3(H, T), 256, 0, st>>>((const u4*)v, (u4*)pv, vstride / 8, SK, T);
    ltx_attn<<<dim3(G * H), 256, 0, st>>>((const uint32_t*)pq, (const uint32_t*)pk, (const uint32_t*)pv, (__half*)px, (const __half*)gates, SQ, SK, H, scale, T, G, KSo, sg_order(H, SK));
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
'''


def attention(s, rope="fma0"):
    op = {"fma0": "__builtin_fmaf16(f, a, (_Float16)((g) * (b)))", "fma1": "__builtin_fmaf16(g, b, (_Float16)((f) * (a)))"}[rope]
    pv = sub(block(s, "__global__ void __launch_bounds__(256) sg_pack_v2("), ("sg_pack_v2(", "ltx_pack_v("),
             ("const u4* __restrict__ vp, const u4* __restrict__ v,", "const u4* __restrict__ v,"), ("int P, int SK, int H, int NT_", "int VS, int SK, int NT_"),
             (" const u4* s = key < P ? vp : v;", ""), ("s[((int64_t)(key < P ? key : key - P) * H + h) * 16 + c]", "v[(int64_t)key * VS + h * 16 + c]"))
    at = block(s, "__global__ void __launch_bounds__(256) sg_attn(")
    at = sub(at, ("sg_attn(", "ltx_attn("), ("__half* __restrict__ out, int SQ,", "__half* __restrict__ out, const __half* __restrict__ gates, int SQ,"))
    at, n = re.subn(r"__float2half\((a\d+) \* rcp\)", r"gated(\1 * rcp, gv)", at)
    assert n == 64, n
    at, n = re.subn(r"(const int rr = g \* 128 \+ lane \+ (?:0|64)), st = ", r"\1; const float gv = __half2float(gates[(int64_t)rr * H + h]); const int st = ", at)
    assert n == 2, n
    return r'''// ---- LTX-2.5 blocks (mi50-engine patch 20) ----
#define ROPE_OP(f, a, g, b) ''' + op + r'''
static __device__ __forceinline__ __half gated(float v, float g) { return __float2half(__half2float(__float2half(v)) * g); }
''' + pv + at + ATTN


if __name__ == "__main__":
    for name, needs, derive in (("fp16_gemm.cu", "gfx906_f16_gemm_sg_px", gemm), ("hip_attn.cu", "gfx906_attn_sg_packed", attention)):
        p = ROOT + "arch/gfx906/kernels/" + name
        s = open(p).read()
        assert needs in s and "gfx906_ltx" not in s, name
        open(p, "w").write(s + "\n" + derive(s))
    print("20: LTX-2.5 block kernels")
