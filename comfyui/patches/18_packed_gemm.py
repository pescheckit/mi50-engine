"""Entries next to patch 13's fp16 GEMM for nodes/packed_weights.py: same kernel, same bits.

- gfx906_f16_pack_w: patch 13's weight repacking by itself, so a weight can stay packed on the card. With bf=1 it reads a
  bf16 weight and converts it on the way (bf16 -> fp32 -> fp16, round to nearest even, what torch does; checked for all
  65536 patterns), instead of a conversion kernel that writes 13 GB a step and a repacking that reads it back.
- gfx906_f16_gemm_sg_p: x against one packed weight, or against three of the same shape (q, k and v) in one dispatch:
  x is repacked once and the waves that run together share more of it. Every weight has its own output matrix.
- gfx906_f16_gemm_sg_px, for nodes/fused_block.py (2027-01-01): x is packed already, and the last stage of the kernel does what
  a small kernel did next: the SiLU gate, written as the next GEMM's packed x (needs gfx906_f16_pack_w_gate's weight), or
  x += gate * result with a clamp. Both stay at 84 VGPRs: at 85 a SIMD runs two waves instead of three, 8 % slower.
The other kernels are derived from patch 13's text here, so they follow changes there. Runs after patch 13.
"""
import re

ROOT = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/"


def sub(s, *pairs):
    for a, b in pairs:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    return s


def block(s, start):
    """A top-level definition: from its __global__ line up to the closing brace in column 0."""
    i = s.index(start)
    return s[i:s.index("\n}\n", i) + 3]


GATE = r'''    // The wave's first 64 columns are gates, the others the values they scale: fused_silu_gate.py's arithmetic, in the same roundings.
    const float acc[R * C] = {LIST_ACC};
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const float a = __half2float(__float2half(acc[i * C])), y = __half2float(__float2half(a / (1.f + expf(-a))));
        L[wv][i][lane] = __half_as_ushort(__float2half(y * __half2float(__float2half(acc[i * C + 1]))));
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");   // the wave reads back only what it wrote itself
    uint4* o = out + ((int64_t)g * KSo + b * 32) * (R / 4) + h * T;
#pragma unroll
    for (int q = 0; q < 4; ++q) { const int p = lane + 64 * q, r = p & 31, c = p >> 5; if (!small || r < T) o[c * 32 + r] = *(const uint4*)&L[wv][r][c * 8]; }
}
'''


RES = r'''    // x += gate * result, as addcmul_ does it (rounded to fp32, then to fp16; the asm keeps the compiler from making one rounding
    // of the two), then clamp_(-65504, 65504)
    int ln = lane; asm volatile("" : "+v"(ln));   // 84 VGPRs, as in the three-weight kernel
    const float acc[R * C] = {LIST_ACC};
    const float lim = clamp ? 65504.f : 1e38f; const int m0 = g * R + h * T, rows = min(M - m0, small ? T : R);
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const int n = (b * C + j) * 64 + ln; const float gv = __half2float(gate[n]);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            int k = i; asm volatile("" : "+s"(k));   // or all 64 conditions are kept in registers from the start
            if (k >= rows) continue;
            __half* p = x + (int64_t)(m0 + i) * N + n; float v = __half2float(*p) + __half2float(__float2half(acc[i * C + j])) * gv;
            asm volatile("" : "+v"(v));
            *p = __float2half(v != v ? v : fminf(fmaxf(v, -lim), lim));
            if (i % 8 == 7) asm volatile("" ::: "memory");   // not all 64 loads at once: registers
        }
    }
}
'''


def derive(s):
    packw = sub(block(s, "__global__ void __launch_bounds__(256) pack_w("),
                ("pack_w(", "pack_w_bf("),
                ("? w[(int64_t)n * KC + c0 + c] :", "? bf4(w[(int64_t)n * KC + c0 + c]) :"))
    packg = sub(packw, ("pack_w_bf(", "pack_w_gate("), ("int N, int KC, int KS) {", "int N, int KC, int KS, int bf) {"),
                ("n = b * 64 + l;", "n = (b / 2) * 64 + l + (b & 1) * (N / 2);"),
                ("? bf4(w[(int64_t)n * KC + c0 + c]) :", "? (bf ? bf4(w[(int64_t)n * KC + c0 + c]) : w[(int64_t)n * KC + c0 + c]) :"))
    gate = block(s, "__global__ void __launch_bounds__(64 * NW)\nsg_kernel(")
    gate = sub(gate[:gate.index("    const float acc[R * C] = ")],
               ("sg_kernel(", "sg_gate_kernel("), ("const __half* bias, __half* out,", "uint4* out, int KSo,"),
               ("    const int lane = ", "    __shared__ __align__(16) uint16_t L[NW][R][64];\n    const int lane = "),
               ("wv = threadIdx.x >> 6;", "wv = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 6));")) + GATE
    res = block(s, "__global__ void __launch_bounds__(64 * NW)\nsg_kernel(")
    res = sub(res[:res.index("    const float acc[R * C] = ")], ("sg_kernel(", "sg_res_kernel("), ("const __half* bias, __half* out,", "const __half* gate, int clamp, __half* x,"),
              ("wv = threadIdx.x >> 6;", "wv = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 6));")) + RES

    sg3 = sub(block(s, "__global__ void __launch_bounds__(64 * NW)\nsg_kernel("),
              ("sg_kernel(const uint32_t* px, const uint32_t* pw, const __half* bias, __half* out, int M, int N,",
               "sg3_kernel(const uint32_t* px, const uint32_t* pw, int w1, int w2, __half* out, int M, int N1,"),
              ("    const int lane = ", "    const __half* bias = nullptr; const int N = 3 * N1, per = N1 / (64 * C);\n    const int lane = "),
              ("wv = threadIdx.x >> 6;", "wv = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 6));"),
              ("    uint64_t xa = ", "    const int s = b / per, bs = b - s * per;   // which weight, and the column group in it\n"
               "    uint64_t xa = "),
              ("(uint64_t)(pw + (int64_t)b * KSw * 256 * C)", "(uint64_t)(pw + (int64_t)(s == 0 ? 0 : s == 1 ? w1 : w2) * 128 + (int64_t)bs * KSw * 256 * C)"),
              ("(b * C + j) * 64 + lane; if (n >= N) continue;", "(bs * C + j) * 64 + ln;"),
              ("    const float acc[R * C] = ", "    int ln = lane; asm volatile(\"\" : \"+v\"(ln));   // keeps the output addresses from being computed before the k loop\n"
               "    const float acc[R * C] = "),
              ("out[(int64_t)m * N + n]", "out[(int64_t)(s * M + m) * N1 + n]"))
    return r'''// ---- packed weights (mi50-engine patch 18) ----
static __device__ __forceinline__ uint32_t bf2(uint32_t v) {
    const _Float16 a = (_Float16)__builtin_bit_cast(float, v << 16), b = (_Float16)__builtin_bit_cast(float, v & 0xffff0000u);
    return (uint32_t)__builtin_bit_cast(uint16_t, a) | (uint32_t)__builtin_bit_cast(uint16_t, b) << 16;
}
static __device__ __forceinline__ uint4 bf4(uint4 v) { return make_uint4(bf2(v.x), bf2(v.y), bf2(v.z), bf2(v.w)); }
''' + packw + packg + sg3 + gate + res + r'''
extern "C" int gfx906_f16_pack_w(const void* w, void* pw, int N, int K, int bf, void* stream) {
    if (N <= 0 || K <= 0 || N % 64 || K % 8) return -2;
    auto d = sg_dims(1, N, K); auto st = (hipStream_t)stream; const dim3 grid(cdiv(d.KSw, 8), d.B);
    if (bf) pack_w_bf<<<grid, 256, 0, st>>>((const uint4*)w, (uint4*)pw, N, d.KC, d.KSw);
    else pack_w<<<grid, 256, 0, st>>>((const uint4*)w, (uint4*)pw, N, d.KC, d.KSw);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
// pw1 == null: one weight (bias allowed), out [M, N]. Otherwise three weights [N, K], no bias, out [3, M, N]. Weights are
// 512-byte aligned (PyTorch's allocator); the second and third go in as offsets the wave number through readfirstlane, the lane through asm:
// otherwise the compiler needs 86 VGPRs instead of 84, which leaves two waves a SIMD instead of three, 7 % slower.
extern "C" int gfx906_f16_gemm_sg_p(const void* x, void* px, const void* pw0, const void* pw1, const void* pw2, const void* bias,
                                    void* out, int M, int N, int K, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || N % 64 || K % 8 || (pw1 && (bias || N % (64 * C)))) return -2;
    const int64_t d1 = (const char*)pw1 - (const char*)pw0, d2 = (const char*)pw2 - (const char*)pw0;
    if (pw1 && (d1 % 512 || d2 % 512)) return -3;
    auto d = sg_dims(M, N, K); auto st = (hipStream_t)stream;
    const int tn = cdiv(pw1 ? 3 * d.B : d.B, C * NW), s = tail_blocks(d.G, tn), tm = d.G - s, grid = (tm + s * (R / T)) * tn;   // as patch 13
    pack_x<<<dim3(cdiv(d.KSx, 32), d.G), 256, 0, st>>>((const uint4*)x, (uint4*)px, M, d.KC, d.KSx);
    if (pw1) sg3_kernel<<<grid, 64 * NW, 0, st>>>((const uint32_t*)px, (const uint32_t*)pw0, (int)(d1 / 512), (int)(d2 / 512),
                                                          (__half*)out, M, N, d.loops, d.KSx, d.KSw, tm);
    else sg_kernel<<<grid, 64 * NW, 0, st>>>((const uint32_t*)px, (const uint32_t*)pw0, (const __half*)bias, (__half*)out, M, N, d.loops, d.KSx, d.KSw, tm);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
// For nodes/fused_block.py. px: x in pack_x's layout already. A [gate; up] weight is packed as 64 gates, 64 ups, 64 gates, ...
extern "C" int gfx906_f16_ksx(int K) { return sg_dims(1, 64, K).KSx; }
extern "C" int gfx906_f16_pack_x(const void* x, void* px, int M, int K, void* stream) {
    auto d = sg_dims(M, 64, K); pack_x<<<dim3(cdiv(d.KSx, 32), d.G), 256, 0, (hipStream_t)stream>>>((const uint4*)x, (uint4*)px, M, d.KC, d.KSx);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
extern "C" int gfx906_f16_pack_w_gate(const void* w, void* pw, int N, int K, int bf, void* stream) {
    if (N <= 0 || K <= 0 || N % 128 || K % 8) return -2;
    auto d = sg_dims(1, N, K); pack_w_gate<<<dim3(cdiv(d.KSw, 8), d.B), 256, 0, (hipStream_t)stream>>>((const uint4*)w, (uint4*)pw, N, d.KC, d.KSw, bf);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
extern "C" int gfx906_f16_gemm_sg_px(const void* px, const void* pw0, const void* pw1, const void* pw2, void* out, int M, int N, int K, int gate, const void* rgate, int clamp, void* stream) {   // rgate: out += rgate * result
    if (M <= 0 || N <= 0 || K <= 0 || N % (64 * C) || K % 8 || ((gate || rgate) && pw1)) return -2;
    const int64_t d1 = (const char*)pw1 - (const char*)pw0, d2 = (const char*)pw2 - (const char*)pw0;
    if (pw1 && (d1 % 512 || d2 % 512)) return -3;
    auto d = sg_dims(M, N, K); auto st = (hipStream_t)stream;
    const int tn = cdiv(pw1 ? 3 * d.B : d.B, C * NW), s = tail_blocks(d.G, tn), tm = d.G - s, grid = (tm + s * (R / T)) * tn;
    if (pw1) sg3_kernel<<<grid, 64 * NW, 0, st>>>((const uint32_t*)px, (const uint32_t*)pw0, (int)(d1 / 512), (int)(d2 / 512), (__half*)out, M, N, d.loops, d.KSx, d.KSw, tm);
    else if (gate) sg_gate_kernel<<<grid, 64 * NW, 0, st>>>((const uint32_t*)px, (const uint32_t*)pw0, (uint4*)out, sg_dims(M, 64, N / 2).KSx, M, N, d.loops, d.KSx, d.KSw, tm);
    else if (rgate) sg_res_kernel<<<grid, 64 * NW, 0, st>>>((const uint32_t*)px, (const uint32_t*)pw0, (const __half*)rgate, clamp, (__half*)out, M, N, d.loops, d.KSx, d.KSw, tm);
    else sg_kernel<<<grid, 64 * NW, 0, st>>>((const uint32_t*)px, (const uint32_t*)pw0, nullptr, (__half*)out, M, N, d.loops, d.KSx, d.KSw, tm);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
'''


if __name__ == "__main__":
    p = ROOT + "arch/gfx906/kernels/fp16_gemm.cu"
    s = open(p).read()
    assert "gfx906_f16_gemm_sg(" in s and "gfx906_f16_gemm_sg_p" not in s
    open(p, "w").write(s + "\n" + derive(s))
    print("18: packed fp16 weights, q/k/v in one GEMM")
