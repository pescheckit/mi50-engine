"""Entries next to patch 13's fp16 GEMM for nodes/packed_weights.py: same kernel, same bits.

- gfx906_f16_pack_w: patch 13's weight repacking by itself, so a weight can stay packed on the card. With bf=1 it reads a
  bf16 weight and converts it on the way (bf16 -> fp32 -> fp16, round to nearest even, what torch does; checked for all
  65536 patterns), instead of a conversion kernel that writes 13 GB a step and a repacking that reads it back.
- gfx906_f16_gemm_sg_p: x against one packed weight, or against three of the same shape (q, k and v) in one dispatch:
  x is repacked once and the waves that run together share more of it. Every weight has its own output matrix.
The three-weight kernel is derived from patch 13's text here, so it follows changes there. Runs after patch 13.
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


def derive(s):
    packw = sub(block(s, "__global__ void __launch_bounds__(256) pack_w("),
                ("pack_w(", "pack_w_bf("),
                ("? w[(int64_t)n * KC + c0 + c] :", "? bf4(w[(int64_t)n * KC + c0 + c]) :"))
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
''' + packw + sg3 + r'''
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
'''


if __name__ == "__main__":
    p = ROOT + "arch/gfx906/kernels/fp16_gemm.cu"
    s = open(p).read()
    assert "gfx906_f16_gemm_sg(" in s and "gfx906_f16_gemm_sg_p" not in s
    open(p, "w").write(s + "\n" + derive(s))
    print("18: packed fp16 weights, q/k/v in one GEMM")
