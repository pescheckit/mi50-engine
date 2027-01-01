"""GPU-Tuning's fp16 GEMM, a second kernel for 512 rows and up: same bits, 14-22 % less time at 190 W.

~83 % of a Z-Image or Qwen-Image step is this GEMM. The stock kernel reads both operands from LDS for every
v_dot2_f32_f16: at the power cap that holds ~1380 MHz and issues 8.6 TMAC/s of the ~12.5 a loop without loads reaches.
This one uses no LDS in the k loop (the idea of Ruby's k_mmq_sg, for fp16):
- x is repacked to [32 rows][k pair], so one s_load_dwordx16 brings a k pair of 16 rows into SGPRs, each dword feeding
  all 64 lanes; w is repacked to [128 columns][4 k pairs][lane], read as contiguous 1 KB vector loads.
- a wave does 32 rows x 128 columns: two columns a lane, because the x loads cost the most (power and issue), and each
  x dword then feeds two instructions. One column a lane reached 9.0-9.3 TMAC/s, two 10.4.
- x comes in groups of 8 rows x 4 k pairs, so the 4 dot2 on one accumulator run back to back and take it from the bypass
  instead of the register file: +4.7 to +5.0 % at 190 W (2026-12-31). Without loads, chains of 1, 2, 4 and 8 give 12.1,
  12.5, 12.8 and 13.0 TMAC/s; 8 needs a w buffer more, which leaves two waves a SIMD. Idea: github.com/fsword73/SGEMM_on_VEGA.
- both operands are double-buffered; the k loop is one asm block, printed by gen() below.
- waves that are left after the last full round over the 240 SIMDs run on alone: 16 of the 4096 at 4096 rows x 4096
  columns. Up to 120 of them are done as twice as many 16-row tiles from the same packed x (tail() below, 2026-12-31).
  Same bits, MI50 at 190 W, K 4096: 4096 x 4096 6.79 -> 6.53 ms (-3.8 %), 1024 rows -12 %, 4143 rows -3.4 %, 4096 x 12288
  -1.1 %, K 12288 -4 %; 3840, 4320, 6889 rows and N 24576 unchanged (no waves left, too many, or too long a call to show).
  8-row tiles won no more and lost sooner. The small tiles read w ahead, hence 16 KB more in gfx906_f16_gemm_sg_w_bytes.
- repacking goes through LDS tiles, column tiles first. With row blocks first, all groups in flight read one column, and
  4096-wide matrices (Qwen-Image) put that in one memory channel: 13.5 ms instead of 0.55 for a 24576x4096 weight.
- K above 12288 (the feed-forward's way back, K 16384): two column groups a row block next to each other instead of four
  (2027-01-01, same bits, 190 W): 12288 rows x 4096 75.05 -> 73.58 ms, 27648 rows 176.7 -> 165.1, 6144 and 8192 rows -1.1 %,
  4096 rows -0.6 %. HBM reads were 25 times the matrices. At K 8192 and below four stay.
Every output sums the same products in the same order with the same instruction: bitwise equal on every shape tried.
F16_GEMM_SG=0 or a file /tmp/f16_gemm_sg.off (A/B tests) goes back; F16_GEMM_SG_ROWS sets the row threshold.
512 since 2026-12-31 (was 1024, which every picture under 1024x1024 split over four cards missed): 1014 rows 964 -> 788 ms
a Qwen-Image step, 768 771 -> 628, 518 622 -> 485; at 384 the stock kernel is faster (408 against 427).
Shorter x (text, 2027-01-01): also from 129 rows if N >= 2 K, and for 257 to 320 rows: up to 34 % less time a call, same bits.
"""
ROOT = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/"


def gen(R,C):
    # x arrives in groups of 8 rows x 4 k pairs (two dwordx16), so the 4 dot2 of a k chunk on one accumulator run back to back
    S0=36; G=R//8; ACC=R*C; LO=ACC+2; W0=(LO+4)//4*4; o=[]; e=o.append
    W=lambda buf,j,p: W0+4*C*buf+4*j+p
    def sload(slot,grp):
        for q in range(2): e(f"s_load_dwordx16 s[{S0+32*slot+16*q}:{S0+32*slot+16*q+15}], s[20:21], {(grp*2+q)*64}")
    def wload(buf,off):
        for j in range(C): e(f"global_load_dwordx4 v[{W(buf,j,0)}:{W(buf,j,3)}], v{LO}, s[22:23]"+(f" offset:{off+1024*j}" if off+j else ""))
    e("s_waitcnt vmcnt(0) lgkmcnt(0)"); wload(0,0); sload(0,0)
    e(f"s_add_u32 s22, s22, {1024*C}"); e("s_addc_u32 s23, s23, 0"); e("1:")
    for c in range(2):
        for g in range(G):
            slot=g&1
            e("s_waitcnt lgkmcnt(0)"); sload(slot^1,c*G+g+1)
            if g==0: e("s_waitcnt vmcnt(0)"); wload((c+1)&1,0); e(f"s_add_u32 s22, s22, {1024*C}"); e("s_addc_u32 s23, s23, 0")
            for r in range(8):
                for j in range(C):
                    for p in range(4): a=(g*8+r)*C+j; e(f"v_dot2_f32_f16 v{a}, s{S0+32*slot+r*4+p}, v{W(c&1,j,p)}, v{a}")
    for l in (f"s_add_u32 s20, s20, {256*G}","s_addc_u32 s21, s21, 0","s_sub_u32 s24, s24, 1","s_cmp_lg_u32 s24, 0","s_cbranch_scc1 1b","s_waitcnt vmcnt(0) lgkmcnt(0)"): e(l)
    A=range(ACC)
    return (f"#define R {R}\n#define C {C}\n#define LO_REG \"v{LO}\"\n#define DECL_ACC "+" ".join(f'register float a{i} asm("v{i}") = 0.f;' for i in A)
      +"\n#define OUT_ACC "+", ".join(f'"+v"(a{i})' for i in A)+"\n#define LIST_ACC "+", ".join(f"a{i}" for i in A)
      +"\n#define KLOOP_ASM \\\n"+" \\\n".join(f'  "{x}\\n"' for x in o)
      +'\n#define KLOOP_CLOB "scc","memory",'+",".join(f'"s{i}"' for i in range(S0,100))+","+",".join(f'"v{i}"' for i in range(W0,W0+8*C))+"\n")


def tail(R,C,T):
    # The k loop of a T-row tile, from the same packed x: 8-row groups T/8 at a time out of the R/8 of a chunk. A chunk is short
    # here, so w is fetched NB - 1 chunks ahead, into the registers of the accumulators a small tile does not have.
    S0=36; G=T//8; ACC=T*C; LO=R*C+2; W0=(LO+4)//4*4; o=[]; e=o.append
    B=[W0,W0+4*C]+list(range(ACC,R*C,4*C)); NB=len(B)
    def sload(n):
        for q in range(2): e(f"s_load_dwordx16 s[{S0+32*(n&1)+16*q}:{S0+32*(n&1)+16*q+15}], s[20:21], {n//G*16*R+(n%G)*128+q*64}")
    def wload(b):
        for j in range(C): e(f"global_load_dwordx4 v[{B[b]+4*j}:{B[b]+4*j+3}], v{LO}, s[22:23]"+(f" offset:{1024*j}" if j else ""))
        e(f"s_add_u32 s22, s22, {1024*C}"); e("s_addc_u32 s23, s23, 0")
    e("s_waitcnt vmcnt(0) lgkmcnt(0)"); sload(0)
    for b in range(NB-1): wload(b)
    e("1:")
    for c in range(NB):
        for g in range(G):
            n=c*G+g; e("s_waitcnt lgkmcnt(0)"); sload(n+1)
            if g==0: wload((c-1)%NB); e(f"s_waitcnt vmcnt({C*(NB-1)})")
            for r in range(8):
                for j in range(C):
                    for p in range(4): a=(g*8+r)*C+j; e(f"v_dot2_f32_f16 v{a}, s{S0+32*(n&1)+r*4+p}, v{B[c]+4*j+p}, v{a}")
        if c&1: e("s_sub_u32 s24, s24, 1"); e("s_cmp_eq_u32 s24, 0"); e("s_cbranch_scc1 2f")
    e(f"s_add_u32 s20, s20, {16*R*NB}"); e("s_addc_u32 s21, s21, 0"); e("s_branch 1b"); e("2:"); e("s_waitcnt vmcnt(0) lgkmcnt(0)")
    return f"#define T {T}\n#define TAIL_ASM \\\n"+" \\\n".join(f'  "{x}\\n"' for x in o)+"\n"


CU = r'''// ---- SGPR kernel (mi50-engine patch 13) ----
#define NW 2
@KLOOP@// x [M,K] -> [M/R][K/8 padded][R rows][4 k pairs] dwords: 16 bytes of a row stay together, so other kernels can write this
// layout themselves (nodes/fused_block.py). A block: R rows x 64 columns, 128 contiguous bytes of a row read, 4 KB runs written.
__global__ void __launch_bounds__(256) pack_x(const uint4* __restrict__ x, uint4* __restrict__ p, int M, int KC, int KS) {
    const int t = threadIdx.x, g = blockIdx.y, r = t & 31, c = blockIdx.x * 8 + (t >> 5), m = g * R + r;
    if (c * 4 < KS) p[((int64_t)g * KS + c * 4) * (R / 4) + r] = (m < M && c < KC) ? x[(int64_t)m * KC + c] : make_uint4(0, 0, 0, 0);
}
// w [N,K] -> [N/(64C)][K/8 padded][C][64 lanes][4] dwords
// A block: 64 rows x 128 bytes through LDS, like pack_x.
__global__ void __launch_bounds__(256) pack_w(const uint4* __restrict__ w, uint4* __restrict__ p, int N, int KC, int KS) {
    __shared__ uint4 L[8][64];
    const int t = threadIdx.x, b = blockIdx.y, c0 = blockIdx.x * 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int l = (t >> 3) + 32 * h, c = t & 7, n = b * 64 + l;
        L[c][l] = (n < N && c0 + c < KC) ? w[(int64_t)n * KC + c0 + c] : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int c = (t >> 6) + 4 * h, l = t & 63;
        if (c0 + c < KS) p[(((int64_t)(b / C) * KS + c0 + c) * C + b % C) * 64 + l] = L[c][l];
    }
}
__global__ void __launch_bounds__(64 * NW)
sg_kernel(const uint32_t* px, const uint32_t* pw, const __half* bias, __half* out, int M, int N, int loops, int KSx, int KSw, int tm) {   // tm: full row blocks; the rest as T-row tiles
    const int lane = threadIdx.x & 63, wv = threadIdx.x >> 6;
    // Four column groups per row block next to each other, so the waves running together share x lines too, not only w: half
    // the L2 misses, 1-3 % less time from 2304 rows. The last chunk is narrower: empty groups would unbalance the SIMDs (-7 %).
    // Above K 12288 two: four column tiles of 4 MB are more than the L2 holds, and every row block read them from HBM again.
    const int cg = loops > 768 ? 2 : 4;
    const int id = blockIdx.x, tn = (N + 64 * C * NW - 1) / (64 * C * NW), ch = id / max(cg * tm, 1), rs = id - ch * cg * tm, bw = min(cg, tn - ch * cg);
    const int nt = (cdiv(M, R) - tm) * (R / T), id2 = id - tm * tn; const bool small = id2 >= 0;
    const int g = small ? tm + id2 % nt / (R / T) : rs / bw, h = small ? id2 % nt % (R / T) : 0, b = (small ? id2 / nt : ch * cg + rs % bw) * NW + wv;
    if (g * R + h * T >= M || b * 64 * C >= N) return;
    uint64_t xa = (uint64_t)(px + (int64_t)g * KSx * R + h * T * 4), wa = (uint64_t)(pw + (int64_t)b * KSw * 256 * C);
    int xl = __builtin_amdgcn_readfirstlane((int)xa), xh = __builtin_amdgcn_readfirstlane((int)(xa >> 32));
    int wl = __builtin_amdgcn_readfirstlane((int)wa), wh = __builtin_amdgcn_readfirstlane((int)(wa >> 32));
    register int r20 asm("s20") = xl; register int r21 asm("s21") = xh; register int r22 asm("s22") = wl; register int r23 asm("s23") = wh;
    register int r24 asm("s24") = __builtin_amdgcn_readfirstlane(loops); register int lo asm(LO_REG) = lane * 16;
DECL_ACC
    if (small) asm volatile(TAIL_ASM : OUT_ACC, "+s"(r20), "+s"(r21), "+s"(r22), "+s"(r23), "+s"(r24) : "v"(lo) : KLOOP_CLOB);
    else asm volatile(KLOOP_ASM : OUT_ACC, "+s"(r20), "+s"(r21), "+s"(r22), "+s"(r23), "+s"(r24) : "v"(lo) : KLOOP_CLOB);
    const float acc[R * C] = {LIST_ACC};
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const int n = (b * C + j) * 64 + lane; if (n >= N) continue;
        const float bv = bias ? __half2float(bias[n]) : 0.f;
#pragma unroll
        for (int i = 0; i < R; ++i) { int m = g * R + h * T + i; if (m < M && (i < T || !small)) out[(int64_t)m * N + n] = __float2half(bias ? acc[i * C + j] + bv : acc[i * C + j]); }
    }
}

struct SgDims { int KC, loops, KSw, KSx, G, B; };
static SgDims sg_dims(int M, int N, int K) {
    SgDims d; d.KC = K / 8; d.loops = (d.KC + 1) / 2; d.KSw = d.loops * 2 + 2; d.KSx = d.KSw * 4;
    d.G = cdiv(M, R); d.B = cdiv(N, 64 * C) * C; return d;
}
extern "C" int64_t gfx906_f16_gemm_sg_x_bytes(int M, int N, int K) { auto d = sg_dims(M, N, K); return (int64_t)d.G * d.KSx * 4 * R; }
extern "C" int64_t gfx906_f16_gemm_sg_w_bytes(int M, int N, int K) { auto d = sg_dims(M, N, K); return (int64_t)d.B * d.KSw * 1024 + 16384; }   // the small tiles read ahead
// The waves left after the last full round over the MI50's 240 SIMDs: as half tiles they take half as long, if at most one
// SIMD in two gets one. With more there is nothing to win (measured with 1 to 5 row blocks at 16 row counts).
static int tail_blocks(int G, int tn) { const int w = tn * NW, u = (int)((int64_t)G * w % 240); return u && u <= 120 ? min(G, cdiv(u, w)) : 0; }
// px, pw: scratch of the sizes above, free again once the stream has run this
extern "C" int gfx906_f16_gemm_sg(const void* x, const void* w, const void* bias, void* out, void* px, void* pw, int M, int N, int K, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || N % 64 || K % 8) return -2;
    auto d = sg_dims(M, N, K); auto st = (hipStream_t)stream;
    const int tn = cdiv(d.B, C * NW), s = tail_blocks(d.G, tn), tm = d.G - s;
    pack_x<<<dim3(cdiv(d.KSx, 32), d.G), 256, 0, st>>>((const uint4*)x, (uint4*)px, M, d.KC, d.KSx);
    pack_w<<<dim3(cdiv(d.KSw, 8), d.B), 256, 0, st>>>((const uint4*)w, (uint4*)pw, N, d.KC, d.KSw);
    sg_kernel<<<(tm + s * (R / T)) * tn, 64 * NW, 0, st>>>((const uint32_t*)px, (const uint32_t*)pw, (const __half*)bias, (__half*)out, M, N, d.loops, d.KSx, d.KSw, tm);
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
'''

PY = [
    ('import ctypes\n',
     'import ctypes\nimport os\n'),
    ('MIN_ROWS = 128\n',
     'MIN_ROWS = 128\n# From this many rows on, the kernel that reads x through SGPRs (same bits, mi50-engine patch 13). F16_GEMM_SG=0 or a\n# file /tmp/f16_gemm_sg.off (A/B tests) goes back to the LDS one.\nSG_ROWS = int(os.environ.get("F16_GEMM_SG_ROWS", "512")) if os.environ.get("F16_GEMM_SG", "1") == "1" else 1 << 30\n\n\ndef _short(m, n, k):\n    """Fewer rows, where the SGPR kernel is faster too: it pads to 32 rows, the LDS one to 128 (measured 2027-01-01)."""\n    return SG_ROWS <= 512 and m > 128 and (n >= 2 * k or 256 < m <= 320)\n'),
    ('                                    + [ctypes.c_void_p])\n',
     '                                    + [ctypes.c_void_p])\n    for f in (lib.gfx906_f16_gemm_sg_x_bytes, lib.gfx906_f16_gemm_sg_w_bytes):\n        f.restype, f.argtypes = ctypes.c_int64, [ctypes.c_int] * 3\n    lib.gfx906_f16_gemm_sg.restype = ctypes.c_int\n    lib.gfx906_f16_gemm_sg.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]\n'),
    ('    rc = _LIB.gfx906_f16_gemm(x2.data_ptr(), weight.data_ptr(),\n                              bias.data_ptr() if bias is not None else None,\n                              out.data_ptr(), m, n, k, ctypes.c_void_p(stream))\n',
     '    bp = bias.data_ptr() if bias is not None else None\n    if (m >= SG_ROWS or _short(m, n, k)) and not os.path.exists("/tmp/f16_gemm_sg.off"):\n        # the caching allocator reuses these only for later work on this stream\n        px = torch.empty(_LIB.gfx906_f16_gemm_sg_x_bytes(m, n, k), device=x.device, dtype=torch.uint8)\n        pw = torch.empty(_LIB.gfx906_f16_gemm_sg_w_bytes(m, n, k), device=x.device, dtype=torch.uint8)\n        rc = _LIB.gfx906_f16_gemm_sg(x2.data_ptr(), weight.data_ptr(), bp, out.data_ptr(), px.data_ptr(), pw.data_ptr(),\n                                     m, n, k, ctypes.c_void_p(stream))\n    else:\n        rc = _LIB.gfx906_f16_gemm(x2.data_ptr(), weight.data_ptr(),\n                                  bias.data_ptr() if bias is not None else None,\n                                  out.data_ptr(), m, n, k, ctypes.c_void_p(stream))\n'),
]

p = ROOT + "arch/gfx906/kernels/fp16_gemm.cu"
s = open(p).read()
assert s.count("static void launch_f16(") == 1 and "gfx906_f16_gemm_sg" not in s
open(p, "w").write(s + "\n" + CU.replace("@KLOOP@", gen(32, 2) + tail(32, 2, 16)))

p = ROOT + "kernels/hip/f16_gemm.py"
s = open(p).read()
for a, b in PY:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, "w").write(s)
print("13: fp16 GEMM with x in SGPRs")
