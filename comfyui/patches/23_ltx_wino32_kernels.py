# The exact fp32 Winograd convolution of nodes/ltx_vae_fast.py (LTX_VAE_W32): written next to GPU-Tuning's kernels and
# built here. It does what MIOpen's two fp32 F(2x2, 3x3) solvers do (ConvBinWinogradRxSf2x3g1 and ConvBinWinograd3x3U),
# operation by operation: every frequency point is one accumulator from 0, channels ascending, product and sum each rounded
# (v_mac_f32), denormals flushed; -ffp-contract=off and -fgpu-flush-denormals-to-zero are needed for that. Faster at the
# same watts because the transformed input comes through scalar registers (one read for 64 lanes, as in patch 13) instead
# of LDS and vector registers, four products in a row go to one accumulator, and the three time taps share one input transform.
# A group is 8 waves, each two frequency points x 24 tiles x 128 output channels; only finished sums go through LDS.
import subprocess
D = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/arch/gfx906/kernels/"

def loop(R,J,ACC0,LO,W0,first=True,S0=28,tag="1",xp=20,wp=22,cnt=24):
    """v[ACC0 + r*J + j] += sum_c x[c][r] * w[c][j][lane], c ascending, chains of 4. x at s[xp]: 8 rows x 4 c a group; w at s[wp]:
    1 KB a j and 4 c. Reads one group of x and one step of w ahead: the next frequency point's, if there is one."""
    G=R//8; o=[]; e=o.append; W=lambda b,j,p: W0+4*J*b+4*j+p
    def sl(slot,g):
        for q in range(2): e(f"s_load_dwordx16 s[{S0+32*slot+16*q}:{S0+32*slot+16*q+15}], s[{xp}:{xp+1}], {(g*2+q)*64}")
    def wl(b):
        for j in range(J): e(f"global_load_dwordx4 v[{W(b,j,0)}:{W(b,j,3)}], v{LO}, s[{wp}:{wp+1}]"+(f" offset:{1024*j}" if j else ""))
        e(f"global_load_dword v{LO+2}, v{LO+1}, s[{xp}:{xp+1}] offset:{(3-b)*G*128}")   # x two steps on, into L2
        e(f"s_add_u32 s{wp}, s{wp}, {1024*J}"); e(f"s_addc_u32 s{wp+1}, s{wp+1}, 0")
    if first: wl(0); sl(0,0)
    e(f"{tag}:"); n=0
    for c in range(2):
        for g in range(G):
            slot=n&1; n+=1
            e("s_waitcnt lgkmcnt(0)"); sl(slot^1,c*G+g+1)
            if g==0: e("s_waitcnt vmcnt(0)"); wl((c+1)&1)
            for r in range(8):
                for j in range(J):
                    for p in range(4): e(f"v_mac_f32 v{ACC0+(g*8+r)*J+j}, s{S0+32*slot+r*4+p}, v{W(c&1,j,p)}")
    for l in (f"s_add_u32 s{xp}, s{xp}, {256*G}",f"s_addc_u32 s{xp+1}, s{xp+1}, 0",f"s_sub_u32 s{cnt}, s{cnt}, 1",f"s_cmp_lg_u32 s{cnt}, 0",f"s_cbranch_scc1 {tag}b"): e(l)
    return o
def mul(R):
    J=F=2; A=R*J*F; LO=A; W0=A+4; top=W0+8*J; N="\\n"; a=[]
    for f in range(F): a+=["s_mov_b32 s24, s25"]+loop(R,J,f*R*J,LO,W0,f==0,tag=str(f+1))
    a=["s_mov_b32 vcc_lo, s32"]+a+["s_waitcnt vmcnt(0) lgkmcnt(0)","s_mov_b32 s32, vcc_lo"]
    clob=",".join([f'"s{k}"' for k in range(28,92) if k!=32]+['"vcc"']+[f'"v{k}"' for k in [LO+2,*range(W0,top)]])
    return f'''
__global__ void __launch_bounds__(512) wmul{R}(const float* V, const float* PW, float* out, int C, int K, int H, int W, int g0, int nG, int f0, int nF) {{
    __shared__ float L[2][16][512];
    const int l = threadIdx.x & 63, wv = threadIdx.x >> 6, nkb = K / 128, TW = (W + 1) >> 1, TH = (H + 1) >> 1;
    const int id = blockIdx.x, bn = min(4, nkb), ch = id / (nG * bn), rs = id - ch * nG * bn, bw = min(bn, nkb - ch * bn), g = g0 + rs / bw, kb = ch * bn + rs % bw;
    uint64_t xa = (uint64_t)(V + (g * 8 + wv) * SV(C, {R})), wa = (uint64_t)(PW + (kb * 8 + wv) * SW(C));
#define RF(v) __builtin_amdgcn_readfirstlane((int)(v))
    register int r20 asm("s20") = RF(xa); register int r21 asm("s21") = RF(xa >> 32); register int r22 asm("s22") = RF(wa); register int r23 asm("s23") = RF(wa >> 32);
    register int r24 asm("s24") = 0; register int r25 asm("s25") = RF(C / 8); register int lo asm("v{LO}") = l * 16; register int pa asm("v{LO+1}") = l % {R//4} * 64;
    {" ".join(f'register float a{i} asm("v{i}") = 0.f;' for i in range(A))}
    asm volatile("{N.join(a)}" : {", ".join(f'"+v"(a{i})' for i in range(A))}, "+s"(r20), "+s"(r21), "+s"(r22), "+s"(r23), "+s"(r24) : "s"(r25), "v"(lo), "v"(pa) : "scc", "memory", {clob});
    const float a[2][{R}][2] = {{{", ".join(f"a{i}" for i in range(A))}}};
    // 8 tiles x 64 channels at a time through LDS, two buffers in turn. Channel c of tile t sits at (c + 8t) mod 64: no bank twice, writing or reading
    const int rt = l & 7, rc = wv * 8 + (l >> 3), ra = rt * 64 + ((rc + 8 * rt) & 63);
#pragma unroll
    for (int u = 0; u <= {R//4}; ++u) {{
        if (u < {R//4}) {{
#pragma unroll
            for (int t = 0; t < 8; ++t) {{ const int p = t * 64 + ((l + 8 * t) & 63); L[u & 1][wv * 2][p] = a[0][(u >> 1) * 8 + t][u & 1]; L[u & 1][wv * 2 + 1][p] = a[1][(u >> 1) * 8 + t][u & 1]; }}
        }}
        if (u) {{
            const int q = u - 1; float m[16], z[2][4];
#pragma unroll
            for (int i = 0; i < 16; ++i) m[i] = L[q & 1][i][ra];
#pragma unroll
            for (int j = 0; j < 4; ++j) {{ z[0][j] = (m[4 + j] + m[8 + j]) + m[j]; z[1][j] = (m[4 + j] - m[8 + j]) + m[12 + j]; }}
            const int tl = g * {R} + (q >> 1) * 8 + rt, s = tl / TW, x = (tl - s * TW) * 2, f = s / TH - f0, y = (s % TH) * 2;
            if (f >= 0 && f < nF) {{
                float* o = out + ((int64_t)f * K + kb * 128 + (q & 1) * 64 + rc) * H * W + y * W + x;
#pragma unroll
                for (int i = 0; i < 2; ++i) if (y + i < H) {{
                    const float2 v = make_float2((z[i][1] + z[i][2]) + z[i][0], (z[i][1] - z[i][2]) + z[i][3]);
                    if (x + 1 < W) *(float2*)(o + i * W) = v; else o[i * W] = v.x;
                }}
            }}
        }}
        if (u < {R//4}) __syncthreads();
    }}
}}
'''
def cu():
    return '''#include <hip/hip_runtime.h>
// floats per pair of frequency points, padded so that they do not all fall on the same L2 sets
#define SV(C, R) ((int64_t)2 * (C) * (R) + 320)
#define SW(C) ((int64_t)2 * (C) * 128 + 2112)
typedef float f4 __attribute__((ext_vector_type(4), aligned(4)));
template <int R> __global__ void __launch_bounds__(64) win(const float* x, float* V, int C, int H, int W, int nt) {   // 8 tiles x 32 channels a block
    const int l = threadIdx.x & 63, TW = (W + 1) >> 1, TH = (H + 1) >> 1, c4 = threadIdx.x >> 3, nc = (C + 31) / 32, id = blockIdx.x, nt8 = gridDim.x / nc, fc = min(4, nc), ch = id / (nt8 * fc), rs = id - ch * nt8 * fc, bw = min(fc, nc - ch * fc), t = rs / bw * 8 + (l & 7), cq = (ch * fc + rs % bw) * 8 + c4;
    if (cq * 4 >= C) return;
    const int s = t / TW, tx = t - s * TW, f = s / TH, ty = s % TH; const bool in = t < nt;
    const int x0 = 2 * tx - 1, xs = max(0, min(x0, W - 4)), d = x0 - xs;
    float q[4][4][4];   // row, column, channel
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int y = 2 * ty - 1 + i, yc = max(0, min(y, H - 1)); const bool ok = in & (y == yc);   // no branches: always a load, of a row that is there
            const f4 v = *(const f4*)(x + ((int64_t)(in ? f : 0) * C + cq * 4 + c) * H * W + yc * W + xs); const float e[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = j + d; float z = 0.f;
#pragma unroll
                for (int m = max(0, j - 1); m < 4 && m <= j + 2; ++m) z = p == m ? e[m] : z;   // d is -1, 0, 1 or 2
                q[i][j][c] = ok ? z : 0.f;
            }
        }
    float z[4][4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float r0 = q[0][j][c], r1 = q[1][j][c], r2 = q[2][j][c], r3 = q[3][j][c], p = (r2 + r1) * .5f; z[0][j][c] = (r0 - r2) * .5f; z[1][j][c] = p; z[2][j][c] = r2 - p; z[3][j][c] = (r3 - r1) * .5f; }
    }
    float4* o = (float4*)V + (t / R) * 8 * (SV(C, R) / 4) + cq * R + t % R;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float u[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) { const float a = z[i][0][c], b = z[i][1][c], e = z[i][2][c], g = z[i][3][c]; u[0][c] = a - e; u[1][c] = b + e; u[2][c] = e - b; u[3][c] = g - b; }
#pragma unroll
        for (int j = 0; j < 4; ++j) o[(i * 2 + (j >> 1)) * (SV(C, R) / 4) + (j & 1) * (C / 4) * R] = make_float4(u[j][0], u[j][1], u[j][2], u[j][3]);
    }
}
__global__ void __launch_bounds__(256) wwt(const float* w, float* P, int C, int K, int k, int b) {   // one lane: one output channel x 4 input channels
    const int l = threadIdx.x & 63, cq = blockIdx.y * 4 + (threadIdx.x >> 6), n = blockIdx.x * 64 + l; if (cq * 4 >= C) return;
    float4* o = (float4*)P + (n / 128) * 8 * (SW(C) / 4) + cq * 128 + n % 128;
    float q[4][4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float* s = w + ((int64_t)n * C + cq * 4 + c) * 27 + k * 9; float z[3][4];
#pragma unroll
        for (int i = 0; i < 3; ++i) { const float w0 = s[i * 3], w1 = s[i * 3 + 1], w2 = s[i * 3 + 2]; z[i][0] = w0 + w0; z[i][1] = (w0 + w1) + w2; z[i][2] = (w0 + w2) - w1; z[i][3] = w2 + w2; }
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float A = z[0][j], B = z[1][j], D = z[2][j], S = A + D, W1 = (B + S) * .5f; q[0][j][c] = A; q[1][j][c] = W1; q[2][j][c] = b ? S - W1 : (S - B) * .5f; q[3][j][c] = D; }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) o[(i >> 1) * (SW(C) / 4) + (i & 1) * (C / 4) * 128] = make_float4(q[i >> 2][i & 3][0], q[i >> 2][i & 3][1], q[i >> 2][i & 3][2], q[i >> 2][i & 3][3]);
}
'''+"".join(mul(R) for R in (24,))+'''
static int cdiv(int a, int b) { return (a + b - 1) / b; }
extern "C" int64_t w32_vf(int n, int C, int H, int W, int R) { return cdiv(n * ((H + 1) / 2) * ((W + 1) / 2), R) * 8 * SV(C, R) + 4096; }
extern "C" int64_t w32_wf(int C, int K) { return K / 128 * 8 * SW(C) + 4096; }
extern "C" int w32_in(const void* x, void* V, int R, int n, int C, int H, int W, void* st) {   // n frames [n,C,H,W]
    const int nt = n * ((H + 1) / 2) * ((W + 1) / 2), t8 = cdiv(nt, R) * R / 8; const int g = cdiv(C, 32) * t8;
    if (R != 24) return -2;
    win<24><<<g, 64, 0, (hipStream_t)st>>>((const float*)x, (float*)V, C, H, W, nt);
    return (int)hipGetLastError();
}
extern "C" int w32_w(const void* w, void* P, int C, int K, int tap, int b, void* st) { wwt<<<dim3(K / 64, cdiv(C, 16)), 256, 0, (hipStream_t)st>>>((const float*)w, (float*)P, C, K, tap, b); return (int)hipGetLastError(); }
// frames f0 .. f0+nF-1 of the transformed ones -> out [nF,K,H,W]
extern "C" int w32_mul(const void* V, const void* P, void* out, int R, int C, int K, int H, int W, int f0, int nF, void* st) {
    const int tf = ((H + 1) / 2) * ((W + 1) / 2), g0 = f0 * tf / R, nG = cdiv((f0 + nF) * tf, R) - g0;
    if (R != 24) return -2;
    wmul24<<<nG * (K / 128), 512, 0, (hipStream_t)st>>>((const float*)V, (const float*)P, (float*)out, C, K, H, W, g0, nG, f0, nF);
    return (int)hipGetLastError();
}
'''


open(D + "wino32.cu", "w").write(cu())
subprocess.run(["hipcc", "-O3", "-ffp-contract=off", "-fgpu-flush-denormals-to-zero", "--offload-arch=gfx906", "-shared", "-fPIC",
                D + "wino32.cu", "-o", D + "libgfx906_wino32.so"], check=True)
print("built: libgfx906_wino32.so")
