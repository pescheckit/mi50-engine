"""GPU-Tuning's fp16 attention, a second kernel for head dim 128 and 512 rows and up: same bits, ~25 % less time at 190 W.

Attention is ~21 % of a Qwen-Image step. The stock kernel reads every operand from LDS and needs ~205 VGPRs, so one wave a
SIMD waits on those reads: 55 % of the issue slots used (counters, 2026-12-31). This one, like patch 13's GEMM, takes K
and V through SGPRs:
- a lane is a query row (two per lane, so each K and V dword feeds two instructions), four waves share 128 rows and a
  64-key tile: a wave scores 16 of the keys, then sums 32 of the 128 dims. LDS only passes the maxima, the sums and P on.
- the 4 dot2 on one score or sum run back to back, as in patch 13 (-3.1 % a call); the last pass over the dims fetches V
  and the last pairs fetch the next tile's K and Q, instead of loads nobody uses and a cold start (-1.7 %).
- shorter softmax (2026-12-31): the maximum is taken over the raw scores with v_max3 and scaled once, a score's first dot2
  adds to an inline 0, and P's second half is converted in place through SDWA: 17.65 -> 17.38 ms a call (4096 x 4143, 32
  heads, 190 W). Chains of 8 dot2 on the V side: 17.34. The scale has to be positive, as it always is here.
- k, v and q are repacked first (0.3 ms of 18), so the loads are contiguous.
- PREFETCH (2027-01-01): half the issue slots were empty, waiting for K and V from HBM. Late in the V pass a wave now touches
  the next tile's K and V, one dword per 64 bytes, so they are in L2 when the tile starts: 16.72 -> 15.10 ms a call together
  with the next point. At slot 24 of 32 since later that day: the same or up to 1 % less time than at 16. Two tiles ahead gives less. Behind the last tile it reads the buffer that follows in tmp.
- the sums are only scaled by exp(old max - new max) when one of the 64 rows has a factor other than 1.
- gfx906_attn_sg_packed: for nodes/fused_block.py, with q and k packed already and the output in patch 13's x layout.
- ORD (2027-01-01): work groups start with all query tiles of one head, so they read the same keys at the same moment. With
  few keys they never drift apart and queue for the same lines: 12288 rows x 1024 keys (LTX-2.5's prompt) took 36.4 ms,
  2048 keys 33. Under 3072 keys four heads take turns: 12.0 and 23.7 ms. From 3072 on one head at a time is as fast or faster.
- Q IN LDS (2027-01-01): at 12288 x 12288 dropping the Q loads gave 18 %, and counters showed why: every group reads its own
  32 KB of Q again for each key tile, 120 groups are 3.8 MB, and with the key tiles they stream through the 4 MB L2 nearly
  nothing was a hit (530-780 misses of 64 B a group and tile; 20 in the first rounds, while all groups are at the same tile). Now 6 of
  the 16 chunks stay in the 12 KB of LDS that two groups a CU leave free: -2 to -4 %. 7 chunks: no better.
- PRIORITY (2027-01-01): of the two groups on a CU the one that scores goes before the one that sums V, and in the same phase
  the one that is behind goes first (s_setprio, bit 1 of the tiles left): with the LDS part -2.2 to -6.5 %, 12288 x 12288 132.7 -> 127.8 ms.
  Slower, each because the waves then wait for each other or for the same lines: both groups as one with shared barriers, half a tile
  apart or not; launches of a few rounds each; a counter that keeps all groups at the same key tile.
- 125 VGPRs, two waves a SIMD. One tile is one asm block, printed by gen() below; left to the compiler, the softmax took
  148 VGPRs, one wave a SIMD and twice the time of the stock kernel.
Bitwise equal: the same dot2 order, the same 64-key tiles, the same summation tree (pairs, 8 keys, then 16, 32, 64), and
scale and max fused for keys 0, 1, 2, 4 and 6 of every 8 only, as hipcc compiled the stock kernel. So check again
(bench/comfyui/attn_equal.py) after a change of compiler or of the stock kernel.
ATTN_SG=0 or a file /tmp/attn_sg.off (A/B tests) goes back; ATTN_SG_ROWS sets the row threshold. Under 512 keys the stock kernel stays: repacking costs more than it saves there.
"""
ROOT = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/"

R=range
def sload(base,slot,off): return [f"s_load_dwordx16 s[{36+32*slot+16*q}:{36+32*slot+16*q+15}], s[{base}:{base+1}], {off+64*q}" for q in R(2)]
def qload(buf,off): return [f"global_load_dwordx4 v[{96+8*buf+4*h}:{99+8*buf+4*h}], v112, s[22:23]"+(f" offset:{off+1024*h}" if off+h else "") for h in R(2)]
LQ=(11,12,13,14,15,0)                     # Q IN LDS: these of the 16 chunks (8 dims x 128 rows, 2 KB) are read from LDS, see above
def qlds(buf,c): return [f"ds_read_b128 v[{96+8*buf+4*h}:{99+8*buf+4*h}], v113 offset:{20480+2048*LQ.index(c)+1024*h}" for h in R(2)]
def qpass(i,last=False,first=False):     # pass i scores chunks 2i and 2i+1 and fetches the two after that; i None: in the loop, all from L2
    o=[]                                 # first: a score's first dot2 adds to 0 instead of a cleared register
    for b in R(4):                       # a slot: 4 dim pairs x 8 keys, so the 4 dot2 on one score run back to back
        slot=b&1; o.append("s_waitcnt lgkmcnt(0)")
        o+=sload(30,0,0) if last and b==3 else sload(20,slot^1,(b+1)*128)     # the last pass fetches V instead
        buf=b//2
        if b%2==0:
            o.append("s_waitcnt vmcnt(0)"); c=None if i is None else 2*i+1+buf
            if b==0: o+=qlds(1,c) if c in LQ else qload(1,2048)
            elif not last: o+=qlds(0,c) if c in LQ else ["s_add_u32 s22, s22, 4096","s_addc_u32 s23, s23, 0"]+qload(0,0)
        for k in R(8):
            for h in R(2):
                for d in R(4): a=16*h+8*(b&1)+k; o.append(f"v_dot2_f32_f16 v{a}, s{36+32*slot+4*k+d}, v{96+8*buf+4*h+d}, "+("0" if first and b<2 and d==0 else f"v{a}"))
    return o
def qk():                                # K slot 0 and Q chunk 0 are there already: gen() or the tile before fetched them
    adv=["s_add_u32 s20, s20, 512","s_addc_u32 s21, s21, 0"]
    o=["s_mov_b32 s24, 4"]+qpass(0,first=True)+adv+["1:"]+qpass(None)+adv+["s_sub_u32 s24, s24, 1","s_cmp_lg_u32 s24, 0","s_cbranch_scc1 1b"]
    for i in (5,6): o+=qpass(i)+adv
    return o+qpass(7,last=True)+["s_sub_u32 s22, s22, 20480","s_subb_u32 s23, s23, 0"]
def prio(hi,lo): return ["s_bitcmp1_b32 s29, 1","s_cbranch_scc1 6f",f"s_setprio {lo}","s_branch 7f","6:",f"s_setprio {hi}","7:"]   # PRIORITY, see above
# LDS: P [8 groups of 4 pairs][128 rows][16 B] 16 KB; max [wave][128] at 16384; sums [wave][128] at 18432; Q [6 chunks][128 rows][16 B] at 20480
# v112 lane*16; v113 base+lane*16; v114 base+lane*4; v115 = v113+wave*4096; v116 = v114+wave*512; v117/118 m_run; v119/120 l_run
def soft():
    o=[]; e=o.append
    e("s_cmp_ge_i32 s28, 16"); e("s_cbranch_scc1 2f")
    for c in R(15,-1,-1): e(f"s_cmp_gt_i32 s28, {c}"); e("s_cbranch_scc1 2f"); e(f"v_mov_b32 v{c}, s27"); e(f"v_mov_b32 v{16+c}, s27")
    e("2:")
    for h in R(2):
        m=96+h; r=16*h                   # the largest raw score; scaled once, after the four waves' maxima
        e(f"v_max3_f32 v{m}, v{r}, v{r+1}, v{r+2}")
        for c in R(3,15,2): e(f"v_max3_f32 v{m}, v{m}, v{r+c}, v{r+c+1}")
        e(f"v_max_f32 v{m}, v{m}, v{r+15}")
        e(f"ds_write_b32 v116, v{96+h} offset:{16384+256*h}")
    e("s_waitcnt lgkmcnt(0)"); e("s_barrier")
    for h in R(2):
        for w in R(4): e(f"ds_read_b32 v{98+4*h+w}, v114 offset:{16384+512*w+256*h}")
    e("s_waitcnt lgkmcnt(0)")
    for h in R(2):
        x=98+4*h; m=96+h
        e(f"v_max3_f32 v{m}, v{x}, v{x+1}, v{x+2}"); e(f"v_max_f32 v{m}, v{m}, v{x+3}"); e(f"v_mul_f32 v{m}, s25, v{m}")
    # a -> v106+h, beta -> v108+h
    for h in R(2):
        m=96+h; mr=117+h
        e(f"v_max_f32 v98, v{mr}, v{m}"); e(f"v_sub_f32 v{106+h}, v{mr}, v98"); e(f"v_mul_f32 v{106+h}, s26, v{106+h}"); e(f"v_exp_f32 v{106+h}, v{106+h}")
        e(f"v_sub_f32 v{108+h}, v{m}, v98"); e(f"v_mul_f32 v{108+h}, s26, v{108+h}"); e(f"v_exp_f32 v{108+h}, v{108+h}"); e(f"v_mov_b32 v{mr}, v98")
    for h in R(2):
        for j in R(2):
            for c in R(0,8,2):
                i=8*j+c
                for q in (0,1):
                    k=i+q; r=16*h+k; t=98+q
                    if k%8 in (0,1,2,4,6): e(f"v_fma_f32 v{t}, s25, v{r}, -v{96+h}")
                    else: e(f"v_mul_f32 v{t}, s25, v{r}"); e(f"v_sub_f32 v{t}, v{t}, v{96+h}")
                    e(f"v_mul_f32 v{t}, s26, v{t}")
                for q in (0,1): e(f"v_exp_f32 v{98+q}, v{98+q}")
                for q in (0,1): e(f"v_mul_f32 v{98+q}, v{108+h}, v{98+q}")
                d=16*h+i//2              # a score already used: the pair of P goes there, the second half through SDWA
                e(f"v_cvt_f16_f32 v{d}, v98"); e(f"v_cvt_f16_f32_sdwa v{d}, v99 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD")
                if c==0: e(f"v_add_f32 v{103+j}, v98, v99")
                else: e("v_add_f32 v102, v98, v99"); e(f"v_add_f32 v{103+j}, v{103+j}, v102")
        e("v_add_f32 v103, v103, v104"); e(f"ds_write_b32 v116, v103 offset:{18432+256*h}")
        for j in R(2): e(f"ds_write_b128 v115, v[{16*h+4*j}:{16*h+4*j+3}] offset:{2048*j+1024*h}")
    e("s_waitcnt lgkmcnt(0)"); e("s_barrier")
    for h in R(2):
        for w in R(4): e(f"ds_read_b32 v{96+4*h+w}, v114 offset:{18432+512*w+256*h}")
    o.extend(pload(0,0))
    for h in R(2):                       # times 1 changes nothing: left out when none of the 64 rows found a larger score
        e(f"v_cmp_neq_f32 vcc, 1.0, v{106+h}"); e(f"s_cbranch_vccz {4+h}f")
        for i in R(32): e(f"v_mul_f32 v{32+32*h+i}, v{32+32*h+i}, v{106+h}")
        e(f"{4+h}:")
    e("s_waitcnt lgkmcnt(0)")
    for h in R(2):
        x=96+4*h; e(f"v_add_f32 v{x}, v{x}, v{x+1}"); e(f"v_add_f32 v{x+2}, v{x+2}, v{x+3}"); e(f"v_add_f32 v{x}, v{x}, v{x+2}"); e(f"v_fma_f32 v{119+h}, v{119+h}, v{106+h}, v{x}")
    return o
def pload(buf,j): return [f"ds_read_b128 v[{16*buf+8*h+4*u}:{16*buf+8*h+4*u+3}], v113 offset:{2048*(2*j+u)+1024*h}" for h in R(2) for u in R(2)]
def pv():                                # the P buffers live where the scores were, 8 key pairs each
    o=[]
    for p in R(32):                      # a slot: 8 key pairs x 4 dims, so the 8 dot2 on one sum run back to back
        slot=p&1; j=p//8; buf=j&1
        if p==24: o+=["global_load_dword v122, v121, s[20:21] offset:-3584","global_load_dword v122, v121, s[30:31]"]   # PREFETCH, see above
        if p: o.append("s_waitcnt lgkmcnt(0)")
        if p%8==0 and j<3: o+=pload(buf^1,j+1)
        if p==28: o+=qlds(0,0)
        o+=sload(30,slot^1,(p+1)*128) if p<31 else sload(20,0,16384-7*512)    # the next tile's first K
        for i in R(4):
            for h in R(2):
                for q in R(8): a=32+32*h+4*(p%8)+i; o.append(f"v_dot2_f32_f16 v{a}, v{16*buf+8*h+q}, s{36+32*slot+4*q+i}, v{a}")
    return o


def tile():
    o=["s_waitcnt vmcnt(0) lgkmcnt(0)"]+qlds(0,0)+sload(20,0,0)+["3:"]+prio(3,2)+qk()+soft()+prio(1,0)+pv()
    return o+[f"s_add_u32 s20, s20, {16384-7*512}","s_addc_u32 s21, s21, 0","s_add_u32 s30, s30, 16384","s_addc_u32 s31, s31, 0",
              "s_sub_i32 s28, s28, 64","s_sub_u32 s29, s29, 1","s_cmp_lg_u32 s29, 0","s_cbranch_scc1 3b","s_waitcnt vmcnt(0) lgkmcnt(0)"]
def gen():
    return "#define SG_TILE4 \\\n" + " \\\n".join(f'  "{x}\\n"' for x in tile()) + "\n"


CU = r'''// ---- SGPR kernel (mi50-engine patch 16) ----
// k -> [B*H][64-key tile][4 waves][16 chunks][16 keys][4 pairs of dims] dwords; v -> [B*H][tile][4 waves][4 chunks]
// [8 x 4 dims][8 key pairs][4 dims] dwords
__global__ void __launch_bounds__(256) sg_pack_kv(const u4* __restrict__ k, const u4* __restrict__ v, u4* __restrict__ pk, u4* __restrict__ pv, int SK, int H, int NT_) {
    __shared__ __align__(16) uint32_t Lk[64][64]; __shared__ __align__(16) uint32_t Lv[64][64];
    const int t = threadIdx.x, bh = blockIdx.x, kt = blockIdx.y, b = bh / H, h = bh - b * H;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int id = t + 256 * i, key = id >> 4, c = id & 15; const int64_t at = ((int64_t)(b * SK + imin(kt * 64 + key, SK - 1)) * H + h) * 16 + c;
        *(u4*)&Lk[key][c * 4] = k[at]; *(u4*)&Lv[key][c * 4] = v[at];
    }
    __syncthreads();
    const int64_t base = ((int64_t)bh * NT_ + kt) * 1024;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int o = t + 256 * i, w = o >> 8;
        pk[base + o] = *(const u4*)&Lk[w * 16 + (o & 15)][((o >> 4) & 15) * 4];
        { const int p = ((o >> 6) & 3) * 8 + (o & 7), dd = (((o >> 3) & 7) * 4 + w * 32) / 2; const uint32_t a0 = Lv[2 * p][dd], a1 = Lv[2 * p][dd + 1], b0 = Lv[2 * p + 1][dd], b1 = Lv[2 * p + 1][dd + 1];
          pv[base + o] = make_uint4(pk_lo(a0, b0), pk_hi(a0, b0), pk_lo(a1, b1), pk_hi(a1, b1)); }
    }
}
// q: [B*H][128 rows][16 chunks][128 rows] 16 bytes
__global__ void __launch_bounds__(256) sg_pack_q(const u4* __restrict__ q, u4* __restrict__ pq, int SQ, int H, int G) {
    const int bh = blockIdx.x, g = blockIdx.y, b = bh / H, h = bh - b * H;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int id = threadIdx.x + 256 * i, r = id >> 4, c = id & 15;
        pq[((int64_t)bh * G + g) * 2048 + c * 128 + r] = q[((int64_t)(b * SQ + imin(g * 128 + r, SQ - 1)) * H + h) * 16 + c];
    }
}
#define RFL(x) __builtin_amdgcn_readfirstlane((int)(x))
__global__ void __launch_bounds__(256) sg_attn(const uint32_t* pq, const uint32_t* pk, const uint32_t* pv, __half* __restrict__ out, int SQ, int SK, int H, float sm_scale, int NT_, int G, int KSo, int ORD) {   // KSo: the output goes out as patch 13 packs x, K = H * 128
    __shared__ __align__(16) char LX[32768];
    const int w = RFL(threadIdx.x >> 6), lane = threadIdx.x & 63, bi = blockIdx.x, bh = bi / (ORD * G) * ORD + bi % ORD, g = bi / ORD % G, b = bh / H, h = bh - b * H;
    register float a0 asm("v32") = 0.f; register float a1 asm("v33") = 0.f; register float a2 asm("v34") = 0.f; register float a3 asm("v35") = 0.f; register float a4 asm("v36") = 0.f; register float a5 asm("v37") = 0.f; register float a6 asm("v38") = 0.f; register float a7 asm("v39") = 0.f; register float a8 asm("v40") = 0.f; register float a9 asm("v41") = 0.f; register float a10 asm("v42") = 0.f; register float a11 asm("v43") = 0.f; register float a12 asm("v44") = 0.f; register float a13 asm("v45") = 0.f; register float a14 asm("v46") = 0.f; register float a15 asm("v47") = 0.f; register float a16 asm("v48") = 0.f; register float a17 asm("v49") = 0.f; register float a18 asm("v50") = 0.f; register float a19 asm("v51") = 0.f; register float a20 asm("v52") = 0.f; register float a21 asm("v53") = 0.f; register float a22 asm("v54") = 0.f; register float a23 asm("v55") = 0.f; register float a24 asm("v56") = 0.f; register float a25 asm("v57") = 0.f; register float a26 asm("v58") = 0.f; register float a27 asm("v59") = 0.f; register float a28 asm("v60") = 0.f; register float a29 asm("v61") = 0.f; register float a30 asm("v62") = 0.f; register float a31 asm("v63") = 0.f; register float a32 asm("v64") = 0.f; register float a33 asm("v65") = 0.f; register float a34 asm("v66") = 0.f; register float a35 asm("v67") = 0.f; register float a36 asm("v68") = 0.f; register float a37 asm("v69") = 0.f; register float a38 asm("v70") = 0.f; register float a39 asm("v71") = 0.f; register float a40 asm("v72") = 0.f; register float a41 asm("v73") = 0.f; register float a42 asm("v74") = 0.f; register float a43 asm("v75") = 0.f; register float a44 asm("v76") = 0.f; register float a45 asm("v77") = 0.f; register float a46 asm("v78") = 0.f; register float a47 asm("v79") = 0.f; register float a48 asm("v80") = 0.f; register float a49 asm("v81") = 0.f; register float a50 asm("v82") = 0.f; register float a51 asm("v83") = 0.f; register float a52 asm("v84") = 0.f; register float a53 asm("v85") = 0.f; register float a54 asm("v86") = 0.f; register float a55 asm("v87") = 0.f; register float a56 asm("v88") = 0.f; register float a57 asm("v89") = 0.f; register float a58 asm("v90") = 0.f; register float a59 asm("v91") = 0.f; register float a60 asm("v92") = 0.f; register float a61 asm("v93") = 0.f; register float a62 asm("v94") = 0.f; register float a63 asm("v95") = 0.f;
    register float m0_ asm("v117") = NEG_BIG; register float m1_ asm("v118") = NEG_BIG; register float l0 asm("v119") = 0.f; register float l1 asm("v120") = 0.f;
    const int lb = (int)(uintptr_t)LX;
    register int r112 asm("v112") = lane * 16; register int r113 asm("v113") = lb + lane * 16; register int r114 asm("v114") = lb + lane * 4;
    register int r121 asm("v121") = lane * 64 + 16384; register int r115 asm("v115") = lb + lane * 16 + w * 4096; register int r116 asm("v116") = lb + lane * 4 + w * 512;
    register float s25_ asm("s25") = sm_scale; register float s26_ asm("s26") = LOG2E; register float s27_ asm("s27") = NEG_BIG;
    const uint64_t qa = (uint64_t)(pq + ((int64_t)bh * G + g) * 8192);
    {   // Q IN LDS: chunks 11 to 15 and 0, 3 KB a wave
#pragma unroll
        for (int i = 0; i < 3; ++i) { const int j = w * 3 + i, c = (j >> 1) < 5 ? 11 + (j >> 1) : 0, e = (j & 1) * 64 + lane; ((u4*)(LX + 20480))[(j >> 1) * 128 + e] = ((const u4*)qa)[c * 128 + e]; }
    }
    __syncthreads();
    uint64_t ka = (uint64_t)(pk + ((int64_t)bh * NT_) * 4096 + w * 1024), va = (uint64_t)(pv + ((int64_t)bh * NT_) * 4096 + w * 1024);
    {   // the loop over the key tiles is in the asm
        const int live = SK - w * 16;
        register int r20 asm("s20") = RFL(ka); register int r21 asm("s21") = RFL(ka >> 32); register int r22 asm("s22") = RFL(qa); register int r23 asm("s23") = RFL(qa >> 32);
        register int r28 asm("s28") = RFL(live); register int r29 asm("s29") = RFL(NT_); register int r30 asm("s30") = RFL(va); register int r31 asm("s31") = RFL(va >> 32);
        asm volatile(SG_TILE4 : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7), "+v"(a8), "+v"(a9), "+v"(a10), "+v"(a11), "+v"(a12), "+v"(a13), "+v"(a14), "+v"(a15), "+v"(a16), "+v"(a17), "+v"(a18), "+v"(a19), "+v"(a20), "+v"(a21), "+v"(a22), "+v"(a23), "+v"(a24), "+v"(a25), "+v"(a26), "+v"(a27), "+v"(a28), "+v"(a29), "+v"(a30), "+v"(a31), "+v"(a32), "+v"(a33), "+v"(a34), "+v"(a35), "+v"(a36), "+v"(a37), "+v"(a38), "+v"(a39), "+v"(a40), "+v"(a41), "+v"(a42), "+v"(a43), "+v"(a44), "+v"(a45), "+v"(a46), "+v"(a47), "+v"(a48), "+v"(a49), "+v"(a50), "+v"(a51), "+v"(a52), "+v"(a53), "+v"(a54), "+v"(a55), "+v"(a56), "+v"(a57), "+v"(a58), "+v"(a59), "+v"(a60), "+v"(a61), "+v"(a62), "+v"(a63), "+v"(m0_), "+v"(m1_), "+v"(l0), "+v"(l1), "+s"(r20), "+s"(r21), "+s"(r22), "+s"(r23), "+s"(r28), "+s"(r29), "+s"(r30), "+s"(r31)
            : "v"(r112), "v"(r113), "v"(r114), "v"(r115), "v"(r116), "v"(r121), "s"(s25_), "s"(s26_), "s"(s27_)
            : "s24", "scc", "vcc", "memory", "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31","v96","v97","v98","v99","v100","v101","v102","v103","v104","v105","v106","v107","v108","v109","v110","v111", "v122", "s36","s37","s38","s39","s40","s41","s42","s43","s44","s45","s46","s47","s48","s49","s50","s51","s52","s53","s54","s55","s56","s57","s58","s59","s60","s61","s62","s63","s64","s65","s66","s67","s68","s69","s70","s71","s72","s73","s74","s75","s76","s77","s78","s79","s80","s81","s82","s83","s84","s85","s86","s87","s88","s89","s90","s91","s92","s93","s94","s95","s96","s97","s98","s99");
    }
    if (g * 128 + lane + 0 < SQ) { const float l = l0, rcp = l > 0.f ? 1.f / l : 0.f; const int rr = g * 128 + lane + 0, st = KSo ? 32 : 1; u4* o = KSo ? (u4*)out + ((int64_t)(rr >> 5) * KSo + (h * 16 + w * 4) * 4) * 8 + (rr & 31) : (u4*)(out + ((int64_t)(b * SQ + rr) * H + h) * 128 + w * 32);
        o[0] = make_uint4((__half_as_ushort(__float2half(a0 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a1 * rcp)) << 16)), (__half_as_ushort(__float2half(a2 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a3 * rcp)) << 16)), (__half_as_ushort(__float2half(a4 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a5 * rcp)) << 16)), (__half_as_ushort(__float2half(a6 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a7 * rcp)) << 16)));
        o[1 * st] = make_uint4((__half_as_ushort(__float2half(a8 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a9 * rcp)) << 16)), (__half_as_ushort(__float2half(a10 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a11 * rcp)) << 16)), (__half_as_ushort(__float2half(a12 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a13 * rcp)) << 16)), (__half_as_ushort(__float2half(a14 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a15 * rcp)) << 16)));
        o[2 * st] = make_uint4((__half_as_ushort(__float2half(a16 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a17 * rcp)) << 16)), (__half_as_ushort(__float2half(a18 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a19 * rcp)) << 16)), (__half_as_ushort(__float2half(a20 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a21 * rcp)) << 16)), (__half_as_ushort(__float2half(a22 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a23 * rcp)) << 16)));
        o[3 * st] = make_uint4((__half_as_ushort(__float2half(a24 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a25 * rcp)) << 16)), (__half_as_ushort(__float2half(a26 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a27 * rcp)) << 16)), (__half_as_ushort(__float2half(a28 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a29 * rcp)) << 16)), (__half_as_ushort(__float2half(a30 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a31 * rcp)) << 16))); }
    if (g * 128 + lane + 64 < SQ) { const float l = l1, rcp = l > 0.f ? 1.f / l : 0.f; const int rr = g * 128 + lane + 64, st = KSo ? 32 : 1; u4* o = KSo ? (u4*)out + ((int64_t)(rr >> 5) * KSo + (h * 16 + w * 4) * 4) * 8 + (rr & 31) : (u4*)(out + ((int64_t)(b * SQ + rr) * H + h) * 128 + w * 32);
        o[0] = make_uint4((__half_as_ushort(__float2half(a32 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a33 * rcp)) << 16)), (__half_as_ushort(__float2half(a34 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a35 * rcp)) << 16)), (__half_as_ushort(__float2half(a36 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a37 * rcp)) << 16)), (__half_as_ushort(__float2half(a38 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a39 * rcp)) << 16)));
        o[1 * st] = make_uint4((__half_as_ushort(__float2half(a40 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a41 * rcp)) << 16)), (__half_as_ushort(__float2half(a42 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a43 * rcp)) << 16)), (__half_as_ushort(__float2half(a44 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a45 * rcp)) << 16)), (__half_as_ushort(__float2half(a46 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a47 * rcp)) << 16)));
        o[2 * st] = make_uint4((__half_as_ushort(__float2half(a48 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a49 * rcp)) << 16)), (__half_as_ushort(__float2half(a50 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a51 * rcp)) << 16)), (__half_as_ushort(__float2half(a52 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a53 * rcp)) << 16)), (__half_as_ushort(__float2half(a54 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a55 * rcp)) << 16)));
        o[3 * st] = make_uint4((__half_as_ushort(__float2half(a56 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a57 * rcp)) << 16)), (__half_as_ushort(__float2half(a58 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a59 * rcp)) << 16)), (__half_as_ushort(__float2half(a60 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a61 * rcp)) << 16)), (__half_as_ushort(__float2half(a62 * rcp)) | ((uint32_t)__half_as_ushort(__float2half(a63 * rcp)) << 16))); }
}
static inline int sg_order(int heads, int SK) { return SK < 3072 && heads % 4 == 0 ? 4 : 1; }
extern "C" int64_t gfx906_attn_sg_bytes(int B, int SQ, int SK, int H) { return (int64_t)B * H * (((SK + 63) / 64) * 2 + ((SQ + 127) / 128) * 2) * 16384 + 3 * 4096; }
extern "C" int gfx906_attn_sg(const void* q, const void* k, const void* v, void* out, void* tmp, int B, int SQ, int SK, int H, float scale, void* stream) {
    const int T = (SK + 63) / 64, G = (SQ + 127) / 128; hipStream_t st = (hipStream_t)stream;
    char *pk = (char*)tmp, *pv = pk + (int64_t)B * H * T * 16384 + 4096, *pq = pv + (int64_t)B * H * T * 16384 + 4096;
    sg_pack_kv<<<dim3(B * H, T), 256, 0, st>>>((const u4*)k, (const u4*)v, (u4*)pk, (u4*)pv, SK, H, T);
    sg_pack_q<<<dim3(B * H, G), 256, 0, st>>>((const u4*)q, (u4*)pq, SQ, H, G);
    sg_attn<<<dim3(G * B * H), 256, 0, st>>>((const uint32_t*)pq, (const uint32_t*)pk, (const uint32_t*)pv, (__half*)out, SQ, SK, H, scale, T, G, 0, sg_order(B * H, SK));
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
// For nodes/fused_block.py: q and k were packed by the kernel that normalizes and rotates them; here only the first P
// keys (the cached prompt) and v are. out in patch 13's x layout.
__global__ void __launch_bounds__(256) sg_pack_k_prefix(const u4* __restrict__ k, u4* __restrict__ pk, int P, int H, int NT_) {
    const int t = threadIdx.x, h = blockIdx.x, kt = blockIdx.y;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int o = t + 256 * i, key = kt * 64 + (o >> 8) * 16 + (o & 15);
        if (key < P) pk[((int64_t)h * NT_ + kt) * 1024 + o] = k[((int64_t)key * H + h) * 16 + ((o >> 4) & 15)];
    }
}
__global__ void __launch_bounds__(256) sg_pack_v2(const u4* __restrict__ vp, const u4* __restrict__ v, u4* __restrict__ pv, int P, int SK, int H, int NT_) {
    __shared__ __align__(16) uint32_t Lv[64][64];
    const int t = threadIdx.x, h = blockIdx.x, kt = blockIdx.y;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int id = t + 256 * i, key = imin(kt * 64 + (id >> 4), SK - 1), c = id & 15; const u4* s = key < P ? vp : v;
        *(u4*)&Lv[id >> 4][c * 4] = s[((int64_t)(key < P ? key : key - P) * H + h) * 16 + c];
    }
    __syncthreads();
    const int64_t base = ((int64_t)h * NT_ + kt) * 1024;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int o = t + 256 * i, w = o >> 8, p = ((o >> 6) & 3) * 8 + (o & 7), dd = (((o >> 3) & 7) * 4 + w * 32) / 2; const uint32_t a0 = Lv[2 * p][dd], a1 = Lv[2 * p][dd + 1], b0 = Lv[2 * p + 1][dd], b1 = Lv[2 * p + 1][dd + 1];
        pv[base + o] = make_uint4(pk_lo(a0, b0), pk_hi(a0, b0), pk_lo(a1, b1), pk_hi(a1, b1));
    }
}
extern "C" int gfx906_attn_sg_packed(const void* kp, const void* vp, const void* v, void* px, void* tmp, int P, int SQ, int SK, int H, int KSo, float scale, void* stream) {
    const int T = (SK + 63) / 64, G = (SQ + 127) / 128; hipStream_t st = (hipStream_t)stream;
    char *pk = (char*)tmp, *pv = pk + (int64_t)H * T * 16384 + 4096, *pq = pv + (int64_t)H * T * 16384 + 4096;
    if (P) sg_pack_k_prefix<<<dim3(H, (P + 63) / 64), 256, 0, st>>>((const u4*)kp, (u4*)pk, P, H, T);
    sg_pack_v2<<<dim3(H, T), 256, 0, st>>>((const u4*)vp, (const u4*)v, (u4*)pv, P, SK, H, T);
    sg_attn<<<dim3(G * H), 256, 0, st>>>((const uint32_t*)pq, (const uint32_t*)pk, (const uint32_t*)pv, (__half*)px, SQ, SK, H, scale, T, G, KSo, sg_order(H, SK));
    hipError_t e = hipGetLastError(); return e == hipSuccess ? 0 : (int)e;
}
'''

PY = [
    ("import ctypes\n", "import ctypes\nimport os\n"),
    ("_LIB = None\n", "# From this many query rows on, head dim 128 takes the kernel that reads k and v through SGPRs (same bits, mi50-engine\n# patch 16). ATTN_SG=0 or a file /tmp/attn_sg.off (A/B tests) goes back to the LDS one.\nSG_ROWS = int(os.environ.get(\"ATTN_SG_ROWS\", \"512\")) if os.environ.get(\"ATTN_SG\", \"1\") == \"1\" else 1 << 30\nSG_KEYS = 512   # with fewer keys the repacking costs more than it saves\n\n_LIB = None\n"),
    ("    _LIB = lib\n", "    lib.gfx906_attn_sg_bytes.restype, lib.gfx906_attn_sg_bytes.argtypes = ctypes.c_int64, [ctypes.c_int] * 4\n    lib.gfx906_attn_sg.restype = ctypes.c_int\n    lib.gfx906_attn_sg.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]\n    _LIB = lib\n"),
    ("    rc = _LIB.gfx906_attn_fwd(", "    if d == 128 and sq >= SG_ROWS and k.shape[1] >= SG_KEYS and not os.path.exists(\"/tmp/attn_sg.off\"):\n        # the caching allocator reuses this only for later work on this stream\n        tmp = torch.empty(_LIB.gfx906_attn_sg_bytes(b, sq, k.shape[1], h), device=q.device, dtype=torch.uint8)\n        rc = _LIB.gfx906_attn_sg(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), tmp.data_ptr(), b, sq, k.shape[1], h,\n                                 ctypes.c_float(scale), ctypes.c_void_p(stream))\n        if rc != 0:\n            raise RuntimeError(f\"gfx906 HIP attention launch failed ({rc})\")\n        return out\n    rc = _LIB.gfx906_attn_fwd("),
]

p = ROOT + "arch/gfx906/kernels/hip_attn.cu"
s = open(p).read()
at = 'extern "C" int gfx906_attn_fwd('
assert s.count(at) == 1 and "gfx906_attn_sg" not in s
open(p, "w").write(s.replace(at, gen() + CU + at))

p = ROOT + "kernels/hip/attention.py"
s = open(p).read()
for a, b in PY:
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
open(p, "w").write(s)
print("16: fp16 attention with k and v in SGPRs")
