# Ruby: the fastest of the three here

[Ruby](https://github.com/G0ldd1/ruby-gfx906) (MIT), an inference engine written for gfx906, at a release (`REF` in
`build.sh`, default v2.2.4), plus the patches in `patches/`. Ruby has its own GPU kernels for this card (decode matvecs, MoE experts,
Gated DeltaNet, QSA attention), MTP drafting that checks drafts in fewer passes over the weights, and drafts copied
from the chat for file edits. Its API is OpenAI-compatible and returns the same `timings` llama-server does, so
tools written for llama-server work with it.

## Our improvements

| | Setting | Effect on one card |
|---|---|---|
| Qwen's MTP head of 2026-12-07 | `--mtp-file` with `mtp-Qwen4-35B-A3B-1207-Q8_0.gguf` | better drafts (the head file sets depth 4, gap 4) |
| Kernel table (until 2.1.3) | `G9_TUNE` | Ruby's tuned choices for UD-Q4_K_XL; with 2.2.2's fast kernels it costs prompts 6 %, so it is empty |
| System-prompt checkpoint | `G9_SYS_CHECKPOINT=1` | new coding-agent session: first token 17 s -> 0.4 s |
| Prompt chunk 2048 | `G9_PCHUNK=2048` | prompts +7 % |
| Q8-dense model file (replaced) | `../model/hybrid.py` | prompts +8 %, replies +15-28 % |
| **UD-Q4_K_XL model file** | `../model/udxl.sh` + `G9_TUNE` | on top of Q8-dense: prompts +6-9 %, replies +31-41 % |
| Conversations kept in RAM | `G9_CHAT_RESUME_MB=8192` (with `--ulimit memlock=-1`) | a chat that comes back to a card is not read again |
| **Chats shared by all cards** (2026-12-31) | `patches/40-shared-chat-memory.patch`; `G9_CHAT_SHARE=/share/chats` on a tmpfs mounted in every container, `G9_CHAT_SHARE_MB=24576`, `--ulimit memlock=-1` | a chat that moves to another card is restored there instead of read again: first text at 5K / 12K / 37K / 60K tokens 2089 / 4518 / 16012 / 27491 -> 106 / 103 / 187 / 250 ms. Replies are those of a chat that stayed on its card (22 of 22, chats hopping between two cards at every turn); writing speed unchanged |
| **Ruby 2.1.3** | `REF` in `build.sh` | prompts +6-8 % (6.5K-52K tokens), new agent session 13.8 -> 12.8 s |
| **Ruby 2.2.2 fast Qwen4 kernels** | the 18 `G9_R*` switches in `Dockerfile` (G9_FAST turns them on only for a file named `Qwen4-35B-A3B`), `G9_TUNE` empty | 190 W: chat 167.8 -> 192.3, code 219.6 -> 258.3, programming 235.6 -> 273.6, edit 299.3 -> 342.0 tok/s (+14-18 %); prompts +8-9 %. Same text on every test |
| **Upstream PRs #69, #66, #65 (aberthondeleo)** ported to 2.2.2 | `patches/04-upstream-r25-r27-code.patch`; `G9_R25_ASM=1 G9_R23_CODE=1` in `Dockerfile`, `G9_R6_HC=1 G9_R27_HC=1` with `-e` | all four, 190 W: chat 192 -> 213 (+11 %), code 258 -> 277 (+7 %), programming 276 -> 292 (+6 %), edit +2 %, prompts unchanged. Same text (seeds, code.py, greedy after 4.9K-48.6K prompts, answers.py). R6/R27 spin-wait without a time limit until upstream's next release. #65's `G9_R23_KARG` needs patch 06 (below) |
| **Ruby 2.2.4** (2026-12-30) | `REF` in `build.sh` | has patches 04-07, 09, 10, 13-18, 20-23, 25, 27 and 28 itself (our PR #119 and others), its own version of 03 (`G9_LOOKUP_TRAIL`) and 11 (`G9_MTP_FILL`); 02 was off and is dropped. Left in `patches/`: 08 (query tile order), 12, 19, 31. Rows below that name a dropped patch describe 2.2.2. Not measured yet |
| **MoE route on the GPU in prompts** | `G9_MOE_DEV=1` | prompts +0.7 % (26K 1710 -> 1721 T/s, 52K 1674 -> 1686), replies the same |
| **Prefill GEMM block order** | `G9_MMQ_SWZ=0` in `Dockerfile` | prompts +8 % (pp8192 2121 -> 2295 tok/s): the default order has resident blocks write the same 128 columns at one row stride, camping on a few HBM channels (hc up projection 1010 -> 401 us). Block order only, same bits |
| **GDN prefill scan in fewer instructions** (2026-12-25) | `patches/05-gdn-scan-fewer-instructions.patch`, on (`G9_GDN_SCAN2=0` turns it off) | prompts +1.7 % more; with the above: 16K 1981 -> 2165 (+9.3 %), 65K 1852 -> 2053 (+10.9 %), 130K 1793 -> 1947 (+8.6 %) tok/s, decode unchanged. Same math order; seeds, code.py and greedy hashes after 4.9K-48.6K prompts match 2.2.2-3e146bf |
| **Launch arguments in VRAM** (`G9_R23_KARG`, 2026-12-25) | `patches/06-karg-window-without-coherent.patch`; `G9_R23_KARG=1` in `Dockerfile` | replies +5-6 % (chat 213.2 -> 226.6, code 278.1 -> 294.9, edit 351.5 -> 367.7, code.py 293.9 -> 309.3 tok/s), prompts +0.7 %. The window asked for `AMDGPU_GEM_CREATE_COHERENT`, which the in-tree amdgpu of kernel 6.12 rejects (EINVAL); the code orders its writes with sfence + HDP flush itself. Same hashes |
| **Sparse-attention selection in fewer microseconds** (2026-12-26) | `patches/07-qsa-select-fewer-microseconds.patch`, on (`G9_QSA_FAST=0` turns it off) | replies at 50-65K tokens +2.2 % (230.2 -> 235.3 tok/s), at 90-98K +4-5 %; below 8K unchanged. Same hashes; old and new kernels side by side: 84,000 groups, 0 differences |
| **QSA indexer of prompt groups at depth** (2026-12-26) | `patches/08-qsa-prompt-groups-at-depth.patch`; `G9_QSA_QG=512` in `Dockerfile` | 2048 new prompt tokens on a cached context: 64K 1.002 -> 0.967 s, 98K 1.064 -> 0.992 s, 123K 1.108 -> 1.016 s (with 07, card 7). Prompt groups use 07's top-K with shared-bin counts, not a bit-by-bit one: another 0.6-0.9 % at 32-98K (card 4: 98K 1.010-1.014 -> 1.003-1.005 s). Same hashes |
| **No archive of a replaced reply** (2026-12-26) | `patches/09-no-archive-of-a-replaced-reply.patch`, on (`G9_ARCH_TAIL=0` turns it off) | a follow-up that diverges inside the last reply no longer copies the conversation to host RAM first: at 90K 1.32 -> 1.00 s; dead copies no longer push other chats out of the resume budget |
| **Chat request prep on the CPU** (2026-12-26) | `patches/10-chat-request-prep.patch`, on (`G9_INPUT_QUICK=0`, `G9_SYS_CACHE=0`) | host work before the first token at 98K 264-290 -> 82 ms; first token of a 300-token follow-up at 98-107K 0.52-0.58 -> 0.32-0.34 s (with 07-09). Same prompt tokens, same hashes |
| **MTP head writes only its KV on prompts** (2026-12-26) | `patches/11-mtp-prompt-kv-only.patch`, on (`G9_MTP_PF_KV=0` turns it off) | follow-ups of 1-4K new tokens on a cached real-text context: 64K 1802 -> 1864 tok/s, 98K 1745 -> 1810 (+3.5-3.7 %); long agent bench follow-up prompts 1864 -> 1925. Replies unchanged. Same hashes, and the same drafts (per-cycle draft hashes over 29 requests); a first version that also skipped Q in the head's QKV GEMM changed the KV bits and later drafts |
| **Chat resume pins ahead** (2026-12-26) | `patches/12-chat-resume-pin-ahead.patch`, on (`G9_CHAT_RESUME_PIN=0`: pin on first use) | first conversation switch on a card at 64K 208 -> 67 ms, 34K 116 -> 40 ms; pins 3.5 GB host RAM per card at start. Same hashes |
| **Decode attention in half-head blocks** (2026-12-26) | `patches/13-qsa-attention-half-heads-a-block.patch`, on (`G9_ATTN_H=0` turns it off) | k_attn_sel with 4 of a KV head's 8 query heads a block and a verify's queries on grid y: at 79K 1/3/5 queries 31.5 -> 25.5, 58 -> 47, 81 -> 69 us; replies at 79K 218.0-218.9 -> 219.1-221.1 tok/s, agent --replay 240.4 -> 241.5. Same bits per head, same hashes |
| **GDN prefill alpha/beta, a weight row once** (2026-12-26) | `patches/14-gdn-prefill-alpha-beta-a-row-once.patch`, on (`G9_GDN_PRE3_AB=0` turns it off) | k_gdn_pf_pre3 at 2048 tokens 806 -> 421 us; follow-ups at 64K 1864 -> 1884 tok/s, 98K 1811 -> 1828, cold reads +1 %. Same hashes |
| **Follow-up tokenized past the cached part** (2026-12-26) | `patches/15-follow-up-prompt-tokenized-past-the-cached-part.patch`, on (`G9_TOK_CACHE=0` turns it off, `G9_TOK_CACHE_CHECK=1` checks every result) | host time before a 64-98K follow-up's read 82 -> 30 ms; 0 mismatches against a full tokenization over 361 prompts (special-token text, emoji/CJK, edits, concurrent clients). Same hashes |
| **Chat template rendered twice, not three times** (2026-12-26) | `patches/16-chat-template-rendered-twice-not-three-times.patch` | host time before a follow-up's read 30 -> 25 ms (with 15: 82 -> 25 ms, ~58 ms sooner to the first token). Same generation prompt on 40 requests, same hashes |
| **hc mixers write the next GEMM's int8 rows** (2026-12-26) | `patches/17-hc-mixer-int8-in-place.patch`, on (`G9_HC_PQ=0` turns it off) | one mixer on a 1968-token chunk 790 -> 550 us, every byte equal; cold reads 2-23K 2127 -> 2169 tok/s (+2.0 %), agent follow-up prompts +1.8 %. Same hashes |
| **QSA indexer keys piece-major** (2026-12-26) | `patches/18-qsa-indexer-piece-major.patch` | k_qs_score at 78K 1587 -> 1140 us (-28 %), same bits; new tokens on a cached 64K +1.7 %, 98K +2.4-2.5 %, agent follow-ups +1.8 %. Same hashes, same MTP drafts, chat resume restores the same |
| **n-gram table locked in the background** (2026-12-26) | `patches/19-ple-lock-in-background.patch`; `G9_PLE_LOCK=2` in `Dockerfile` | first cold read after a start ~100 ms faster (10837 -> 10741 ms at 20K), load not delayed; 11.5 GB of shared page cache locked |
| **Prompt GEMM hand-scheduled** (2026-12-26) | `patches/20-mmq-pf-hand-scheduled.patch` (generator `mmq_pf_asm.py`), on (`G9_PF_ASM=0` turns it off) | k_mmq_pf's k loop as one generated inline-asm block, each output's arithmetic unchanged: 10 shapes 4.5-8.6 % faster, bit-identical. In-model: prompts pp1k-32k +1.6-2.7 %, cold reads at 32-98K +1.7-1.9 %, follow-ups +1.5-2.2 %; replies unchanged. Same hashes and the same MTP drafts (29 requests) |
| **Expert prompt GEMMs share y** (2026-12-26) | `patches/21-tail4-shared-y-and-asm.patch` (generator `tail4_asm.py`), on (`G9_TAIL4_WB=1 G9_TAIL4_ASM=0` = before) | tail4 waited on its y loads: an item's 4 row groups now run as one 4-wave block sharing the scalar cache, and the Q4_K/Q5_K token loop is generated asm that loads the next 2 tokens' y while 2 compute, each lane's arithmetic unchanged: kernel 7-13.5 % faster, bit-identical. In-model: prompts pp4k-32k +2.3-2.4 %, cold reads at 32-98K +2.4-2.5 %, follow-ups +2.1-2.5 %; replies unchanged. Same hashes and the same MTP drafts (23 requests) |
| **Prompt attention V pass in asm** (2026-12-26) | `patches/22-qs-v2-chunk-loop-asm.patch` (generator `qsv_asm.py`), on (`G9_QSV_ASM=0` turns it off) | k_qs_v2 waited on its softmax and V loads; k_qs_v6 runs the chunk loop as generated asm with V a chunk ahead in a ring and the softmax values double-buffered, same instructions in the same order: kernel 20-29 % faster, bit-identical. In-model: prompts pp4k-32k +1.5-1.6 %, cold reads at 32-98K +1.7 %, follow-ups +1.4-2.0 %; replies unchanged. Same hashes and the same MTP drafts (23 requests) |
| **Prefill MoE glue** (2026-12-26) | `patches/23-moe-glue-wave-scan.patch`, on (`G9_MOE_GLUE=0` turns it off) | the four kernels between the router input and the expert GEMMs: router GEMM on 64x64 tiles with float4 loads (580 -> 466 us a 1890-token chunk), k_moe_group's offsets as a wave scan instead of a 256-step single-thread loop (115 -> 27 us), k_moe_route2 a wave a token (124 -> 46 us), k_moe_out in float4; same sum orders, bit-identical. In-model: cold reads +0.8 %, agent prompts +1.0-1.3 %; replies unchanged. Same hashes and the same MTP drafts (29 requests) |
| **Prompt hc mixers load first** (2026-12-26) | `patches/25-hc-mixer-loads-first.patch`, on (`G9_HC_MIX4=0` turns the new mixer off) | k_hc_post_norm_pq loads the norm weights, bo and inj with x before the block sum (-7 %); k_hc_mix_pq4 with hc fixed at compile time issues every stream's loads first, then the same sums in the same order (-22 %); both near the card's bandwidth, bit-identical. In-model: prompts +0.5-0.9 %; replies unchanged. Same hashes and the same MTP drafts (23 requests) |
| **GDN prompt scan in asm** (2026-12-27) | `patches/27-gdn-scan9.patch` (generator `scan9_asm.py`), on (`G9_GDN_SCAN9=0` goes back to c2) | the chunked delta-rule scan as one generated asm block per full chunk: k/q LDS reads without bank conflicts (8.0e7 -> 4.2e6), double-buffered LDS with one barrier a chunk, no branchy lane-0 store; the same per-step instructions in the same order. 2048 tokens 2.42 -> 1.55 ms (-36 %), bit-identical. In-model: prompts +2.7-3.2 %, depth reads +2.3-2.9 %, new 20K agent chat 8.96 -> 8.71 s; replies unchanged. Same hashes and the same MTP drafts (29 requests) |
| **Prompt GEMM with activations in SGPRs** (2026-12-27) | `patches/28-mmq-sg.patch` (generator `mmq_sg_asm.py`), on (`G9_MMQ_SG=0` goes back to k_mmq_pf) | at the 190 W cap k_mmq_pf held ~1400 MHz, and its energy went into operand delivery (VGPRs fed from LDS), not into v_dot4. k_mmq_sg: lane = row, a wave is one 64-row group x 32 tokens, activations by s_load_dwordx16 into SGPRs, no LDS, weights straight to VGPRs double-buffered, an L2 prefetch of the next superblock; per output the same arithmetic in the same order. The card holds ~1580-1670 MHz at the same 190 W. Harness -10.5..-18.4 %, bit-identical. In-model: prompts +4.2-4.7 %, cold reads 61K/80K -4.1 %, new 20K agent chat 8.89 -> 8.48 s; replies unchanged. Same hashes and the same MTP drafts (33 requests). N 1024 and split-K stay on k_mmq_pf |
| **swiglu in the expert up GEMM** (2026-12-27) | `patches/31-tail4-up-swiglu.patch`, on (`G9_T4_SWIGLU=0` turns it off) | the tail4 up launch does swiglu and the q8_1 rows for the down projection in its epilogue (4 rows a group), so k_swiglu_q8 and the up floats go; byte-identical over all 40 layers (`G9_T4_SWIGLU_CHECK=1`). In-model: prompts +0.4-0.9 %; replies unchanged. Same hashes and the same MTP drafts (29 requests) |
| **Edit lookups** from the gfx900 fork (its 5208b68) | `patches/03-...`, on | edits +1-2 %; follows a copy past its breaks and reads `grep -n` and diff output |
| Draft depth by chain probability, gfx900 fork (its 1f45ea1) | `patches/02-...`, off (`G9_MTP_JOINT=0`) | 3-6 % slower on the MI50 |
| Drafting with the sampler's draw (until 2.1.2-p1) | dropped | no net gain, see below |

### Patch 04: three upstream PRs on 2.2.2 (2026-12-25)

One card at 190 W, two rounds back to back against 2.2.2 with the fast kernels (tok/s):

| | 2.2.2 | + patch 04, all four switches |
|---|---|---|
| chat | 192.0 / 191.1 | 212.7 / 212.7 |
| Dutch | 178.6 / 178.3 | 198.4 / 198.0 |
| code | 258.3 / 258.2 | 277.8 / 276.3 |
| file edit | 342.9 / 342.3 | 349.1 / 349.6 |
| thinking | 173.9 / 172.7 | 192.4 / 192.6 |
| programming (`code.py`) | 275.7 / 276.0 | 292.4 / 292.9 |
| prompts 10.5K / 42K / 84K | 1937 / 1851 / 1775 | 1936 / 1853 / 1794 |

R25+R27 alone gave +3-7 %, R23_CODE about 3.5 % more. Where a 2.2.2 decode cycle (MTP, ~2 tokens, 10.0 ms) goes:
HC mixer 19.5 % (latency-bound), dense Q8_0 18 %, experts 26 % (Q6_K down 7.7 %), router 6 %, lm_head 6 %, GDN 5 %;
~450 launches at ~1.4 us. With the patch the mixer goes 23 -> 17.4 us and the Q6_K down 31.9 -> 22.5 us.
Not kept: `G9_PCHUNK` 1024/3072/4096 (changes the greedy text after long prompts; 2048 is fastest anyway), MTP gap 3/5
and draft vocab 98304 (noise), draft vocab 0 (-3 %), `G9_SPEC_ADAPT=1` (-7 to -12 %), HIP/CLR launch env
(`HIP_FORCE_DEV_KERNARG`, `ROC_SKIP_KERNEL_ARG_COPY`, `AMD_DIRECT_DISPATCH`: no change; the MI50's 16 GB BAR keeps
kernel arguments in host memory), `G9_HC_FN=2`, `G9_HC_UH=4`, `G9_ROUTER_B=0` (noise).

### Ruby 2.2.2 with its fast kernels (2026-12-24)

One MI50, production settings (`G9_PCHUNK=2048`, `G9_MOE_DEV=1`, `G9_SYS_CHECKPOINT=1`, 128K context, MTP 1207 head),
2.1.3 with `G9_TUNE` against 2.2.2 with patches 02 and 03 (ported) and the 18 switches. All 5 `seeds.py`, 5 greedy and
6 `code.py` hashes identical; `answers.py` passes (tool calls, image, 59K needle); 30 minutes of `code.py` + `seeds.py`
loops without a stall.

| tok/s | 190 W: 2.1.3 | 190 W: 2.2.2 fast | 225 W: 2.1.3 | 225 W: 2.2.2 fast |
|---|---|---|---|---|
| chat | 167.8 | 192.3 | 167.9 | 192.1 |
| code | 219.6 | 258.3 | 219.5 | 259.8 |
| file edit | 299.3 | 342.0 | 300.4 | 340.7 |
| programming (`code.py`) | 235.6 | 273.6 | 235.3 | 277.9 |
| prompts 10.5K / 42K / 84K | 1780 / 1694 / 1662 | 1933 / 1847 / 1789 | 1834 / 1762 / 1708 | 2007 / 1912 / 1838 |

2.2.2 with `G9_FAST=0` is as fast as 2.1.3: the gain is the kernels. Not used: the kernel table on top (prompts -6 %),
`G9_R5_ROUTER`/`G9_R6_HC` (within noise; upstream leaves them off after a stall), MTP depth 3 or 5 (-9 %).
v2.2.2's own Dockerfile does not build: its CMakeLists.txt needs `tests/fast-test.cpp`, which the Dockerfile and
`.dockerignore` leave out, so CI and `build.sh` add it.

### Ruby 2.1.3 with patches 02 and 03 (2026-12-18)

One MI50 at 150 W, UD-Q4_K_XL file, `bench/chat/suite.py` (`prefill.py`, `seeds.py` and `code.py`, six programming tasks as a
coding agent sends them). Every arm wrote the same text (same hashes), so only speed differs. Two rounds:

| tok/s | 2.1.2-p1 | 2.1.3 | 2.1.3 + 02 | **2.1.3 + 03, 02 off** |
|---|--:|--:|--:|--:|
| prompt 6.5K / 26K / 52K | 1549 / 1481 / 1446 | | | **1648 / 1598 / 1565** |
| new agent session, 20K tokens | 13.8 s | | | **12.8 s** |
| chat / code / edit | 163.5 / 212.7 / 281.7 | 163.9 / 213.1 / 281.7 | 154.6 / 205.7 / 268.3 | **164.0 / 213.5 / 285.5** |
| programming, all six / tool-call edit | 230.0 / 305.6 | 230.7 / 305.5 | 225.8 / 308.1 | 229.1 / **312.1** |

The 2.1.3 column is patch 03 with its switches off (`G9_LOOKUP_ANCHOR=0 G9_LOOKUP_SUBST=0 G9_LOOKUP_TIE=0
G9_LOOKUP_STRIP=1`), which drafts as 2.1.3 does. The MTP head's own settings stay best: a draft vocabulary of 32K or 98K
and patch 02's thresholds (`G9_MTP_PMIN` 0.4 / 0.6) gave 220-230 against 229-231 for programming.

### 190 W, and where a cycle's time goes (2026-12-18)

With both power supplies fed the cards run at 190 W (`rocm-smi --setpoweroverdrive 190`), the power Ruby's own figures are at. At
150 W the card sat at its cap while decoding (1386-1485 MHz of 1725). Card 7, production settings, same text:

| | 150 W | **190 W** | |
|---|--:|--:|--:|
| prompt 26K / 52K tokens | 1598 / 1565 | **1712 / 1674** | +7 % |
| new agent session, 20K tokens | 12.8 s | **12.0 s** | |
| chat / Dutch / thinking | 163.8 / 151.0 / 149.2 | **167.8 / 154.8 / 152.5** | +2-3 % |
| code / edit / tool-call edit | 213.1 / 285.7 / 312.2 | **220.0 / 298.9 / 326.1** | +3-5 % |
| programming, all six | 229.0 | **236.9** | +3 % |

`bench/chat/profile-cycle.sh` (g9-gen `G9_MTP_PROF` and rocprofv3, 150 W): an MTP cycle is 11.4 ms, of which the verify
pass is 9.8, the drafts 0.8 and host work 0.2; GPU time is the wall time, so host work and launch gaps (hipGraph) have
little to give. A token reads about 3 GB of weights (dense Q8_0 1.9 GB, 8 experts a layer 0.64, lm head 0.4) at about
385 GB/s. By kernel: dense Q8_0 matvecs 21 % of GPU time (~610 GB/s by our estimate), the hc mixers `k_hcfn` 16 %
(~190 GB/s), expert gate/up/down 28 %, the router 5 % (15 us for 2.1 MB), GDN 9 %, the lm head 7 %.

Tried after that, one card at 150 W (`bench/chat/ab.sh`), none kept:

| | programming | chat / code / edit | text |
|---|--:|--:|---|
| production | 229.0 | 163.8 / 213.1 / 285.7 | |
| `G9_GU_GMIN=4` / `2` (experts grouped from fewer columns) | 230.1 / - | 164.4 / 215.9 / 285.8, 162.4 / 214.7 / 286.0 | same |
| `G9_RS_HC=1 G9_RS_HC_FN=1` (Ruby's streamed hc mixers, off unless set) | 222.1 | 151.0 / 205.4 / 285.1 | **changed** |
| `tried/04-wider-lookup-verify.patch` (gfx900 fork 10427ff: lookup verify up to 16 columns) | 226.8 | 164.8 / 213.6 / **262.7** | same |

Then at 190 W (`bench/chat/ab.sh`, same text in every arm):

| | prompt 26K / 52K | programming | chat / code / edit |
|---|--:|--:|--:|
| production, 190 W | 1710 / 1674 | 236.2 | 167.6 / 219.7 / 298.6 |
| 225 W (the card's own limit) | 1767 / 1728 | 237.7 | 167.9 / 220.6 / 300.6 |
| clock level forced `high` | 1714 / 1675 | 237.0 | 167.5 / 219.7 / 298.6 |
| **`G9_MOE_DEV=1`** (kept) | **1721 / 1686** | - | 167.5 / 219.8 / 298.6 |
| rewritten router (`tried/04-faster-router.patch`, `G9_ROUTER_V2=1` / `2`) | - | 235.3 / 234.8 | 166.4 / 219.2 / 296.5 |

225 W gives prompts another 3 % and replies nothing: at 190 W decode no longer sits at the cap. Kept at 190 W. The
router rewrite (one wave a block, every load issued before the first sum) left the replies where they were: the
router is about 5 % of a cycle and most of its 15 us is one fixed pass over its 2.1 MB plus the hand-off.

The 16-column verify costs more than the longer lookup runs gain on one MI50 (edits -8 %, tool-call edits -9 %); the
fork measured its gain on two MI25s with the row split.

## Measured

One MI50 at 150 W, a Q4_K_M GGUF of Qwen4-35B-A3B (an uncensored fine-tune, same architecture and size), sampling
at temperature 1.0, top_p 0.95, top_k 20, one chat, 2026-12-16/17. `../bench/chat/bench.py`, same card and session for every row:

| tok/s | llama.cpp (gfx906 fork) | llama.cpp, new MTP head and `-bs` | **Ruby** |
|---|--:|--:|--:|
| chat | 62 | 68 | **93** (+50 %) |
| code | 77 | 83 | **117** (+52 %) |
| file edit | 93 | 99 | **169** (+82 %) |
| prompt of 5K tokens | 961 | 952 | **1200** (+25 %) |

Ruby with 8 chats on one card (`SLOTS=8`): 117 tok/s in total at 2, 156 at 4, 179 at 8. Slower per chat than
a card each, so with eight cards we run one chat per card.

`../bench/chat/answers.py` passes on Ruby: maths, Dutch, effort off, a tool call and its result, a streamed tool call,
an image, and a needle in a 59K-token prompt.

## Prompt reading and the model file (2026-12-17)

`../bench/chat/prefill.py` on one card: fresh prompts of several lengths, and a coding agent starting three new conversations
with the same 20K-token system prompt and tools. Each change on top of the row above it; base ran twice, 1-2 % apart.

| | 1.6K | 6.5K | 26K | 52K tokens | new agent chat, first token |
|---|--:|--:|--:|--:|--:|
| Ruby 2.1.2 with the head and table above | 1278 | 1218 | 1192 | 1176 | 17.0 s |
| + `G9_SYS_CHECKPOINT=1` | 1258 | 1218 | 1192 | 1176 | **0.4 s** (first one 17 s) |
| + `G9_PCHUNK=2048` | 1352 | 1304 | 1283 | 1257 | 0.4 s |
| + Q8-dense model file | **1464** | **1420** | **1390** | **1363** | 0.4 s |
| (`G9_PCHUNK=4096` instead) | 1363 | 1307 | 1293 | 1278 | 0.4 s |

**Q8-dense file** (`../model/hybrid.py`): our Q4_K_M file with its dense weights (attention, GDN out, shared expert;
220 tensors) copied raw from the Q8_0 file of the same repo; the experts are byte-identical. Ruby's prefill GEMMs
read Q8_0 directly and convert other types to int8 again for every chunk, and its decode matvecs are faster on
Q8_0 too. +0.6 GB VRAM, more precise dense weights. Replies with `../bench/chat/seeds.py`, same settings otherwise:

| tok/s | chat | Dutch | code | edit | thinking |
|---|--:|--:|--:|--:|--:|
| Q4_K_M file | 100.8 | 88.9 | 131.4 | 167.4 | 94.5 |
| **Q8-dense file** | **116.5** | **105.9** | **157.0** | **214.4** | **109.0** |

`../bench/chat/answers.py`: all pass on the Q8-dense file.

**UD-Q4_K_XL file** (`../model/udxl.sh`, served since 2026-12-17): Unsloth's UD-Q4_K_XL recipe, read from the tensor
types in their GGUF headers (gate/up experts Q4_K in layers 0-23 and Q5_K above, down experts Q5_K/Q6_K, dense
weights Q8_0, embeddings IQ4_NL), applied to the uncensored Q8_0 file with Unsloth's importance matrix, plus Ruby's
`Qwen4-35B-A3B-UD-Q4_K_XL.tune`. 35.6 GB. Same seeds, two rotated rounds each, identical results in both:

| tok/s | chat | Dutch | code | edit | thinking | prompt 1.6K | 6.5K | 26K |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Q8-dense file | 116.5 | 106.0 | 157.0 | 214.5 | 109.0 | 1483 | 1423 | 1392 |
| **UD-Q4_K_XL file** | **163.9** | **150.9** | **213.2** | **281.7** | **149.3** | **1623** | **1548** | **1478** |

Tried in the same session, not deployed: `G9_LOOKUP_RUN=0` (Ruby issue #24: same speed here), `G9_EDIT_CHECKPOINT=1`
(about 2 % slower replies).

## What we tried on top (bench/chat/seeds.py, fixed seeds: identical text in every arm)

| tok/s | chat | Dutch | code | edit | thinking |
|---|--:|--:|--:|--:|--:|
| Ruby 2.1.2 as released | 98.7 | 87.1 | 130.1 | 162.4 | 93.4 |
| + kernel table for our file (`G9_TUNE`) | 101.0 | 88.8 | 131.5 | 162.2 | 94.5 |
| + drafts from the sampler's draw, margin 1 | 90.3 | 79.5 | 124.2 | 171.5 | 85.7 |
| + drafts from the sampler's draw, Ruby's depth | 98.1 | 87.7 | 128.6 | 164.2 | 92.6 |
| `G9_MTP_GAP=2` / `6` | 98.9 / 100.2 | 84.2 / 90.2 | 130.8 / 128.4 | 169.3 / 169.3 | 91.7 / 94.3 |
| `G9_PLE_PF=0` | 98.1 | 88.0 | 128.8 | 164.2 | 92.7 |

Run-to-run noise is about 2-3 %, so only the drafting row with margin 1 is a real change, and it trades chat for
edits. Ruby as released is already at its best for one chat on our card.

- **Kernel table.** Ruby picks its tuned kernel choices by file name, and our file's name does not match
  Unsloth's. The image points `G9_TUNE` at the table for the same quant. Within noise, kept because it is
  what Ruby measured best.
- **Drafting with the sampler's draw** (patch 01, until 2.1.2-p1). At temperature 1 the
  reply is a random draw from the model's top tokens, and Ruby's MTP head drafts its top-1, so a draft only
  survives when the draw lands on it. Ruby's draw is a counter draw (seed and position), so the draft can make
  the very same draw on the head's distribution. Drafts are then kept more often (0.78 -> 0.93 a cycle on chat),
  and the text stays byte-identical, as the verify is unchanged. But each cycle costs more (19 -> 23 ms: a top-20
  on every draft, and the margin rule drafts deeper), which eats the gain, and with Ruby's own depth rule it is
  even. Dropped with 2.1.3 (it was off, `G9_DRAFT_SEED=0`); the patch is in this repo's history.

## Upstream's gates: `bench/chat/upstream-gate.sh`

A patch we send to upstream Ruby ([G0ldd1/ruby-gfx906](https://github.com/G0ldd1/ruby-gfx906)) has to pass the gates in
its CONTRIBUTING.md, run its own way. This script runs all of them for one Ruby build on one card, on upstream's model
(unsloth's Qwen4-35B-A3B UD-Q4_K_XL), and ends with a single summary block:

```bash
bench/chat/upstream-gate.sh RUBY_BIN LLAMA_BIN Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf wiki.test.raw REF_DIR CARD [OUT_DIR]
```

- `RUBY_BIN`: the build/bin of a Ruby tree built with upstream's `scripts/build.sh g9-kld g9-gen`.
- `LLAMA_BIN`: upstream llama.cpp built for ROCm and gfx906. Upstream measures against `15dd330`.
- The binaries run in Docker, in `IMG`, upstream's pinned ROCm 7.14 base by default.
- `CARD` is the ROCR index, and the script uses that card only. Runs on different cards can go at the same time.
- Set `SKIP="bench pp8192"` for a quality-only pass of about 10 minutes. The full run takes about 35 minutes.

What it checks:

| Gate | Upstream's rule | How it's run |
|---|---|---|
| KLD | decode-path KLD against llama.cpp on the same GGUF; for Qwen4 relative to llama.cpp's own noise | `g9-kld --chunks 64` one token at a time, then with `--prefill`, against llama.cpp's one-token reference |
| Token identity | `g9-gen --check-n`: 0 columns differ | `--check-n --mtp 1` on a short prompt and on tests/longprompt.txt (about 5.5K tokens) |
| MTP is lossless | greedy text identical with and without MTP | md5 of 128 greedy tokens at `--mtp 0`, `1` and `2` |
| Cold prompt | a fresh process with a prompt over one prefill chunk (1024 tokens) gives the same text at `--mtp 1` and `--mtp 0` | tests/longprompt.txt, one process for each depth |
| Speed | idle GPU, rest before each run, same-day llama.cpp on the same file and cap; decode, pp512, pp8192 | upstream's `models/qwen4-35b-a3b/bench.sh` (COOL=40), plus pp8192 for both. Every run prints the power cap and junction |

**Qwen4's KLD gate is relative.** llama.cpp with its default batch already differs from its own one-token reference by
more than the fixed 0.01 limit upstream uses for other models. So a build passes when its mean KLD is at most
llama.cpp's mean KLD + 2 standard errors, and its same-top rate is within 1.5 points of llama.cpp's. g9-kld also prints
a `GATE PASS/FAIL` line; it uses the old fixed limit, so ignore it for Qwen4.

**The reference is made once.** On the first run with an empty `REF_DIR`, the script runs llama.cpp's
`llama-perplexity -c 512 --chunks 64 -b 512 -ub 1 --kl-divergence-base`, which is upstream's `models/kld.sh` line with 64
chunks. That takes about 12 minutes and writes an 8 GB `.kldbase`. A default-batch run against it follows (about 1
minute) and stores the noise floor in `REF_DIR/noise.txt`. Every later run compares with the same two files, so keep
them. Delete them when the model file or the text changes.

**The text is wikitext-2, not upstream's.** Upstream's Qwen4 numbers use a text it calls "longtext", which is not
published. We use the wikitext-2-raw test file
([zip](https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip), the one llama.cpp's
`scripts/get-wikitext-2.sh` fetches). The KLD on it is higher than upstream's 0.0176, so don't compare absolute
numbers. The relative gate holds on either text. A PR should say which text it used. On one MI50 at 190 W, upstream
main f1cfe90 against llama.cpp 15dd330:

| 64 × 512 tokens of wiki.test.raw | Mean KLD | Same top |
|---|--:|--:|
| llama.cpp, default batch (the noise floor) | 0.024323 ± 0.000569 | 93.658 % |
| Ruby decode | 0.024118 ± 0.000565 | 94.032 % |
| Ruby prefill | 0.024783 ± 0.000582 | 93.578 % |

**`g9-gen --pp 8192` needs `--ctx`.** On Qwen models, upstream's g9-gen keeps its default 4096 context for `--pp N` and
stops with `qwen4: context full` past that. The Glimmer path raises the context by itself. The script passes
`--ctx 9216`; pass it too when you run pp8192 by hand. For the same reason the long-prompt checks pass `--ctx 8192`.

## Use

From the repository's top folder:

```bash
ruby/build.sh dev                                          # mi50/ruby:dev (first build ~12 minutes)
bench/chat/ab.sh --card 7 "prod=-" "x=mi50/ruby:dev G9_X=1"      # A/B against what gpu-7 serves
docker run -d --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -e ROCR_VISIBLE_DEVICES=0 -v /srv/models/qwen4-35b-a3b:/models:ro -p 8080:8080 \
  -e MODEL=Qwen4-35B-A3B-UD-Q4_K_XL.gguf -e CTX=131072 -e G9_SYS_CHECKPOINT=1 -e G9_PCHUNK=2048 \
  -e G9_CHAT_RESUME_MB=8192 -e G9_MTP_JOINT=0 -e G9_MOE_DEV=1 -e ARGS="--mtp-file /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf" \
  mi50/ruby:2.1.3-p3                                       # serve one card
```

A new patch goes in `patches/` (a `git diff` against the Ruby release), built under a new tag.
