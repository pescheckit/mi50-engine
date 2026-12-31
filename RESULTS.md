# Results: Ruby, llama.cpp and vLLM with all improvements

## 2026-12-18, evening: the three at 190 W with their best settings

Each engine on its own card at 190 W, UD-Q4_K_XL file, same tests as below (`prefill.py`, `seeds.py`, `code.py`), with
the best of the settings tried for llama.cpp and vLLM (cards 6 and 5; Ruby on card 7), now in `bench/chat/compare.sh`.

| tok/s, one chat on one card | **Ruby** 2.1.3-p3 | llama.cpp `6546e4a` | vLLM ttdxq |
|---|--:|--:|--:|
| Programming, all six tasks | **236** | 96.4 | 99.9 |
| Prompt 1.6K / 6.5K / 26K / 52K | **1817 / 1758 / 1721 / 1686** | 1148 / 1108 / 1027 / 989 | 968 / 963 / 975 / 971 |
| New agent session, first token | **12.0 s**, then 0.3 s | 20.0 s, then 0.5 s | 21.0 s, then 11.1 s |
| Reply: chat / Dutch | **168 / 155** | 73.0 / 64.4 | 75.5 / 69.1 |
| Reply: code / edit / thinking | **220 / 299 / 152** | 93.9 / 103.5 / 65.5 | 97.4 / 107.8 / 68.7 |

Ruby against llama.cpp: replies 2.3-2.9x, programming 2.4x, prompts 1.6-1.7x. Against vLLM: replies 2.2-2.8x,
programming 2.4x, prompts 1.7-1.9x. vLLM now replies a little faster than llama.cpp but reads short prompts slower;
its prefix cache often misses the second agent session. 190 W barely moves llama.cpp and vLLM (they draw 137-144 W,
below the cap); their gains are the settings.

### Settings tried

Each against that engine's run line at 190 W, same text unless noted:

| llama.cpp | chat | code | edit | programming | prompt 26K |
|---|--:|--:|--:|--:|--:|
| run line | 72.5 | 93.6 | 101.8 | 95.9 | 1027 |
| **+ `GGML_CUDA_MMVQ_MULTI_DEPS=1`** (kept, +0.5-1.7 %) | **73.0** | **93.9** | **103.5** | **96.4** | **1027** |
| + `GGML_CUDA_GRAPH_OPT=1` (no change) | 72.5 | 93.2 | 102.9 | 95.8 | 1026 |
| `-b 4096 -ub 4096` (prompts -1 %) | 73.0 | 93.9 | 103.6 | 96.3 | 1013 |
| `--spec-type draft-mtp,ngram-mod` (other text) | 72.5 | 91.4 | 79.2 | 98.2 | 1027 |

The n-gram drafts lifted the tool-call edit from 104.8 to 163.2 tok/s, but file edits fell 22 % and the text
changed, so they are not kept.

| vLLM | chat | code | edit | programming | prompt 26K |
|---|--:|--:|--:|--:|--:|
| run line | 68.5 | 90.5 | 102.6 | 94.7 | 753 |
| **+ `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'`** (kept) | **75.5** | **97.4** | **107.8** | **99.9** | **975** |
| + `VLLM_GGUF_MMQ_GRIDSWAP=1 VLLM_GGUF_Q8_0_M1_SPECIALIZE=1 VLLM_GGUF_SHARED_ACTIVATION=1` on top (no gain) | 74.8 | 96.6 | 106.7 | 99.2 | 947 |

Full decode graphs: replies +5-10 %, prompts +29 % at 26K and +63 % at 1.6K, same text, ready after 202 s.

## 2026-12-18: the three again, UD-Q4_K_XL file, with programming

`bench/chat/compare.sh` with every engine on the UD-Q4_K_XL file, at the same time on cards 5, 6 and 7 (150 W), now also
`bench/chat/code.py`: six programming tasks as a coding agent sends them (a new module, a bug fix, JS to TypeScript, pytest
tests, an edit through a tool call, SQL), production sampling, seeds 1-2.

| tok/s, one chat on one card | **Ruby** 2.1.3-p3 | llama.cpp `6546e4a` | vLLM ttdxq |
|---|--:|--:|--:|
| Programming, all six tasks | **230.3** | 95.0 | 91.2 |
| Prompt 6.5K / 26K / 52K | **1665 / 1607 / 1571** | 1050 / 969 / 931 | 676 / 716 / 723 |
| New agent session, first token | **12.8 s**, then 0.3 s | 21.2 s, then 0.5 s | 29.6 s, then 30.5 s and 2.0 s |
| Reply: chat / Dutch | **148.3 / 151.3** | 72.3 / 63.8 | 65.9 / 63.4 |
| Reply: code / edit / thinking | **213.3 / 287.3 / 149.7** | 92.7 / 102.4 / 64.9 | 87.3 / 98.8 / 62.4 |

Against 2026-12-17 Ruby gained 31-43 % on replies and 15 % on prompts (the model file, then 2.1.3 and patch 03),
llama.cpp 3-6 % (newer furnace build and the UD-Q4_K_XL file together; 12-17 ran Q8-dense), vLLM nothing (no new
commits). Ruby's chat here is below its 163-164 on card 7 alone in four runs that day; its other rows match those
runs. Since then the cards run at 190 W: another +2-5 % on replies and +7 % on prompts for Ruby ([ruby/README.md](ruby/README.md)).

## 2026-12-17

Run with `bench/chat/compare.sh` on 2026-12-17: the three engines at the same time, each on its own MI50 (cards 5, 6
and 7, 150 W each), each with every improvement that applies to it (the README in each engine's folder). Same
model for all: the Q8-dense file from `model/`, built from an uncensored fine-tune of Qwen4-35B-A3B (same architecture
and size as the original). Same tests for all: `bench/chat/prefill.py`
(prompt reading, timed by the server; a coding agent starting three conversations with the same 20K-token system
prompt and tools) and `bench/chat/seeds.py` (replies of up to 500 tokens, Qwen's recommended sampling: temperature 1.0,
top_p 0.95, top_k 20, seeds 1-3, timed by the client).

### One chat on one card

| | **Ruby** | llama.cpp | vLLM |
|---|--:|--:|--:|
| Ready after start | **10 s** | 25 s | 237 s (534 s the first time, compiling kernels) |
| Prompt, 1.6K tokens | **1499 T/s** | 1041 T/s | 632 T/s |
| Prompt, 6.5K tokens | **1439 T/s** | 1010 T/s | 722 T/s |
| Prompt, 26K tokens | **1400 T/s** | 937 T/s | 755 T/s |
| Prompt, 52K tokens | **1368 T/s** | 902 T/s | 762 T/s |
| New agent session, first token | 14.6 s, then **0.4 s** | 22.0 s, then 0.6 s | 28.0 s, then 28.4 s and 1.9 s |
| Reply: chat | **115.7 T/s** | 68.2 T/s | 66.9 T/s |
| Reply: Dutch | **105.5 T/s** | 62.4 T/s | 62.5 T/s |
| Reply: code | **156.8 T/s** | 86.8 T/s | 87.7 T/s |
| Reply: file edit | **214.5 T/s** | 97.4 T/s | 101.3 T/s |
| Reply: with thinking | **108.4 T/s** | 61.8 T/s | 64.6 T/s |

Ruby against llama.cpp: prompts 1.4-1.5x, replies 1.7-2.2x. vLLM replies at llama.cpp's speed and reads prompts
at about half of Ruby's, so it is the slowest here for one chat; its strength, many chats per card, is not what we
use. Its prefix cache missed the second agent session (it read all 20K tokens again) and hit the third. Ruby and
llama.cpp remember a system prompt they have seen (Ruby's
checkpoint, llama.cpp's RAM prompt cache), so only the first session on a card reads it in full.

### Later the same day: Ruby with the UD-Q4_K_XL file

The table above used the Q8-dense file in all three engines. Ruby then moved to Unsloth's UD-Q4_K_XL mix of the same
model (`model/udxl.sh`) with `G9_TUNE=/usr/local/tune/Qwen4-35B-A3B-UD-Q4_K_XL.tune`, measured on one card with
`seeds.py` and `prefill.py` (two rotated rounds, identical):

| | Q8-dense | **UD-Q4_K_XL** | |
|---|--:|--:|--:|
| Prompt, 1.6K / 6.5K / 26K tokens | 1483 / 1423 / 1392 | **1623 / 1548 / 1478** | +6-9 % |
| Reply: chat / Dutch | 116.5 / 106.0 | **163.9 / 150.9** | +41-42 % |
| Reply: code / edit / thinking | 157.0 / 214.5 / 109.0 | **213.2 / 281.7 / 149.3** | +31-37 % |

Not better here: `G9_LOOKUP_RUN=0` (same speed), `G9_EDIT_CHECKPOINT=1` (about 2 % slower replies). llama.cpp and
vLLM were not run again with this file.

## What each engine ran with

On 2026-12-17:

- **Ruby** (`ruby/`): `mi50/ruby:2.1.2-p1`, MTP head 2026-12-07, `G9_SYS_CHECKPOINT=1`,
  `G9_PCHUNK=2048`, `G9_CHAT_RESUME_MB=8192`, kernel table for Q4_K_M.
- **llama.cpp** (`llamacpp/`): `mi50/llamacpp:59faad1` (sixvolts furnace fork), MTP head 2026-12-07 (ggml-org
  file), 2 draft tokens, GPU sampling (`-bs`), `-b 2048 -ub 2048`, `--threads 3`, `--cache-ram 12288`, n-gram
  table in RAM. llama.cpp gains a little from the Q8-dense file and the bigger batches: 6.5K prompt 961 -> 1010 T/s
  against the plain Q4_K_M file.
- **vLLM** (`vllm/`): `mi50/vllm:ttdxq-1211` (vLLM 0.26.1rc1 for gfx906), prefix caching,
  `--max-num-batched-tokens 2048`, MTP drafting with 2 tokens, tool calls (`qwen3_coder`), one chat.

On 2026-12-18 (first section), all on the UD-Q4_K_XL file: Ruby `mi50/ruby:2.1.3-p3` (patch 02 off, patch 03 on,
`Qwen4-35B-A3B-UD-Q4_K_XL.tune`), llama.cpp `mi50/llamacpp:6546e4a`, vLLM `mi50/vllm:ttdxq-1211`; otherwise as above.

## vLLM: getting it to start

Both earlier attempts "took forever" to start. They were not compiling or loading: `py-spy` showed vLLM hanging
in its check for the extensible KV cache (`HipVmmDriver.set_access`, a virtual-memory call the MI50 does not
support, which hangs instead of failing). `--no-enable-extensible-kv-cache` skips it; `compare.sh` passes it.
With it, the first start took 534 s, most of it compiling Triton kernels into `VLLM_CACHE` (146 MB),
which later starts reuse. Its MTP drafts averaged 1.9-2.1 tokens a step.

The vLLM column is its second run (12:00), with `--enable-auto-tool-choice --tool-call-parser qwen3_coder`: the
first run left those out, so vLLM rejected the agent test's `tools` (HTTP 400). The first run's prompt figures
(472-753 T/s, its short prompts varying 323-626) were lower; its reply figures were the same within 1 %. With the
kernels cached the second start took 237 s.

## Before all of this

The llama.cpp fork with the plain Q4_K_M file and none of these improvements, same card: chat 62, code 77, edit 93 T/s, 5K prompt 961 T/s (`bench/chat/bench.py`). The step-by-step Ruby measurements are in
[ruby/docs/measured.md](ruby/docs/measured.md).
