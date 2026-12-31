# vLLM on the MI50

[ttdxq/gfx906-vllm](https://github.com/ttdxq/gfx906-vllm) keeps vLLM running on gfx906 with prebuilt wheels, and runs
Qwen4 GGUF files. Its strength is many chats per card; the numbers here are for one chat.

## Speed on one card

One chat on one MI50, Qwen4-35B-A3B:

| | First run (17 Dec) | Now (18 Dec) | Improvement |
|---|--:|--:|--:|
| Chat | 66.9 tok/s | **75.5 tok/s** | **1.13x as fast** |
| Code | 87.7 tok/s | **97.4 tok/s** | **1.11x as fast** |
| File edit | 101.3 tok/s | **107.8 tok/s** | **1.06x as fast** |
| Reading a prompt, 1.6K tokens | 632 tok/s | **968 tok/s** | **1.53x as fast** |
| Reading a prompt, 26K tokens | 755 tok/s | **975 tok/s** | **1.29x as fast** |
| Programming tasks | 91.2 tok/s | **99.9 tok/s** | **1.10x as fast** |

"First run" is at 150 W with the Q8-dense model file (programming: 18 December, UD-Q4_K_XL file). "Now" is at 190 W with
the UD-Q4_K_XL file. Almost all of the gain is one setting: running each step as one prepared graph (`FULL_DECODE_ONLY`).
[Ruby](../ruby/) is 2.2-2.8x as fast at replies in the same test ([RESULTS.md](../RESULTS.md)), and has become faster since.

## The whole history

From the first run until now, one chat on one card, tok/s:

| Date (2026) | What we did | Power | Chat | Code | File edit | Prompt, 26K tokens |
|---|---|--:|--:|--:|--:|--:|
| 17 Dec | Start hung; fixed with `--no-enable-extensible-kv-cache` | 150 W | | | | |
| 17 Dec | **First full run**, Q8-dense file, draft model, prefix cache | 150 W | 66.9 | 87.7 | 101.3 | 755 |
| 18 Dec | UD-Q4_K_XL file | 150 W | 65.9 | 87.3 | 98.8 | 716 |
| 18 Dec | 190 W instead of 150 W | 190 W | 68.5 | 90.5 | 102.6 | 753 |
| 18 Dec | Each step as one prepared graph, **now** | 190 W | **75.5** | **97.4** | **107.8** | **975** |

Starting went from 534 s the first time to 202 s with the kernels cached. There are no newer measurements.

## Build and start

`Dockerfile` builds `mi50/vllm:ttdxq-1211`: Ubuntu 26.04 (the wheels need glibc 2.43), ROCm 10.1 with
gfx906 kernels copied from mixa3607/rocm-gfx906, and the wheels from ttdxq's releases in a `wheels/` folder of the
build context. It runs our model once started with `--no-enable-extensible-kv-cache` (without it, startup hangs in a
virtual-memory check the MI50 does not support). Measured against Ruby and llama.cpp in [../RESULTS.md](../RESULTS.md),
at 190 W with the settings below: chat 76, code 97, edit 108 tok/s, prompts 960-980 tok/s; ready after 534 s on the
first start and 202 s with the kernels cached. Tool calls need `--enable-auto-tool-choice --tool-call-parser qwen3_coder`.

## Our improvements for vLLM

All on in the measured run (`../bench/chat/compare.sh`). What carries over from the Ruby work, as vLLM settings:

| Improvement | vLLM setting | Note |
|---|---|---|
| System-prompt checkpoint | `--enable-prefix-caching` | vLLM's own, on by default in V1 |
| Prompt chunk 2048 | `--max-num-batched-tokens 2048` | chunked prefill |
| Qwen's MTP head of 2026-12-07 | `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` | needs the head in vLLM's format, not Ruby's head-only GGUF |
| UD-Q4_K_XL model file | `../model/udxl.sh` | GGUF with mixed types; loads, and was used in the 2026-12-18 run |
| Decode as full HIP graphs (2026-12-18) | `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'` | replies +5-10 %, prompts +29-63 %, same text |
| One chat per card | one server per card, as now | vLLM's strength is many chats per card; measure both |

Start it with `--ulimit memlock=-1`, a cache volume on `/cache` (Triton kernels), and a start timeout of 30 minutes
or more for the first run.

Tried at 190 W on 2026-12-18, not kept: `VLLM_GGUF_MMQ_GRIDSWAP=1 VLLM_GGUF_Q8_0_M1_SPECIALIZE=1
VLLM_GGUF_SHARED_ACTIVATION=1` on top of the graphs (no gain). Skipped, per the fork's own notes:
`--async-scheduling`, fp8 KV cache, 3 draft tokens.
