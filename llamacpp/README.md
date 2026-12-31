# llama.cpp on the MI50

llama.cpp for gfx906, from the fork [sixvolts/llamacpp-gfx906-furnace](https://github.com/sixvolts/llamacpp-gfx906-furnace):
stock llama.cpp aborts on this card under ROCm 7. `Dockerfile` builds it (`--build-arg REF=<commit>`, about 15 minutes).

## Speed on one card

One chat on one MI50, Qwen4-35B-A3B:

| | First run (16 Dec) | Now (18 Dec) | Improvement |
|---|--:|--:|--:|
| Chat | 62 tok/s | **73 tok/s** | **1.18x as fast** |
| Code | 77 tok/s | **94 tok/s** | **1.22x as fast** |
| File edit | 93 tok/s | **104 tok/s** | **1.11x as fast** |
| Reading a prompt (5K, now 6.5K tokens) | 961 tok/s | **1108 tok/s** | **1.15x as fast** |
| Programming tasks | not measured | **96 tok/s** | |

"First run" is the fork with a Q4_K_M model file, without our settings, at 150 W and with a slightly different test
(`bench.py`). "Now" has every setting below and the UD-Q4_K_XL file, at 190 W. [Ruby](../ruby/) is 2.3-2.9x as fast at
replies in the same test ([RESULTS.md](../RESULTS.md)), and has become faster since.

## The whole history

From the first run until now, one chat on one card, tok/s:

| Date (2026) | What we did | Power | Chat | Code | File edit | Prompt, 6.5K tokens |
|---|---|--:|--:|--:|--:|--:|
| 16 Dec | **First run**: the fork with a Q4_K_M file | 150 W | 62 | 77 | 93 | 961 (5K) |
| 16 Dec | Qwen's newer draft model, sampling on the card | 150 W | 68 | 83 | 99 | 952 (5K) |
| 17 Dec | Q8-dense file, prompt batches of 2048 | 150 W | 68.2 | 86.8 | 97.4 | 1010 |
| 18 Dec | UD-Q4_K_XL file, newer build of the fork | 150 W | 72.3 | 92.7 | 102.4 | 1050 |
| 18 Dec | 190 W instead of 150 W | 190 W | 72.5 | 93.6 | 101.8 | |
| 18 Dec | More matrix work per launch, **now** | 190 W | **73.0** | **93.9** | **103.5** | **1108** |

The first two rows are from another test (`bench.py`) than the rest. There are no newer measurements.

## Our improvements for llama.cpp

| Improvement | Flag | Measured on one card |
|---|---|---|
| CPU threads per card 3, not all 24 | `--threads 3` | 8 chats at once: 33 -> 66 T/s each, 238 -> 475 together |
| n-gram table in RAM, once for all cards | `--override-tensor per_layer_token_embd=CPU` | fits 128k context with the image encoder |
| Qwen's MTP head of 2026-12-07 | `--model-draft mtp-...-1207...` | chat 64 -> 68 T/s, acceptance 49 -> 54 % |
| Sampling on the GPU | `-bs` | about +5 % (68 -> 71 T/s) |
| Two draft tokens | `--spec-draft-n-max 2` | 1 and 3 were not faster |
| Prompt cache in RAM | `--cache-ram 12288` | a chat that comes back is not read again |
| More matvecs a launch (2026-12-18) | `-e GGML_CUDA_MMVQ_MULTI_DEPS=1` | +0.5-1.7 %, same text |

Measured since, from the Ruby work ([../RESULTS.md](../RESULTS.md)):

- **Bigger prompt batches** (`-b 2048 -ub 2048`, the llama.cpp version of Ruby's `G9_PCHUNK`) **and the Q8-dense
  file**, together on 2026-12-17: 6.5K prompt 961 -> 1010 T/s. Upstream llama.cpp issue #31599 reports about
  1500 T/s on MI50 with `-ub 2048` after a fix (PR #32344); not reached here.
- **UD-Q4_K_XL file** (`../model/udxl.sh`): loads, as it is a normal GGUF; used in the 2026-12-18 run, with
  `-b 2048 -ub 2048`.

Tried at 190 W on 2026-12-18, not kept (against the run line below, [../RESULTS.md](../RESULTS.md)):

- `GGML_CUDA_GRAPH_OPT=1`: no change.
- `-b 4096 -ub 4096`: prompts -1 %.
- `--spec-type draft-mtp,ngram-mod`: tool-call edits 104.8 -> 163.2 tok/s, but file edits -22 % and different text.

## Run line

```
GGML_CUDA_MMVQ_MULTI_DEPS=1 llama-server --model Qwen4-35B-A3B-UD-Q4_K_XL.gguf --model-draft mtp-...gguf --mmproj mmproj-...gguf \
  --n-gpu-layers 99 --flash-attn on --ctx-size 131072 --parallel 1 --jinja \
  --override-tensor per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 2 -bs \
  --threads 3 --cache-ram 12288 -b 2048 -ub 2048 --host 0.0.0.0 --port 8080
```

`../bench/chat/compare.sh llamacpp` runs it with all of the above and measures it.
