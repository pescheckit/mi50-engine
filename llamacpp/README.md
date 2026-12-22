# llama.cpp

llama.cpp for gfx906, with the improvements that apply to it. On one MI50 at 190 W it is 2.3-2.9x slower than
[../ruby](../ruby) at replies, 2.4x at programming and 1.6-1.7x at prompts ([../RESULTS.md](../RESULTS.md)).

The fork is [sixvolts/llamacpp-gfx906-furnace](https://github.com/sixvolts/llamacpp-gfx906-furnace): stock
llama.cpp aborts on gfx906 under ROCm 7. `Dockerfile` builds it (`--build-arg REF=<commit>`, about 15 minutes).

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
