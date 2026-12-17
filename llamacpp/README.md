# llama.cpp

llama.cpp for gfx906, with the improvements that apply to it. On one MI50 it is 1.7-2.2x slower than
[../ruby](../ruby) at replies and 1.4x at prompts ([../RESULTS.md](../RESULTS.md)).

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

Not measured on llama.cpp yet, from the Ruby work:

- **Q8-dense model file** (`../model/`): loads, as it is a normal GGUF. Its gain on Ruby comes from Ruby's
  int8 path, so it can be neutral or slower here.
- **Bigger prompt batches** (`-b 2048 -ub 2048`): the llama.cpp version of Ruby's `G9_PCHUNK`. Upstream llama.cpp
  issue #31599 reports MoE prompt reading on MI50 back at about 1500 T/s with `-ub 2048` after a fix (PR #32344),
  against our 961.

## Run line

```
llama-server --model Qwen4-35B-A3B-Q4_K_M-Q8dense.gguf --model-draft mtp-...gguf --mmproj mmproj-...gguf \
  --n-gpu-layers 99 --flash-attn on --ctx-size 131072 --parallel 1 --jinja \
  --override-tensor per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 2 \
  --threads 3 --cache-ram 12288 --host 0.0.0.0 --port 8080
```

`../bench/compare.sh llamacpp` runs it with all of the above and measures it.
