# vLLM

[ttdxq/gfx906-vllm](https://github.com/ttdxq/gfx906-vllm) keeps vLLM running on gfx906 with prebuilt wheels and
runs Qwen4 GGUF on one MI50. Here it replies a little faster than llama.cpp, reads short prompts slower, and is
2.2-2.8x slower than Ruby at replies and 1.7-1.9x at prompts ([../RESULTS.md](../RESULTS.md)); its strength is many
chats per card.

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
