# vLLM

[ttdxq/gfx906-vllm](https://github.com/ttdxq/gfx906-vllm) keeps vLLM running on gfx906 with prebuilt wheels and
runs Qwen4 GGUF on one MI50. Here it replies at llama.cpp's speed and reads prompts at about half of Ruby's
([../RESULTS.md](../RESULTS.md)); its strength is many chats per card.

`Dockerfile` builds `mi50/vllm:ttdxq-1211`: Ubuntu 26.04 (the wheels need glibc 2.43), ROCm 10.1 with
gfx906 kernels copied from mixa3607/rocm-gfx906, and the wheels from ttdxq's releases in a `wheels/` folder of the
build context. It runs our model once started with `--no-enable-extensible-kv-cache` (without it, startup hangs in a
virtual-memory check the MI50 does not support). Measured against Ruby and llama.cpp in [../RESULTS.md](../RESULTS.md):
chat 67, code 88, edit 101 T/s, prompts 630-760 T/s, ready after 534 s on the first start and 237 s
with the kernels cached. Tool calls need `--enable-auto-tool-choice --tool-call-parser qwen3_coder`.

## Our improvements for vLLM

All on in the measured run (`../bench/compare.sh`). What carries over from the Ruby work, as vLLM settings:

| Improvement | vLLM setting | Note |
|---|---|---|
| System-prompt checkpoint | `--enable-prefix-caching` | vLLM's own, on by default in V1 |
| Prompt chunk 2048 | `--max-num-batched-tokens 2048` | chunked prefill |
| Qwen's MTP head of 2026-12-07 | `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` | needs the head in vLLM's format, not Ruby's head-only GGUF |
| Q8-dense model file | `../model/` | GGUF with mixed types; whether vLLM's GGUF loader is faster on it is unknown |
| One chat per card | one server per card, as now | vLLM's strength is many chats per card; measure both |

Start it with `--ulimit memlock=-1`, a cache volume on `/cache` (Triton kernels), and a start timeout of 30 minutes
or more for the first run.
