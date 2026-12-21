# ComfyUI on the MI50

Image generation on the same cards as the chat engines. AMD's PyTorch releases dropped gfx906. This image builds on
our vLLM image ([../vllm/](../vllm/)), whose [ttdxq](https://github.com/ttdxq/gfx906-vllm) wheels bring PyTorch 2.15
for gfx906 **with triton 3.9** on ROCm 10.1 libraries, and adds, all pinned:

- ComfyUI v0.49.0;
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), for GGUF model files;
- [ComfyUI-GPU-Tuning](https://github.com/LaoBro/ComfyUI-GPU-Tuning) (MIT), measured runtime patches for gfx906:
  its own HIP attention, fp16 GEMM and int8 kernels (compiled here for this image's HIP), int8 linears through
  triton, fp16 guards and a faster VAE. Its author measured Qwen-Image 2.1 int8 at 1024x1024 on an MI50 at
  19.73 -> 3.55 s a step with the node on. The node was measured on PyTorch 2.15 + triton 3.9, which is why this
  image uses ttdxq's stack: mixa3607's gfx906 PyTorch has no triton, and without it the int8 path fails on this card
  (`torch._int_mm` throws on gfx906). That smaller build stays as [Dockerfile.mixa](Dockerfile.mixa).
- [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) (GPL-3.0, archived upstream on 2026-09-30, pinned
  at its last commit): each loader picks its card, so with two cards visible the text encoder sits on one and the
  image or video model on the other, and nothing swaps through system memory.

CI (`.github/workflows/build.yml`, job `comfyui`) builds the image on every change and every Monday, and starts
ComfyUI once on the CPU (`--quick-test-for-ci`), checking that the GPU-Tuning node loads and its kernels exist.

## Run

```bash
docker build -t mi50/comfyui comfyui/          # or pull ghcr.io/pescheckit/mi50-comfyui
docker run -d --device /dev/kfd --device /dev/dri --group-add video --group-add render --stop-timeout 30 \
  -e ROCR_VISIBLE_DEVICES=6,7 -v $PWD/comfy-data:/data -v $PWD/models:/comfyui/models -p 8188:8188 mi50/comfyui
```

`/data` holds input, output, user settings and the kernel and tuning caches; models go in `/comfyui/models`. The node's settings
are two nodes in a workflow (GPU Tuning Model Settings, GPU Tuning CLIP Settings) and `COMFY_GPU_TUNE_*` variables
([its CONFIG.md](https://github.com/LaoBro/ComfyUI-GPU-Tuning/blob/master/docs/CONFIG.md)); `COMFY_GPU_TUNE=off` turns
it off for an A/B. A TunableOp session: `-e PYTORCH_TUNABLEOP_TUNING=1` once at the real image sizes, then stop the
container cleanly (it saves to `/data/cache/tunableop.csv`).

## Defaults, and why

ComfyUI's defaults are the slowest paths on gfx906: it sees no bf16, so it computes Qwen-Image in **fp32**, and it
picks **sub_quad** attention, because PyTorch attention is only turned on for newer AMD chips (ComfyUI v0.49.0,
`comfy/model_management.py`, `comfy/supported_models.py`). The image starts with:

| Argument / setting | Why | Effect (theirs or estimated) |
|---|---|---|
| `--use-split-cross-attention` | split attention instead of sub_quad | 121 -> 41 ms an attention call at the Qwen-Image shape on an MI50 ([LaoBro](https://github.com/LaoBro/ComfyUI-GPU-Tuning/blob/main/docs/GFX906_EXPERIMENTS.md)); same image |
| no `--fp16-unet`, `COMFY_GPU_TUNE_DIT_FP16=all` | GPU-Tuning's fp16 forward for every DiT | with `--fp16-unet` ComfyUI keeps fp16 weights but still computes in fp32 (manual cast), and the node's fp16 forward only takes bf16 weights; its author measured ~2x a step from it. Overflowing steps rerun in fp32. Not yet measured here |
| triton, MIOpen and TunableOp caches under `/data/cache` | kernels compiled once, not per container | first image only |
| `STOPSIGNAL SIGINT` | TunableOp saves its results only on a clean exit | keeps a tuning session |

First run on an MI50 (2026-12-21, still with `--fp16-unet`): Qwen-Image 2.1 int8 at 1024x1024, 25 steps, 2.99 s a step,
142 s in all with the first load. Still to measure: without `--fp16-unet`, step-distilled models (Viggle turbo, 6 steps),
EasyCache, the text encoder on the second card. TunableOp does nothing for the node's int8 and attention paths, which
never reach rocBLAS.

## Which model

Qwen-Image **2.1** is a 7B model (Qwen3-VL 8B text encoder), 14 GB in bf16, so it fits one card without GGUF; the
20B one is Qwen-Image v1. Qwen-Image 2.1 **Turbo** (8 steps, CFG 1) at 1024x1024, then upscale, is the starting
workflow: estimated 45-60 s an image before the tuning node, ~30 s with it. Avoid fp8, mxfp8 and nvfp4 files: gfx906
has no hardware for them. ComfyUI-GGUF issue #487 reports Qwen-Image 2.1 GGUF failing on newer ComfyUI.

## What to expect

The MI50 has no matrix cores: about 26 TFLOPS fp16 on paper, and image models are bound by compute, unlike
chat decoding, which is bound by memory. First check on an MI50 (190 W, while the chat engine held the card's memory): PyTorch 2.14.1+gfx906 sees the card;
a cold 4096x4096 fp16 matmul loop gave 4.1 TFLOPS, including first-call setup (others report 16-17 TFLOPS warm).
Image timings go here once a workflow has run on a card.
