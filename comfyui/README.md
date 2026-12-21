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
142 s in all with the first load. TunableOp does nothing for the node's int8 and attention paths, which never reach
rocBLAS. Everything tried since is in the log below.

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

## What we tried, and what happened

A log, newest last, so nobody has to find these out again. All on MI50s at a 190 W cap (~1.33 GHz), ComfyUI v0.49.0,
GPU-Tuning dc5dc24, 1024x1024, warm (model already loaded) unless noted. "Output" means the image, judged by eye and
by pixels.

| Tried | What happened | Verdict |
|---|---|---|
| Z-Image Turbo with GPU-Tuning's attention (before our patch) | every run failed: `gfx906_attention_containers() takes 4 positional arguments but 5 were given`, because Lumina-style models pass the mask positionally | fixed by the patch in the Dockerfile (mask and extra arguments passed through) |
| `GpuTuningModelSettings` with only `model` connected | HTTP 400 on every job | the node needs all of its inputs in an API workflow |
| EasyCache on Qwen-Image 2.1 | "skipped 9/25 steps, 1.56x", and the image was pure noise | off; it is step skipping anyway |
| GPU-Tuning int8 attention | fine on Z-Image, horizontal stripes on Ming-Image 0.2 | off: it changes the output |
| GPU-Tuning QKV fusion | did not engage ("qkv fusion off, not a QuantizedTensor"), 2.34 s a step either way | off |
| `HIP_FORCE_DEV_KERNARG=1` | Z-Image int8 2.32 -> 2.37 s a step, i.e. no gain for images; reported -17.5% a step for LTX video on another ROCm card ([TheRock #2845](https://github.com/ROCm/TheRock/issues/2845)) | on; meant for video |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | **hangs** the first model load: the log stops at `Requested to load ...`, 0% CPU and 0% GPU, for minutes | never on gfx906 |
| `--fp16-unet` with a **bf16** Z-Image file | no effect: without the flag ComfyUI already loads it as fp16 (`model weight dtype torch.float16, manual cast: None`), 3.69 vs 3.70 s a step | not needed for Z-Image; check that log line per model, since Qwen-Image falls back to fp32 |
| Z-Image Turbo int8 vs bf16 (8 steps) | int8 2.32 s a step, 23 s an image; bf16 (computed in fp16) 3.69 s a step, 32.5 s an image | 16-bit costs ~40% here: fp16 is about half the int8 rate on this chip |
| One ComfyUI per card, one model each, three images at once | Z-Image 23 s, Ming 31 s, Qwen-Image 72 s, all started in the same second: no slowdown from running side by side | run A/B tests in parallel, one variant per card |
| The same prompt twice | the second run "took 1 s": ComfyUI returned its cached result | change the seed between runs |

Measured per image (int8 files, same hard prompt with hands, lettering and counted objects): Z-Image Turbo 8 steps 23 s,
Ming-Image 0.2 12 steps 31 s, Qwen-Image 2.1 25 steps 72 s. Z-Image got the lettering right most often in our
comparison; Ming drew four apples where the prompt asked for three.

Still open: a faster fp16 attention ([renaissance](https://github.com/Archimedes1618/renaissance) reports 13.3-13.9 TF
on MI60), video (LTX-2.5 bf16 split over two cards) and SeedVR2 upscaling to 2K/4K.
