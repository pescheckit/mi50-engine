# ComfyUI on the MI50

Image generation on the same cards as the chat engines. AMD's PyTorch releases dropped gfx906, so this folder
builds on [mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906), which publishes a daily ComfyUI image with
PyTorch 2.14.1 on a ROCm 10.1 that still carries gfx906 kernels. We pin that image by digest and add the
[GGUF loader](https://github.com/city96/ComfyUI-GGUF), so 20B image models such as Qwen-Image fit in 32 GB as Q8_0.

CI (`.github/workflows/build.yml`, job `comfyui`) builds the image on every change and every Monday, and starts
ComfyUI once on the CPU (`--quick-test-for-ci`), so a broken base image or loader shows up before a deploy does.

## Run

```bash
docker build -t mi50/comfyui comfyui/
docker run -d --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  -e ROCR_VISIBLE_DEVICES=7 -e PERSISTENCE_PATH=/data -v $PWD/comfy-data:/data -p 8188:8188 mi50/comfyui
```

`--disable-dynamic-vram` is the default argument: ComfyUI 0.34+ needs it on gfx906 under ROCm 7.14 and newer.
Arguments passed to `docker run` replace the defaults, so keep that one.

## Defaults, and why

ComfyUI's defaults are the slowest paths on gfx906: it sees no bf16, so it computes Qwen-Image in **fp32**, and it
picks **sub_quad** attention, because PyTorch attention is only turned on for newer AMD chips (ComfyUI v0.49.0,
`comfy/model_management.py`, `comfy/supported_models.py`). The image starts with:

| Argument / setting | Why | Effect (theirs or estimated) |
|---|---|---|
| `--use-split-cross-attention` | split attention instead of sub_quad | 121 -> 41 ms an attention call at the Qwen-Image shape on an MI50 ([LaoBro](https://github.com/LaoBro/ComfyUI-GPU-Tuning/blob/main/docs/GFX906_EXPERIMENTS.md)); same image |
| `--fp16-unet` | fp16 instead of fp32 compute | fp16 GEMMs ~1.8x fp32 on an MI50 ([MI50TorchRecipe](https://github.com/ToJupiter/MI50TorchRecipe)); slightly different image. Qwen-Image 2.1 clamps for fp16; v1 may turn black |
| `MIOPEN_USER_DB_PATH`, `MIOPEN_CUSTOM_CACHE_DIR` under `/data` | VAE kernels compiled once, not per container | first image only |
| `STOPSIGNAL SIGINT` | TunableOp saves its results only on a clean exit | keeps a tuning session |

Next, to measure on a card: a TunableOp session (`-e PYTORCH_TUNABLEOP_TUNING=1` once at the real sizes: ~30 %
on an MI50 per mixa3607), and [LaoBro/ComfyUI-GPU-Tuning](https://github.com/LaoBro/ComfyUI-GPU-Tuning), a custom
node with its own gfx906 attention and GEMM kernels: Qwen-Image 2.1 int8 at 1024x1024 from 19.7 to 3.55 s a step
on an MI50 (their numbers).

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
