# ComfyUI on the MI50

Image and video generation on AMD MI50 cards (gfx906), which AMD's own PyTorch no longer supports. Everything runs in
16-bit, and every speed-up below keeps the output **identical**, pixel for pixel.

## Speed on one card

One MI50, 16-bit, 190 W, 1024x1024, model already loaded:

| Model | First run | Now | Improvement |
|---|---|---|---|
| Qwen-Image 2.1, 25 steps | 122 s | **93.5 s** | **1.30x as fast** (23 % less time) |
| Z-Image Turbo, 8 steps | 32.5 s | **29.5 s** | **1.10x as fast** (9 % less time) |

Z-Image has not been timed on one card since our attention kernel of 31 December.

## How Qwen-Image got faster

| Date (2026) | What we did | Time per image | Gain |
|---|---|---|---|
| 21 Dec | First run in 16-bit | 122 s | |
| 22 Dec | Next version; attention reads memory in a better order (about 1 % of this) | 117.5 s | -4 % |
| 25 Dec | Faster norms, position encoding, weight conversion and SwiGLU | 112.1 s | -5 % |
| 30 Dec | Our own matrix multiplication kernel | 97.1 s | **-13 %** |
| 31 Dec | Our own attention kernel | **93.5 s** | -4 % |

## What each improvement gives

Measured before and after on one card, with identical output:

| Improvement | Measured on | Before | After | Gain |
|---|---|---|---|---|
| Matrix multiplication kernel (patch 13) | Qwen-Image, whole image | 112.1 s | 97.1 s | **-13 %** |
| | Z-Image, whole image | 33.1 s | 29.5 s | **-11 %** |
| Attention kernel (patch 16) | one attention call, Qwen-Image size | 24.1 ms | 17.9 ms | **-26 %** |
| | Qwen-Image, one step | 3.30 s | 3.13 s | -5 % |
| Attention memory order (patch 01) | one attention call, LTX-2.5 video size | 2913 ms | 1398 ms | **-52 %** |
| | LTX-2.5, one step at 1024x768 | 36.6 s | 30.9 s | **-16 %** |
| Norms and position encoding (`rms_rope_rows`) | Qwen-Image, whole image, 225 W | 108.5 s | 106.2 s | -2 % |
| Weight conversion and SwiGLU | Qwen-Image, whole image, 225 W | 106.9 s | 104.5 s | -2 % |
| Text model on and off the card (`pinned_offload`) | Qwen-Image, new prompt, 225 W | 114.3 s | 109.4 s | -4 % |

## More detail

| Page | What is in it |
|---|---|
| [Patches and nodes](docs/changes.md) | every change, what it fixes and how to turn it off |
| [What we tried](docs/log.md) | the full log, including what did not help |
| [Measurements](docs/measured.md) | older numbers, 190 W against 225 W, other video models, open problems |
| [Settings](docs/defaults.md) | how ComfyUI starts in this image, and why |

## Run

```bash
docker pull ghcr.io/pescheckit/mi50-comfyui:latest     # or build it: docker build -t mi50/comfyui comfyui/
docker run -d --device /dev/kfd --device /dev/dri \
  --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3) --stop-timeout 30 \
  -e ROCR_VISIBLE_DEVICES=6,7 -v $PWD/comfy-data:/data -v $PWD/models:/comfyui/models -p 8188:8188 \
  ghcr.io/pescheckit/mi50-comfyui:latest
```

`ROCR_VISIBLE_DEVICES` picks the cards: one is enough for images; video (LTX-2.5) wants two, text encoder on one and
the video model on the other.

`/data` holds input, output, user settings and the kernel and tuning caches; models go in `/comfyui/models`. The node's settings
are two nodes in a workflow (GPU Tuning Model Settings, GPU Tuning CLIP Settings) and `COMFY_GPU_TUNE_*` variables
([its CONFIG.md](https://github.com/LaoBro/ComfyUI-GPU-Tuning/blob/master/docs/CONFIG.md)); `COMFY_GPU_TUNE=off` turns
it off for an A/B. A TunableOp session: `-e PYTORCH_TUNABLEOP_TUNING=1` once at the real image sizes, then stop the
container cleanly (it saves to `/data/cache/tunableop.csv`).

## Which model

One model per card, so nothing swaps: an image model with its text encoder fits one 32 GB card in 16-bit, a 22B video
model does not and streams the rest of its weights from RAM.

- **Z-Image Turbo** (Apache 2.0, 8 steps): the fastest, 29.5 s an image on one card.
- **Qwen-Image 2.1** (7B, Qwen3-VL 8B text encoder, 14 + 17.5 GB in bf16): editing, and long text in an image.
- **LTX-2.5 22B distilled** (42 GB in bf16, Gemma 12B text encoder): image-to-video with sound.
- **SeedVR2 7B** (fp16, Comfy-Org's file): video upscaling; needs the VAE patch, use the multi-GPU VAE nodes.

For clips: the start frame from the image model at the final size, drafts at 1024x768 to settle prompt and motion,
the final at about 1080p natively (1536x1152: both stages need sizes divisible by 32), and SeedVR2 only for 4K.

## What is in the image

It builds on our [vLLM image](../vllm/) (PyTorch 2.15 and triton 3.9 for gfx906, from
[ttdxq](https://github.com/ttdxq/gfx906-vllm), on ROCm 10.1 libraries) and adds, all pinned:

- **ComfyUI** v0.49.0
- **[ComfyUI-GPU-Tuning](https://github.com/LaoBro/ComfyUI-GPU-Tuning)** (MIT): attention, matrix and int8 kernels for gfx906
- **[ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)** (GPL-3.0, archived upstream): lets each loader pick its card
- **[ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)**: GGUF model files
- **[Viggle's Qwen-Image turbo nodes](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo)** (Qwen research license)
- **our own [patches](patches/) and [nodes](nodes/)**

[Dockerfile.mixa](Dockerfile.mixa) is a smaller build without triton; int8 models do not work on it.
