# ComfyUI on the MI50

Image and video generation on AMD MI50 cards (gfx906), which AMD's own PyTorch no longer supports. Everything runs in
16-bit, and every speed-up below keeps the output **identical**, pixel for pixel.

## How fast it is now

Models loaded, 190 W a card:

| Model | What you get | 1 card | 2 cards | 4 cards |
|---|---|---|---|---|
| Qwen-Image 2.1 | image, 1024x1024, 25 steps | 93.5 s | 60 s | **35 s** |
| Z-Image Turbo | image, 1024x1024, 8 steps | 29.5 s | 20 s | **13-15 s** |
| LTX-2.5 22B | video with sound, 1024x768, 5 s | | 117 s | **86 s** |
| SeedVR2 7B | video upscale to 1536x1152, 21 frames | | **108 s** | |

The two-card times are from 30 December 2026, before the newest attention kernel. A new prompt takes Qwen-Image 37-39 s
on four cards.

## How we got there

### Qwen-Image 2.1: 122 -> 35 s

One 1024x1024 image, 25 steps, 190 W:

| Date (2026) | What we did | Cards | Time |
|---|---|---|---|
| 21 Dec | First run in 16-bit, computed in fp16 instead of fp32 | 1 | 122 s |
| 22 Dec | Attention reads memory in a better order (about 1 % of this) | 1 | 117.5 s |
| 25 Dec | Faster norms, position encoding, weight conversion and SwiGLU | 1 | 112 s |
| 30 Dec | Our own matrix multiplication kernel | 1 | 97 s |
| 30 Dec | Two cards work on every step | 2 | 60 s |
| 31 Dec | Four cards work on every step | 4 | 39.7 s |
| 31 Dec | Our own attention kernel, and the first step shared too | 4 | **35 s** |

With a **new prompt** the last change took it from 53 to 37 s: the text model and the image model now swap places
without a needless copy.

### Z-Image Turbo: 32.5 -> 13-15 s

| Date (2026) | What we did | Cards | Time |
|---|---|---|---|
| 21 Dec | First run in 16-bit | 1 | 32.5 s |
| 30 Dec | Our own matrix multiplication kernel | 1 | 29.5 s |
| 30 Dec | Two cards work on every step | 2 | 20 s |
| 31 Dec | Four cards work on every step | 4 | **13-15 s** |

### LTX-2.5 video: 383 -> 86 s

One clip of 5 s at 1024x768, with sound:

| Date (2026) | What we did | Cards | Power | Time |
|---|---|---|---|---|
| 21 Dec | First run, with loading | 2 | 190 W | 383 s |
| 22 Dec | Attention reads memory in a better order | 2 | 225 W | 341 s |
| 23 Dec | Text part over all CPU cores, faster copies from RAM; from here on with the models loaded | 2 | 225 W | 190 s |
| 24 Dec | Fewer copies per block, weights stored in fp16, decoding in a pipeline | 2 | 225 W | 176 s |
| 25 Dec | Two cards work on every step, text part on the card | 2 | 225 W | 123 s |
| 30 Dec | Our own matrix multiplication kernel | 2 | 190 W | 117 s |
| 31 Dec | Four cards work on every step, models read straight from their file | 4 | 190 W | **86 s** |

The first clip after a start went from 205 to 138 s on 31 December.

### SeedVR2 upscaling

The stock version ran out of memory. With our fixes 21 frames take 178 s, and **108 s** with fp16 made to work.
Sampling 41 frames went from 42 to **23 s** with a second card.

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

- **Z-Image Turbo** (Apache 2.0, 8 steps): the fastest, 13-15 s an image on four cards.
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
