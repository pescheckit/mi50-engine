# ComfyUI on the MI50

Image and video generation on AMD MI50 cards (gfx906), which AMD's own PyTorch no longer supports. Everything runs in
16-bit, and every speed-up below keeps the output **identical**, pixel for pixel.

## Speed on one card

One MI50, 16-bit, 190 W, 1024x1024, model already loaded:

| Model | First run | Now | Improvement |
|---|---|---|---|
| Qwen-Image 2.1, 25 steps | 122 s | **76.9 s** | **1.59x as fast** (37 % less time) |
| Z-Image Turbo, 8 steps | 32.5 s | **29.5 s** | **1.10x as fast** (9 % less time) |

Z-Image has not been timed on one card since our attention kernel of 31 December.

## The whole history

Every improvement on one card, from the first run until now, in 16-bit with identical output. "Whole image" is
1024x1024. Until 25 December most tests ran at 225 W; from 30 December everything runs at 190 W.

| Date (2026) | What we did | Measured on | Before | After | Gain |
|---|---|---|--:|--:|--:|
| 21 Dec | **First 16-bit run: Qwen-Image** | whole image, 190 W | | 122 s | |
| 21 Dec | **First 16-bit run: Z-Image** | whole image, 190 W | | 32.5 s | |
| 22 Dec | Attention walks memory in a better order (patch 01) | one attention call, video size | 2913 ms | 1398 ms | **-52 %** |
| | | LTX-2.5, one step at 1024x768 | 36.6 s | 30.9 s | **-16 %** |
| | | Qwen-Image and Z-Image | | | -1 % |
| 23 Dec | Text part of LTX-2.5 over all CPU cores | per new prompt | 90 s | 12 s | **-87 %** |
| 23 Dec | Weights in pinned memory | LTX-2.5, one small step | 5.8 s | 4.9 s | -16 % |
| 24 Dec | Faster norms and position encoding | Qwen-Image, whole image | 108.5 s | 106.2 s | -2 % |
| 24 Dec | The same, and models stay on the card | Z-Image, whole image | 31.7 s | 29.0 s | -9 % |
| | | Z-Image, new prompt | 35.7 s | 29.2 s | **-18 %** |
| 24 Dec | Fewer copies per block (09), weights stored in fp16 (10) | LTX-2.5, one large step | | | -0.5 s |
| 24 Dec | Video frames converted in groups (11) | saving one clip | 5.5 s | 3.0 s | **-45 %** |
| 25 Dec | Faster weight conversion and SwiGLU | Qwen-Image, whole image | 106.9 s | 104.5 s | -2 % |
| 25 Dec | Text model goes on and off the card faster | Qwen-Image, new prompt | 114.3 s | 109.4 s | -4 % |
| 25 Dec | Text part of LTX-2.5 on the card | per new prompt | 9 s | 2.6 s | **-71 %** |
| 30 Dec | **Our own matrix multiplication kernel** (13), 190 W | Qwen-Image, whole image | 112.1 s | 97.1 s | **-13 %** |
| | | Z-Image, whole image | 33.1 s | 29.5 s | **-11 %** |
| 31 Dec | **Our own attention kernel** (16), 190 W | one attention call | 24.1 ms | 17.9 ms | **-26 %** |
| | | Qwen-Image, 8 steps | 32.0 s | 30.4 s | -5 % |
| | | Qwen-Image, whole image | 97.1 s | **93.5 s** | -4 % |
| 31 Dec | **Both kernels reuse each result directly** (13 and 16), 190 W | one matrix multiplication | 10.0-10.7 TMAC/s | 10.5-11.3 TMAC/s | **+5 % speed** |
| | | one attention call | 17.8 ms | 16.9 ms | -5 % |
| | | Qwen-Image, 12 steps, same card | 43.0 s | **41.1 s** | **-4.5 %** |
| 31 Dec | Photo edits skip the unused negative prompt and remember the photo | Qwen-Image edit, 6 steps, 190 W | 38.6 s | **35.1 s** | **-9 %** |
| 31 Dec | **Weights stay repacked on the card, q, k and v in one multiplication** (18), smaller last rounds in both kernels, models stay on the card, PNG on 8 threads (19), 190 W | Qwen-Image, whole image, new prompt | 85.0 s | **79.3 s** | **-6.7 %** |
| | | Qwen-Image, 1328x768, 4 steps | 16.5 s | 14.3 s | -13 % |
| 1 Jan | **No small kernels between the big ones** (`fused_block.py`), attention fetches its next keys and values early (16), 190 W | Qwen-Image, whole image, new prompt | 80.4 s | **76.9 s** | **-4.3 %** |
| | | same prompt, new seed | 78.9 s | 75.4 s | -4.5 % |
| 1 Jan | **Attention to a short text** reads four heads in turn (16) | LTX-2.5 without sound, one large step | 21.9 s | **20.9 s** | **-4.4 %** |
| 1 Jan | **Video without the small kernels**: a whole block (20) and the decoder (22) merged, attention keeps part of its queries close by (16), frames saved on a second thread (21), 190 W | LTX-2.5 without sound, 5 s at 1024x768, whole clip | 128.2 s | **116 s** | **-9.5 %** |
| | | turning the result into 121 frames | 23.0 s | 20.4 s | -11 % |
| 1 Jan | Text part of LTX-2.5 reads only the prompt's own words | new prompt of 80 tokens | 2.9 s | 1.0 s | **-66 %** |
| 1 Jan | **Our own convolution for the decoder** (23), negative prompt only when used, 190 W | LTX-2.5 without sound, whole clip | 116 s | **112.8 s** | **-2.8 %** |
| | | turning the result into 121 frames | 20.4 s | 18.1 s | -11 % |
| 1 Jan | Large weights take the fast way to the card (24) | LTX-2.5, first clip after a start | 139 s | 131 s | -6 % |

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
- **LTX-2.5 22B distilled** (42 GB in bf16, Gemma 12B text encoder): image-to-video with sound, or without
  (`bench/comfyui/workflows/ltx-i2v-silent.json`, three cards: the steps on one, the text encoder and the decoder each on another). A 5 s clip at 1024x768,
  190 W: 150 s with sound, **128 s** without.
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
