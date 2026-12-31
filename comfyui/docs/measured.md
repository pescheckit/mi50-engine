# Measurements

The history behind the times in the [README](../README.md).

Images, warm, 1024x1024, 190 W, bf16 files computed in fp16, with patch 13 (2026-12-30; four cards 2026-12-31):

| Model | Steps | One card | Two cards (`image_split2`) | Four cards | Before patch 13, one card |
|---|---|---|---|---|---|
| Z-Image Turbo | 8 | 29.5 s | 20.0 s | **13-15 s** | 33.1 s |
| Qwen-Image 2.1 | 25 | 93.5 s (2026-12-31, with patch 16; 97.1 s before) | 60.1 s | **35 s** (new prompt 37 s; patches 16, 17) | 112.1 s |

The first measurements, one card at 190 W (2026-12-21, before most patches and nodes):

| Model | Files | Steps | Per step | Per image |
|---|---|---|---|---|
| Z-Image Turbo | bf16 (computed in fp16) | 8 | 3.69 s | 32.5 s |
| Z-Image Turbo | int8 | 8 | 2.32 s | 23 s |
| Ming-Image 0.2 | int8 | 12 | 2.57 s | 31 s |
| Qwen-Image 2.1 | int8 | 25 | 2.82 s | 72 s |
| Qwen-Image 2.1 | bf16 (computed in fp16 via `ModelComputeDtype`) | 25 | 4.4 s | 122 s |

On a hard prompt (hands, lettering on a mug and a sign, counted objects) Z-Image and Qwen-Image got the lettering right,
Ming drew four apples where the prompt asked for three. Several cards running one model each, at the same time, do
not slow each other down.

Video, LTX-2.5 22B distilled image-to-video, bf16 weights computed in fp16, ComfyUI's own two-stage graph
(`video_ltx2_5_i2v`), 1024x768, 5 s at 24 fps (121 frames) with audio, on two MI50s (transformer and text encoder on
one, VAEs on the other):

| Part | Time |
|---|---|
| stage 1, 512x384, 8 steps | 60 s (7.5 s a step) |
| stage 2, 1024x768, 3 steps | 110 s (36.6 s a step) |
| whole clip, including the text encoder and loading | 6 min 23 s |

Now, with four cards on every step (`ltx-i2v-4cards.json`, 190 W, 2026-12-31): **86 s** with the models loaded, 151 s for
the first clip after a start. Two cards (`ltx-i2v-fast.json`, 2026-12-30): 117 s. The table and the times below are from before that.

At 225 W with the attention grid swap: stage 2 30.9 s a step (36.6 s without it, same output), the whole clip
including the decode in 5 min 41 s.

The same clip generated directly at 1536x1152 (stage 1 at 768x576): stage 1 at 6.8 s a step, stage 2 at 144.7 s a step,
13 min 22 s in all.

SeedVR2 7B, 21 frames to 1536x1152, with the VAE patch: 108 s for everything with the fp16 fix (plain fp16: black; fp32: 178 s), encode+decode 200 s cold on one card,
76 s warm tiled on one card, 54 s warm over two. Sampling 41 frames: 42 s on one card, 23 s on two with the chunk node.

### Power

Every card runs at a 190 W cap, ComfyUI's too (since 2026-12-30). The A/B below is from before patch 13 and changed only
the cap: same image, same workflow, same card, warm.

| | 190 W | 225 W |
|---|---|---|
| clock under load | 1380-1450 MHz | 1490-1530 MHz |
| Z-Image Turbo bf16, 1024x1024 | 33.7 s | 32.0 s (-5%) |
| Qwen-Image 2.1 bf16, 1024x1024 | 117.5 s | 110.8 s (-6%) |
| SeedVR2 7B, one sampling step | 1.45 s | 1.38 s (-5%) |

Video (LTX-2.5) was not measured at both caps on its own: its 225 W numbers above also include the attention grid
swap.
The whole box then draws at most 8 x 190 = 1520 W for the GPUs.

## Other video models, measured (2026-12-22)

Image-to-video, one clip of 5 s at about 850x480, the start frame and prompt of `bench/comfyui/workflows/*-small.json`,
two MI50s at 225 W, 16-bit weights computed in fp16. Warm: models already loaded; cold: the first run, with loading.

| Model | Steps | Per step | Clip, warm | Clip, cold | Sound |
|---|---|---|---|---|---|
| LTX-2.5 22B distilled, 896x512 (stage 1 at 448x256), 121 frames | 8 + 3 | 16.7 s (stage 2) | **117 s** | 314 s | yes |
| Wan 2.2 A14B I2V + lightx2v 4-step LoRA, 832x480, 81 frames at 16 fps | 2 + 2 | 117-126 s | 466 s | 584 s | no |
| HunyuanVideo 1.5 480p I2V step-distilled, 848x480, 121 frames | 8 | 106 s | | 19 min 48 s | no |

LTX stays the video model. Its VAE packs 32x32x8 pixels into one token, so a step has a quarter of the tokens of
HunyuanVideo 1.5 (16x16x4) at the same size, and attention, the slowest part on this card, grows with the square of
that. NVIDIA's table in the SANA-Video 2.5 model card shows the same order on a GB200 (LTX 5.3 s, HunyuanVideo 4-step
17.4 s, Wan 2.2 A14B + Lightning 27.4 s a clip); on the MI50 the gap is wider.

Two things the runs showed: ComfyUI held back ~19 GB per card for a step's working memory while the cards used 41-53%,
so half of each 28.6 GB Wan expert streamed from RAM every step; and MiniMax H3 and everything built on it (H3-Tiny,
Pika H3 Flex, the H3 turbo LoRAs) are licensed for use outside the EU, UK, US and Korea only. SANA-Video 2.5
(Apache 2.0, linear attention, as fast as LTX on NVIDIA's table) takes text only and has no ComfyUI support yet.

Avoid fp8, mxfp8 and nvfp4 files: gfx906 has no hardware for them. ComfyUI-GGUF issue #487 reports Qwen-Image 2.1
GGUF failing on newer ComfyUI.

## What the card can do

The MI50 has no matrix cores and no bf16 or fp8 hardware. About 26 TFLOPS fp16 on paper at 1.725 GHz; at a 190 W cap
it runs ~1.33 GHz. Image and video models are bound by compute, unlike chat decoding, which is bound by memory. int8
(GPU-Tuning's dot4 kernels) runs at roughly twice the fp16 rate, which is why 16-bit files cost ~40% more time a step.
bf16 weights only run fast if they are computed in fp16: ComfyUI picks fp16 by itself only for models whose class lists
it (Z-Image does, Qwen-Image 2.1 and LTX do not).

## Still open

- Fused Z-Image kernels: built and measured ([changes](changes.md)), off because the output differs slightly.
- LTX after SeedVR2 reloads every model from disk (~234 s, like a cold start): ComfyUI's RAM cache drops the inactive
  workflow's models. `--cache-ram 10 32` keeps them (160-172 s) but slows SeedVR2 after LTX (47 s) and takes much more
  host RAM, so it is not on.
- SeedVR2 7B on a whole 121-frame clip with the chunk and VAE nodes over two cards, and 4K.
- Some LTX-2.5 runs in test containers took 280-291 s warm (stage 2 43 s a step, cards at ~60 W) where the same
  workflow normally takes 117-126 s. It happened with the MultiGPU loaders putting the text encoder and VAE on cuda:1
  while the box was swapping; the cause is not found. Check `vmstat` and the card power before trusting a slow baseline.
