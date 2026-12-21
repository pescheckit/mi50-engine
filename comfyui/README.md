# ComfyUI on the MI50

Image and video generation on the same cards as the chat engines. AMD's PyTorch releases dropped gfx906. This image builds on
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
  image or video model on the other. Its plain loaders (`CLIPLoaderMultiGPU`, `VAELoaderMultiGPU`) work; its DisTorch2
  loaders do not on ComfyUI v0.49 (see the log). It also replaces ComfyUI's global model loader, which broke every
  model larger than its card until the patch in the Dockerfile.

Three patches in the Dockerfile make the pinned pieces work together on v0.49; each asserts that the code it
replaces is still there, so a version bump fails the build instead of silently doing nothing:

| Patch | Without it |
|---|---|
| GPU-Tuning `gfx906_attention_containers` passes the mask and extra arguments through | Z-Image (Lumina-style models) fails every run: `takes 4 positional arguments but 5 were given` |
| ComfyUI-MultiGPU: `lowvram_available` (removed in v0.49) treated as true | any model larger than its card fails to load, with or without a MultiGPU node: `cannot import name 'lowvram_available'` |
| GPU-Tuning's `prefetch_queue_pop` wrapper passes extra arguments through | streaming weights from RAM (video models) fails at the first step: `unexpected keyword argument 'malloc_close_scope'` |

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

ComfyUI's defaults are the slowest paths on gfx906: it sees no bf16, so it computes Qwen-Image 2.1 and LTX in **fp32**, and it
picks **sub_quad** attention, because PyTorch attention is only turned on for newer AMD chips (ComfyUI v0.49.0,
`comfy/model_management.py`, `comfy/supported_models.py`). The image starts with:

| Argument / setting | Why | Effect (theirs or estimated) |
|---|---|---|
| `--use-split-cross-attention` | split attention instead of sub_quad | 121 -> 41 ms an attention call at the Qwen-Image shape on an MI50 ([LaoBro](https://github.com/LaoBro/ComfyUI-GPU-Tuning/blob/main/docs/GFX906_EXPERIMENTS.md)); same image |
| no `--fp16-unet`, `COMFY_GPU_TUNE_DIT_FP16=all` | GPU-Tuning's fp16 forward for every DiT | casts activations to fp16 and reruns an overflowing step in fp32, but hooks the Linears back to the model's compute dtype, so a model ComfyUI computes in fp32 (Qwen-Image 2.1, LTX) stays fp32 where the time goes. Measured here: those need `ModelComputeDtype` fp16 in the workflow; Z-Image is fp16 by itself, and `--fp16-unet` changes nothing for it |
| `HIP_FORCE_DEV_KERNARG=1` | kernel arguments in device memory, fewer host round trips per launch | no gain measured for images; reported -17.5% a step for LTX on another ROCm card |
| triton, MIOpen and TunableOp caches under `/data/cache` | kernels compiled once, not per container | first image only |
| `STOPSIGNAL SIGINT` | TunableOp saves its results only on a clean exit | keeps a tuning session |

First run on an MI50 (2026-12-21, still with `--fp16-unet`): Qwen-Image 2.1 int8 at 1024x1024, 25 steps, 2.99 s a step,
142 s in all with the first load. TunableOp does nothing for the node's int8 and attention paths, which never reach
rocBLAS. Everything tried since is in the log below.

## What we tried, and what happened

A log, newest last, so nobody has to find these out again. All on MI50s at a 190 W cap (~1.33 GHz), ComfyUI v0.49.0,
GPU-Tuning dc5dc24, images at 1024x1024, warm (model already loaded) unless noted. "Output" means the image, judged
by eye and by pixels.

| Tried | What happened | Verdict |
|---|---|---|
| Z-Image Turbo with GPU-Tuning's attention (before our patch) | every run failed: `gfx906_attention_containers() takes 4 positional arguments but 5 were given`, because Lumina-style models pass the mask positionally | fixed by the patch in the Dockerfile (mask and extra arguments passed through) |
| `GpuTuningModelSettings` with only `model` connected | HTTP 400 on every job | the node needs all of its inputs in an API workflow |
| EasyCache on Qwen-Image 2.1 int8 (default threshold, one run) | "skipped 9/25 steps, 1.56x", and the image was pure noise; cause not found (suspect: GPU-Tuning's Qwen-only `qwen21_residual_fuse`) | off |
| GPU-Tuning int8 attention | fine on Z-Image, horizontal stripes on Ming-Image 0.2 | off: it changes the output |
| GPU-Tuning QKV fusion | did not engage ("qkv fusion off, not a QuantizedTensor"), 2.34 s a step either way | off |
| `HIP_FORCE_DEV_KERNARG=1` | Z-Image int8 2.32 -> 2.37 s a step, i.e. no gain for images; reported -17.5% a step for LTX video on another ROCm card ([TheRock #2845](https://github.com/ROCm/TheRock/issues/2845)) | on; meant for video |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | **hangs** the first model load: the log stops at `Requested to load ...`, 0% CPU and 0% GPU, for minutes | never on gfx906 |
| `--fp16-unet` with a **bf16** Z-Image file | no effect: without the flag ComfyUI already loads it as fp16 (`model weight dtype torch.float16, manual cast: None`), 3.69 vs 3.70 s a step | not needed for Z-Image; check that log line per model, since Qwen-Image falls back to fp32 |
| Z-Image Turbo int8 vs bf16 (8 steps) | int8 2.32 s a step, 23 s an image; bf16 (computed in fp16) 3.69 s a step, 32.5 s an image | 16-bit costs ~40% here: fp16 is about half the int8 rate on this chip |
| One ComfyUI per card, one model each, three images at once | Z-Image 23 s, Ming 31 s, Qwen-Image 72 s, all started in the same second: no slowdown from running side by side | run A/B tests in parallel, one variant per card |
| The same prompt twice | the second run "took 1 s": ComfyUI returned its cached result | change the seed between runs |
| GPU-Tuning's fp16 GEMM on vs off (`COMFY_GPU_TUNE_F16_GEMM=0`), Z-Image bf16, two cards at once | 3.63 vs 3.93 s a step: the node's own kernel is used and is 8% faster than rocBLAS | leave on |
| EasyCache on Z-Image Turbo (8 steps), thresholds 0.05-1.0, three prompts, same seeds | works, no noise, no clash with GPU-Tuning (same result with the node bypassed). 0.05 and 0.1 skip nothing (identical pixels); 0.2 skips 0-2 steps; 0.3/0.5 skip 2 (25.7 s instead of 33 s, 1.28x); 1.0 skips 3 (22.1 s, 1.5x). From 0.3 up the image is a slightly different render of the same scene (window panes, textures); lettering and hands stay right | off: the gain comes only with a changed image; with 8 steps there is little to skip |
| LTX-2.5 bf16 as loaded by default | `model weight dtype torch.bfloat16, manual cast: torch.float32`: its model class lists only bf16 and fp32, so on gfx906 it computes in fp32; `COMFY_GPU_TUNE_DIT_FP16=all` does not help (GPU-Tuning hooks the Linears back to the fp32 compute dtype) | add `ModelComputeDtype` fp16 after the loader. Qwen-Image 2.1 has the same table and gets the same node |
| `ModelComputeDtype` fp16 on LTX-2.5 (no NaN retry from GPU-Tuning then) | 121 frames, no black or broken frames, mean luma 132, audio present | use it |
| DisTorch2 loader (`UNETLoaderDisTorch2MultiGPU`) for the 42 GB LTX transformer | fails: `cannot import name 'lowvram_available'`; the pinned plugin predates ComfyUI v0.49 | use ComfyUI's own `UNETLoader`: it keeps what does not fit on the card in RAM by itself (27.3 GB on the card, 12.8 GB offloaded) |
| Splitting one model's layers over two cards | only one card computes either way, and both routes cross the same PCIe link, so it is no faster than streaming from RAM | give the second card the text encoder or the VAE instead |
| LTX text encoder (Gemma 12B, 26 GB) on the second card next to the VAEs | VAE decode ran out of memory there: Gemma stays loaded (23 GB) | text encoder on the LTX card (it runs first and is moved out for the transformer); the second card holds only the VAEs |

## Measured

Images, warm, 1024x1024:

| Model | Files | Steps | Per step | Per image |
|---|---|---|---|---|
| Z-Image Turbo | bf16 (computed in fp16) | 8 | 3.69 s | 32.5 s |
| Z-Image Turbo | int8 | 8 | 2.32 s | 23 s |
| Ming-Image 0.2 | int8 | 12 | 2.57 s | 31 s |
| Qwen-Image 2.1 | int8 | 25 | 2.82 s | 72 s |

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

## Which model

One model per card, so nothing swaps: an image model with its text encoder fits one 32 GB card in 16-bit, a 22B video
model does not and streams the rest of its weights from RAM.

- **Z-Image Turbo** (Apache 2.0, 8 steps): the fast default, 32.5 s an image in 16-bit.
- **Qwen-Image 2.1** (7B, Qwen3-VL 8B text encoder, 14 + 17.5 GB in bf16): editing, and long text in an image.
- **LTX-2.5 22B distilled** (42 GB in bf16, Gemma 12B text encoder): image-to-video with sound.
- **SeedVR2 7B** (fp16): video upscaling, next to be measured.

For clips: the start frame from the image model at the final size, drafts at 1024x768 to settle prompt and motion,
the final at about 1080p natively (1536x1152: both stages need sizes divisible by 32), and SeedVR2 only for 4K.

Avoid fp8, mxfp8 and nvfp4 files: gfx906 has no hardware for them. ComfyUI-GGUF issue #487 reports Qwen-Image 2.1
GGUF failing on newer ComfyUI.

## What the card can do

The MI50 has no matrix cores and no bf16 or fp8 hardware. About 26 TFLOPS fp16 on paper at 1.725 GHz; at a 190 W cap
it runs ~1.33 GHz. Image and video models are bound by compute, unlike chat decoding, which is bound by memory. int8
(GPU-Tuning's dot4 kernels) runs at roughly twice the fp16 rate, which is why 16-bit files cost ~40% more time a step.
bf16 weights only run fast if they are computed in fp16: ComfyUI picks fp16 by itself only for models whose class lists
it (Z-Image does, Qwen-Image 2.1 and LTX do not).

## Still open

- A faster fp16 attention: [renaissance](https://github.com/Archimedes1618/renaissance) (Apache-2.0) reports 13.3-13.9
  TFLOPS on an MI60 against ~9-10 for GPU-Tuning's at our clock; worth ~7-8% a step (estimate), not bit-identical.
- Fused norm + adaLN kernels for Z-Image (QK-norm + RoPE is already one Triton kernel through GPU-Tuning).
- The power cap: the only bit-identical speed-up, up to ~1.2-1.3x if the clock reaches ~1.6-1.7 GHz (estimate).
- 1536x1152 clips, SeedVR2 7B to 2K and 4K, and Raylight (two cards computing one step together; untested on gfx906).
