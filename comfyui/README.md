# ComfyUI on the MI50

Image and video generation on the same cards as the chat engines. AMD's PyTorch releases dropped gfx906. This image builds on
our vLLM image ([../vllm/](../vllm/)), whose [ttdxq](https://github.com/ttdxq/gfx906-vllm) wheels bring PyTorch 2.15
for gfx906 **with triton 3.9** on ROCm 10.1 libraries, and adds, all pinned:

- ComfyUI v0.49.0;
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), for GGUF model files;
- [Viggle's Qwen-Image 2.1 turbo nodes](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo) (one file, Qwen research license): sigmas with its resolution shift and an unmerged LoRA;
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
  model larger than its card until our patch 03.

Fourteen patches make the pinned pieces work together on v0.49 or faster. Each is one file in [patches/](patches/), with
the reason at the top, and the Dockerfile runs them in order. Each asserts that the code it replaces is still there,
so a version bump fails the build instead of silently doing nothing:

| Patch | Without it |
|---|---|
| `02` GPU-Tuning `gfx906_attention_containers` passes the mask and extra arguments through | Z-Image (Lumina-style models) fails every run: `takes 4 positional arguments but 5 were given` |
| `03` ComfyUI-MultiGPU: `lowvram_available` (removed in v0.49) treated as true | any model larger than its card fails to load, with or without a MultiGPU node: `cannot import name 'lowvram_available'` |
| `04` GPU-Tuning's `prefetch_queue_pop` wrapper passes extra arguments through | streaming weights from RAM (video models) fails at the first step: `unexpected keyword argument 'malloc_close_scope'` |
| `06` SeedVR2 VAE (`comfy/ldm/seedvr/vae.py`): skip the channels_last_3d layout and its memory factors where comfy_kitchen has no HIP backend | the layout only pays off with comfy_kitchen's kernels (CUDA, RDNA3/4); on gfx906 every conv3d ran in it on MIOpen, the planner assumed kitchen's footprint, ran out of memory and fell back to slow tiles. 21 frames at 1536x1152: stock ran out of memory in the decode after 16 min, patched encode+decode takes 200 s |
| `01` GPU-Tuning `hip_attn.cu`: launch grid with heads fastest (`blockIdx.x` = batch x head, `blockIdx.y` = query tile) | all resident blocks walked one head, whose key rows lie H x D x 2 bytes apart. Only the block order changes, so the output is bitwise identical (LTX-2.5 clip latents `torch.equal`). Attention at 14080 tokens x 32 heads 380 -> 261 ms, at 32640 tokens 2913 -> 1398 ms; LTX stage 2 36.6 -> 30.9 s a step; images +0.6-1.2 % |
| `05` Video VAE make-room (`comfy/sd.py`): a video VAE that does not fit next to the other models on its card unloads them completely first | LTX-2.5 with Gemma (24 GB) on the VAE card: ComfyUI's estimate for the fp32 decode is ~2 GB short (6.6 GB real per 512/64 tile, 4.7 estimated), it unloads ~1 GB of the encoder, the card stays fragmented and the decode runs out of memory at the end of every clip. Output unchanged; nothing is unloaded when the VAE fits |
| `07` SeedVR2 fp16 compute (`comfy/ldm/seedvr/model.py`): residual stream, norms, modulation and gates in fp32, only matmuls and attention in fp16 | the text tokens' residual stream reaches 1.1e5, over fp16's 65504: inf at block 4, every frame black. With the patch 21 frames at 1536x1152 take 108 s (fp32 compute: 178 s); against fp32 max 7/255, 63.8 dB, the same as fp32 against itself (64.2 dB) |
| `09` LTX-2.5 AV block: per-frame shift/scale/gate kept as `[B, F, 1, D]` instead of expanded per token | 18 per-token copies per block, ~1 GB written and read again per block at stage 2; stage 2 -0.25 s a step, output identical |
| `10` An LTX transformer stored in fp16 (`tools/convert_ltx_fp16.py`) keeps fp16 parameters, no manual cast | every Linear cast its weight bf16 -> fp16 on every call (~0.3 s a step); the converted file holds exactly what that cast produced (checked on the card for all 65536 bf16 values), so the output is identical. bf16 files load as before |
| `11` SaveVideo converts frames to 8-bit 16 at a time | three fresh 5 MB tensors per frame: 5.5 -> 3.0 s per 121-frame clip, the mp4 byte-identical |
| `12` `comfy.ops` cast-buffer retry tries every offload stream | `--async-offload` with more than 2 streams crashed (`'NoneType' object has no attribute 'dim'`) |
| `13` GPU-Tuning fp16 GEMM: a second kernel for 1024 rows and up, x in SGPRs, 32 rows x 128 columns a wave, no LDS in the k loop (the idea of Ruby's `k_mmq_sg`) | the GEMM is ~83 % of an image step and spends its power on LDS reads: 8.6 TMAC/s at 190 W against 9.6-10.4. 14-22 % less time at every Z-Image and Qwen-Image shape, repacking included, bitwise equal; Z-Image 33.1 -> 29.5 s, Qwen-Image 112.1 -> 97.1 s on one card. `F16_GEMM_SG=0` goes back |
| `16` GPU-Tuning fp16 attention: a second kernel for head dim 128, 1024 rows and 512 keys and up, k and v in SGPRs, four waves share 128 rows and a 64-key tile | the stock kernel fills 55 % of its issue slots (counters), waiting for LDS. 4096 rows x 4160 keys x 32 heads 24.1 -> 17.9 ms, 1024 rows 6.5 -> 4.9 ms, bitwise equal on 14 shapes ([attn_equal.py](../bench/comfyui/attn_equal.py)); a Qwen-Image step on one card 3.30 -> 3.13 s. `ATTN_SG=0` goes back |
| `17` `partially_unload` does not pin weights that live in their file; loads read with 8 threads through 512 MB | Qwen-Image's text encoder and transformer swap places at every new prompt; pinning 13-17 GB on the way out cost 1.3-5 s, and the next load read the file again anyway. New prompt, 8 steps, four cards: 20.3 -> 16.0 s. `MI50_UNLOAD_PIN=1` pins as before |

Our own custom nodes, one file each in [nodes/](nodes/):

- `SeedVR2 Multi-GPU VAE Encode/Decode` (`seedvr2_multigpu_vae.py`): ComfyUI's own `tiled_vae` plans and blends the
  tiles, one thread per card runs them, with a VAE copy per extra card. Give it `cuda:0,cuda:1`. Bit-identical to one
  card (0 of 111 M values differ on the test clip); 54 s instead of 76 s for 21 frames at 1536x1152 on two MI50s.
- `KSampler (SeedVR2 chunks, multi-GPU)` (`seedvr2_multigpu_chunks.py`): replaces the KSampler between SeedVR2's
  temporal chunk and merge nodes and samples the chunks in parallel, one worker thread per card, with a cached model
  copy per extra card (about 16 GB of weights stays on it). Each chunk gets exactly the call KSampler would make, so
  the result is bit-identical to one card (6 of 6 seeds); 41 frames at 1536x1152 sample in 23 s instead of 42 s on
  two MI50s. The first call loads the copy and is slower.
- `fused_lumina.py`: Triton kernels for Z-Image's QK-norm + RoPE, norm + adaLN scale, gated residual and SiLU gate,
  each in fp32 with one rounding. 3.69 -> 3.55 s a step, but the pixels differ slightly (PSNR 41 dB), so it is **off**
  unless `COMFY_FUSED_LUMINA=1`. comfy-kitchen's Triton `rms_rope`, which GPU-Tuning switches on, turned out slower on
  gfx906 (3.4 ms a call) than plain PyTorch (2.6 ms); the fused kernel takes 0.47 ms.
- `ltx_text_projection_threads.py`: LTX-2.5's text projection (188160 -> 3840 + 2048) stays on the CPU on cards
  without bf16, and this PyTorch has no MKL or OpenBLAS (`USE_EIGEN_FOR_BLAS`), so that fp32 GEMM ran on one core:
  87 s for an 80-token prompt plus 18 s for the negative, on every new prompt. Split by output rows over all CPU
  threads, each output is still one dot product over the same K, so the conditioning is `torch.equal` and the clip
  identical: 8.1 + 4.3 s. Only `F.linear` calls inside `DualLinearProjection.forward` on CPU tensors are touched.
  `LTX_TE_THREADS=0` disables.
- `distorch_pin.py`: MultiGPU's DisTorch2 moves the blocks that do not fit on the card to RAM with a plain
  `.to("cpu")`, so every step copies them from pageable memory (14.8 GB/s); ComfyUI's own partial load pins. This pins
  them in place with ComfyUI's `pin_memory` (26.3 GB/s), registered so the normal unload unpins. Same bytes, identical
  clip. LTX-2.5 at 22 GB on the card: 17 GB pinned, stage 1 5.8 -> 4.9 s a step, stage 2 17.3 -> 16.6 s.
  `DISTORCH_PIN=0` disables.
- `text_encoder_deterministic.py`: text encoders run with `torch.use_deterministic_algorithms(True)`. HunyuanVideo
  1.5's Qwen2.5-VL runs fp32 GEMMs on rocBLAS kernels with atomics, so the same prompt encoded twice differed (from
  layer 0, up to 4e-4) and the same seed gave a different clip (29 dB). Only the encode call is switched, unlike
  ComfyUI's `--deterministic`, which also turns off non-blocking copies. `TE_DETERMINISTIC=0` disables.
- `resident_small_params.py`: LTX's per-block `scale_shift_table`s in DisTorch2's RAM blocks are plain parameters in
  pageable memory, so each step made ~890 blocking copies that kept the host in lockstep with the card and stopped the
  weight prefetch from running ahead. This keeps the small non-Linear parameters of offloaded blocks on the card
  (10.5 MB). Stage 1 4.78 -> 4.55 s a step, identical. `RESIDENT_SMALL_PARAMS=0` disables.
- `ltx_vae_pipeline.py`: LTX's tiled VAE decode decodes the next tile while the CPU blends the last one. 12.5 -> 11.2 s
  per small clip, identical. `LTX_VAE_PIPELINE=0` disables. During the decode it also sets the caching allocator to
  `max_split_size_mb:1024,max_non_split_rounding_mb:8192` and restores it after (`LTX_VAE_ALLOC=0` disables): from the
  second full-size clip in a process the 120 MiB conv outputs were carved out of the cached 3.5-3.75 GiB PixelNorm
  blocks, which left 7.65 GiB free only in pinned pieces, and the decode ran out of memory. Now clips 2, 3, ... run
  (125.1 / 123.2 s), decode 21.3-22.6 s instead of 25.4 s; the first decode of a process is 30-34 s. With
  `LTX_VAE_DEVICES=cuda:0,cuda:1` the tiles decode on both cards (the VAE cloned bit for bit from pinned host copies,
  the blend in the original order on the calling thread): decode 15-16 s, a full clip with a new prompt ~4 % faster,
  but ComfyUI moves ~7 GB of Gemma off cuda:1 for it and the first such clip after a start is slower. Identical.
- `rms_rope_rows.py`: comfy-kitchen's Triton QK-norm + RoPE ran one program per 128-element head vector (~100k tiny
  programs a call). Same kernel body over 8 heads per program with the original's reduction layout: bitwise equal,
  1.35 -> 0.22 ms a call, ~2.5 % a step on Qwen-Image and Z-Image. `RMS_ROPE_ROWS=0` disables.
- `memory_estimates.py` (off unless `MEM_ESTIMATES=1`): ComfyUI's AMD factor x2.73 on AutoencoderKL decode estimates
  (24.9 GB estimated for a +2.5 GB decode) and its materialized-attention DiT estimate (13.4 GB for +0.5 GB) made it
  unload and reload 4.4 GB of Z-Image and 2.4 GB of its text encoder around every image. With realistic estimates
  everything stays on the card: Z-Image 35.7 -> 30.8 s with a new prompt, identical. Only up to ~1 MP (a first decode
  at a new larger size needs most of the card); not for Qwen-Image, whose encoder and model leave 1.4 GB.
- `conv2d_split_large.py` (off unless `CONV_SPLIT=1`): convs over 2 GiB (Z-Image VAE at 2048x2048) fall back to
  MIOpen's naive fp64-accumulating kernel, 19 s each; row bands with a halo get Winograd. Decode 49 -> 9-11 s, but the
  pixels change by rounding (99.4 dB), so it is off.
- `split_t_conv3d_fast.py`: GPU-Tuning's `split_t_conv3d` copied the whole input once per time tap (three copies per
  3x3x3 conv) and SeedVR2's padded conv inputs were built in a layout that was copied again. One permute, the padded
  buffer allocated in the split's layout, contiguous sums in the same order: same conv2d inputs and sum order, so
  identical. SeedVR2 two cards 64-65 -> 58-62 s (decode 28 -> 23 s); LTX's VAE identical and unchanged in time.
  `SPLIT_T_FAST=0` disables.
- `lanczos_threads.py`: `comfy.utils.lanczos` with the frames in a thread pool, the same PIL call per frame. 21 frames
  1.05 -> 0.34 s, identical. `LANCZOS_THREADS=0` disables.
  `split_t_conv3d_fast` also sums the time taps plus bias in one Triton pass and fills the padded input with
  row-wise Triton copies, same roundings: SeedVR2 47.2 -> 46.6 s. `SPLIT_T_TRITON=0` keeps the PyTorch ops.
- `fast_weight_cast.py`: a bf16 model computed in fp16 (Qwen-Image 2.1 with `ModelComputeDtype` fp16) casts every
  Linear weight bf16 -> fp16 on every call, which PyTorch does at ~300 GB/s (105 ms of a 2.3 s step at 768x768). The
  same conversion in Triton at ~820 GB/s, bitwise equal for all 65536 bf16 bit patterns. Resident weights without
  weight functions only. `FAST_WEIGHT_CAST=0` disables.
- `fused_silu_gate.py`: Qwen-Image's SwiGLU and Z-Image's `nan_to_num(silu(w1 x) * w3 x)` in one Triton kernel with
  the same roundings (equal to `F.silu` for all 65536 fp16 inputs). Qwen-Image 106.9 -> 104.5 s with the cast node.
  `FUSED_SILU_GATE=0` disables.
- `pinned_offload.py`: ComfyUI's partial unload copies weights off the card into fresh pageable memory and pins them
  afterwards; its load unpins and copies from pageable memory (3-5 GB/s, against 28.6 GB/s pinned). This keeps one
  pinned buffer per offloaded weight, so both copies run pinned, same bytes. Qwen-Image moves 6.9 GB of its text
  encoder off and back for every new prompt: unload 3.05 -> 0.13 s. The buffers stay for the life of the model, capped
  by `PINNED_OFFLOAD_MAX_GB` (48). `PINNED_OFFLOAD=0` disables.
- `text_encoder_deterministic.py` no longer NaN-fills new tensors during the encode (deterministic mode does that,
  including the encoder's load buffers): -1.1 s a new prompt. `TE_DETERMINISTIC_FILL=1` keeps the fill.
- `ltx_text_projection_gpu.py`: LTX-2.5's text projection (`DualLinearProjection`, 6-7 s a new prompt on the CPU) on
  the card in Triton with the CPU's exact summation order: 0.3 s, a new prompt's text encode ~9 -> 2.6 s, with a self-check against the CPU result at the first call; on a mismatch it logs
  `SELF-CHECK FAILED` and falls back to the CPU path (threaded by `ltx_text_projection_threads`). Pinned to the
  source it replaces. `LTX_TE_GPU=0` disables.
- `ltx_audio_decode_async.py` (off unless `LTX_AUDIO_ASYNC=1`): when the audio VAE sits on another card than the video
  VAE, the audio decode runs on its own thread during the video decode, ~1 s a full clip. The first version raced
  over ComfyUI's loaded-model list (with `ltx_split2` the video decode's `cleanup_models_gc` hit a half-unloaded
  model and the prompt worker thread died). Now one RLock wraps every model-management entry point, re-applied
  outermost on each call so MultiGPU's patched `load_models_gpu` sits inside, and the worker never enters model
  management: 5 full clips with the split, no crash, identical.
- `image_split2.py` (off unless `IMAGE_SPLIT_DEVICE=cuda:1`): every Z-Image and Qwen-Image step computed on two cards at
  once, half of the image rows each, pixel-identical to one card: Z-Image 29.5 -> 20.0 s, Qwen-Image 97 -> 60 s at
  1024x1024; with three helper cards 13-15 s and 35 s. The second card streams its weights from RAM and lets go of them when ComfyUI drops the model, so video
  fits after an image in the same instance.
- `ltx_split2.py` (off unless `LTX_SPLIT_DEVICE=cuda:1`): every LTX-2.5 model call computed on two cards at once, split
  by video frames; the second card (which holds Gemma and the VAEs and idles during sampling) takes the second half
  and streams its own block weights. Only K and V cross over, at the self- and video->audio attention, through pinned
  host memory. Split queries give `torch.equal` rows in GPU-Tuning's GEMM and attention, so the output is identical.
  The helper holds only weak references to the model (its pinned copies go with it): with strong ones an unloaded
  LTX model kept its 16 GB of DisTorch2 blocks on cuda:0, so LTX -> SeedVR2 -> LTX ran out of memory.
  fp16 LTX files only. Both cards should be on x16: on x8 the K/V exchange limits it.
- Both split nodes take a list since 2026-12-31 (`LTX_SPLIT_DEVICE=cuda:0,cuda:2,cuda:3`): every listed card computes a
  part, and `LTX_SPLIT_KEEP_GB=8,16,0` lets each keep that much of the weights between steps. Each makes room on its
  cards before a step. **With more than two cards set `DEBUG_HIP_DYNAMIC_QUEUES=0`**: HIP (ROCm 10.1, and `develop` on
  2026-12-31) takes hardware queues from idle streams once a card has more than four, also from the internal stream for
  card-to-card copies, which never gets one back; the next such copy segfaults in libamdhip64 (2 of 2 runs, none in
  three runs with it). Also set `GPU_ENABLE_COOP_GROUPS=0`, and `HSA_USERPTR_FOR_PAGED_MEM=0`: otherwise Linux can move
  the pinned RAM, and the driver stops the cards meanwhile.
- `lib/mi50_fast_load.py` with patches 14 and 15: 16-bit models go from their file to the card with 8 threads instead of
  through a one-thread copy in RAM. `MI50_FAST_LOAD_POOL_GB=54` reserves the pinned RAM at the start (default 0: when
  needed); `MI50_FAST_LOAD=0` turns it off.

CI (`.github/workflows/build.yml`, job `comfyui`) builds the image on every change and every Monday, and starts
ComfyUI once on the CPU (`--quick-test-for-ci`), checking that the GPU-Tuning node loads and its kernels exist.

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

## Defaults, and why

ComfyUI's defaults are the slowest paths on gfx906: it sees no bf16, so it computes Qwen-Image 2.1 and LTX in **fp32**, and it
picks **sub_quad** attention, because PyTorch attention is only turned on for newer AMD chips (ComfyUI v0.49.0,
`comfy/model_management.py`, `comfy/supported_models.py`). The image starts with:

| Argument / setting | Why | Effect (theirs or estimated) |
|---|---|---|
| `--disable-dynamic-vram` | ComfyUI 0.34+ fails on gfx906 under ROCm 7.14+ without it (mixa3607's notes) | runs at all |
| `--use-split-cross-attention` | split attention instead of sub_quad | 121 -> 41 ms an attention call at the Qwen-Image shape on an MI50 ([LaoBro](https://github.com/LaoBro/ComfyUI-GPU-Tuning/blob/main/docs/GFX906_EXPERIMENTS.md)); same image |
| no `--fp16-unet`, `COMFY_GPU_TUNE_DIT_FP16=all` | GPU-Tuning's fp16 forward for every DiT | casts activations to fp16 and reruns an overflowing step in fp32, but hooks the Linears back to the model's compute dtype, so a model ComfyUI computes in fp32 (Qwen-Image 2.1, LTX) stays fp32 where the time goes. Measured here: those need `ModelComputeDtype` fp16 in the workflow; Z-Image is fp16 by itself, and `--fp16-unet` changes nothing for it |
| `HIP_FORCE_DEV_KERNARG=1` | kernel arguments in device memory, fewer host round trips per launch | no gain measured for images; reported -17.5% a step for LTX on another ROCm card |
| triton, MIOpen and TunableOp caches under `/data/cache` | kernels compiled once, not per container | first image only |
| `STOPSIGNAL SIGINT` | TunableOp saves its results only on a clean exit, and ComfyUI ignores SIGTERM | keeps a tuning session |
| `--output-directory`, `--input-directory`, `--user-directory` under `/data` | one volume for outputs, inputs and settings; models mount at `/comfyui/models`. Not `--base-directory /data`: ComfyUI would then look for custom nodes there and skip the ones in the image | |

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
| `ModelComputeDtype` fp16 on Qwen-Image 2.1 bf16 | 25 steps at 1024x1024 in 122 s (4.4 s a step), lettering right, no black output | use it; int8 was 72 s |
| Qwen-Image 2.1 bf16, the plain bf16 loader | `manual cast: torch.float32`, like LTX | add `ModelComputeDtype` fp16 |
| LTX-2.5 directly at 1536x1152 (stage 1 at 768x576) | stage 1 6.8 s a step, stage 2 144.7 s a step (4x the 1024x768 step for 2.25x the pixels), 13 min 22 s for the clip | the way to 1536x1152 on these cards |
| SeedVR2 7B from numz/SeedVR2_comfyUI (`seedvr2_ema_7b_fp16`) in ComfyUI's native nodes | `Could not detect model type`: that file is for numz's own node | use Comfy-Org/SeedVR2's `seedvr2_7b_fp16` |
| 1024x768 clip + SeedVR2 7B to 1536x1152, stock VAE | encode of 121 frames still running after 26 min, upscaling never started | stopped; slower than generating 1536x1152 directly even before the patch |
| SeedVR2 7B, 21 frames, stock VAE | encode ~8 min (out of memory, then tiles), upscaling 23 s, decode out of memory after 16 min | the VAE, not the model, is the problem: the patch above |
| SeedVR2 VAE over two cards (multi-GPU node), warm | 54 s against 76 s on one card tiled, bit-identical; decode splits evenly, encode barely | in the image; the gain grows with tile count (4K) |
| Full 121-frame clip, SeedVR2 7B upscale to 1536x1152, VAE over two cards, fp16 compute | 8 min 20 s, every frame black | fp16 overflows in the 7B: the fp32 patch above |
| SeedVR2 7B in fp32, 21 frames at 1536x1152 | 173 s, correct | correct but slow; replaced by the fp16 patch with an fp32 residual stream (108 s, same output) |
| SeedVR2 chunks sampled in parallel on two cards (node above) | 41 frames at 1536x1152: 42 -> 23 s sampling, bit-identical in 6 of 6 seeds | in the image |
| SeedVR2 DiT profiled (torch.profiler, one forward) | GPU-Tuning's fp16 GEMM 79-86% of the time at ~17 TFLOPS, text-token GEMMs (58 rows, rocBLAS) 10% at small sizes, attention 3-4% on GPU-Tuning's HIP kernel with no fallbacks, no CPU gaps | nothing worth changing in attention or windowing |
| SeedVR2 chunk size 9/13/21/33 frames | 512x384: 0.49/0.47/0.45/0.45 s per latent frame; 1536x1152: 21 and 33 the same (3.93 vs 3.96 s). Every chunk size gives a different sample (28-38 dB against 21) | keep 21, or 33 where memory allows: no speed in it |
| Cards 4-7 at the stock 225 W instead of 190 W, only the cap changed | Z-Image 33.7 -> 32.0 s, Qwen-Image bf16 117.5 -> 110.8 s, SeedVR2 DiT 1.45 -> 1.38 s a forward; clock 1380-1450 -> 1490-1530 MHz, cards still at the cap | keeps the output bit for bit; off since 2026-12-30, every card at 190 W |
| TunableOp tuned (41 GEMMs: text-token, modulation and VAE attention shapes; the DiT's own GEMMs run on GPU-Tuning and never reach it) | Qwen-Image 109.5 -> 109.4 s, Z-Image 32.3 -> 32.0 s; with the tuned file Z-Image is no longer deterministic (a rerun differs, 48 dB) | not used. Note: `PYTORCH_TUNABLEOP_FILENAME=/data/cache/tunableop.csv` reads and writes `tunableop0.csv` (device number added) |
| GPU-Tuning's attention at two blocks per CU (Q in registers) | the D=128 kernel already needs 204 VGPRs, one wave per SIMD whatever the LDS; the only tile that fits 128 VGPRs is LDS-bound. Prefetching the next K/V tile: bit-identical but 3-40 % slower | not possible; the grid swap above is what helped |
| Every video-VAE conv3d as one conv2d with the time taps stacked into channels (exact up to fp32 noise on the CPU, 1e-6) | no gain: GPU-Tuning's `vae_t` already runs every multi-frame kernel as conv2d taps, MIOpen's 3D path is no longer hit. 21 frames 1536x1152 warm: 62.7 vs 60.4 s on one card, 44.0 vs 37.7 s on two, within noise; output 74-76 dB | not used. MIOpen's 3D kernels on gfx906 (im2col at 3-11 TFLOPS, naive at 0.2) are what to avoid if `vae_t` is ever off |
| Renaissance's flash attention v7 (Apache-2.0, [Archimedes1618/renaissance](https://github.com/Archimedes1618/renaissance), through the Linux port [stegorg/gfx906-enlightenment-linux](https://github.com/stegorg/gfx906-enlightenment-linux)) in front of GPU-Tuning's attention for unmasked fp16 calls, video models at ~850x480 for 5 s, 225 W, current image on two cards against v7 on two others, same seeds (2026-12-22) | HunyuanVideo 1.5 (50k tokens): 109.8 -> 97.9 s a step (-11 %). Wan 2.2 high-noise expert (33k tokens): 126.2 -> 119.9 s a step (-5 %), then the low-noise expert on the second card failed (`hipModuleLaunchKernel rc=101`: the kernel module is loaded on the first card only). LTX-2.5 stage 1 6.14 -> 5.82 s, stage 2 (7k video + audio tokens) **17.4 -> 49.8 s** a step. Output: worst frame 17.2 dB against the current image, a visibly different clip | not used: small gains on the long sequences, a 3x loss on LTX, a multi-card bug, and the output changes. Its claimed 14 TFLOPS (vs ~9-10 for GPU-Tuning's kernel) does not show up end to end; attention is a smaller share of a step than the token counts suggest |
| LTX-2.5 ~896x512 5 s clip (`bench/comfyui/workflows/ltx-i2v-small.json`) on two cards, test containers, same seeds, each output compared with `bench/comfyui/compare.py` (2026-12-23) | the text projection threads and the DisTorch2 pin nodes above. Cold clip 293-303 -> 173 s, warm with a new prompt 224 -> 136 s, warm same prompt 126 -> 116 s. Output identical in all three. The published image against the one before, same cards: cold 285 -> 196 s (identical clip), warm with new seeds 124 -> 114 s | used |
| Same clip, more of the transformer on the card (DisTorch2 24 / 26 / 27 GB instead of 22) | 24 GB: peak 28.2 GiB, stage 1 5.4 s; 27 GB: peak 31.3 GiB (0.7 GiB left), stage 1 5.3 s, warm 115.9 s. Output identical. With pinning on, 24 GB adds nothing measurable | not used: pinning gives the same, without the memory risk |
| The LTX text projection on the GPU instead of the CPU | 2.8 s instead of 87 s, but the conditioning differs by up to 1.9e-4 and the clip by 16.6 dB | not used: output changes |
| Wan 2.2 and HunyuanVideo 1.5 loaded fully on the card (`GFX906_FULL_LOAD_GB`, gfx906-enlightenment-linux) | Wan: 26.6 GB on the card, 591 s against 541-565 s stock, output different (32 dB, the LoRA is merged in fp32 instead of applied in fp16). Hunyuan: 14:39 against 14:38, identical | not used: both are bound by compute, streaming costs them almost nothing |
| HunyuanVideo 1.5's out-of-memory in the final decode (text encoder left on the VAE card) | `--disable-smart-memory` and `GFX906_VAE_FREE_GB=20` both fix it, at the same speed and with the same clip | the fix if Hunyuan is ever served |
| Raylight 5dd9300 (v1.13.0): two cards computing each LTX-2.5 step together (Ulysses 2, Ray 2.61, xfuser 0.4.5), same ~896x512 clip, cards 6+7, 3 seeds (2026-12-23) | runs after six fixes: `HIP_VISIBLE_DEVICES` instead of `CUDA_VISIBLE_DEVICES`, `NCCL_P2P_DISABLE=1` (RCCL's P2P fails with one card per process; over shared memory all_to_all 3.4 GB/s), GPU-Tuning inside each Ray worker, pinned worker memory, the worker memory estimate divided by 3, and freeing 14 GB per worker before the decode. Warm clip **105 s** (stage 1 4.1 s, stage 2 7.9 s a step: 2.0x on stage 2), against 113 s for one card with pinned blocks and 117 s stock live. Output identical (video and audio). Uses ~131 GB of RAM | not used: 7 % over the pinned single-card setup, for Ray, six patches to Raylight and a third more RAM. Worth another look for longer or bigger clips, where stage 2 dominates |
| LTX-2.5 round 2 (2026-12-24), cards 6+7 and 2+3, warm, same seed compared, new seeds timed: patches 09-12, `resident_small_params`, `ltx_vae_pipeline`, `--async-offload 4`, the fp16 file, DisTorch2 at 16 GB with the video VAE on cuda:0 so Gemma stays on cuda:1 | small clip 112.6 -> 102.4 s, with a new prompt 132.3 -> 112.1 s; full 1024x768 190.5 -> 175.9 s, new prompt 226.8 -> 183.5 s (-19 %). With weight streaming overlapped the compute stream is 98-99 % busy, so a step is GEMM (63 %) and attention. Output identical everywhere | used (the image and the flag; the fp16 file, 16 GB and the VAE device are workflow settings) |
| Same, with the decode over both cards (`ltx_multigpu_vae`) instead of the VAE on cuda:0 | small 96.5 s, but 117.8 s with a new prompt (Gemma is reloaded every time); at 22 GB on cuda:0 it ran out of memory | not used: people write a new prompt per clip |
| `--async-offload 8`; GPU-Tuning GEMM tile sweeps on LTX and image shapes; 8- and 16-byte LDS reads in its inner loop | 8 streams slower than 4; GEMM variants bit-identical but within -1.3 % or slower (latency-bound at 2 waves per SIMD) | not used |
| Z-Image and Qwen-Image round 2 (2026-12-24): `rms_rope_rows`, `memory_estimates` (Z-Image) | Z-Image 31.7 -> 29.0 s, with a new prompt 35.7 -> 29.2 s; Qwen-Image 108.5 -> 106.2 s, 116.3 -> 113.3 s. Identical | used |
| `--fp16-unet` on Qwen-Image 2.1 | 108.5 -> 107.2 s, identical on the test seeds, but GPU-Tuning's fp32 rerun of an overflowing step then starts from fp16-rounded weights | not used: 1 % for a different result in the rare overflow case |
| Attention with 2 waves per SIMD (512 threads, same 128x64 tile and 64 KB LDS, 125 VGPR), written to keep the old kernel's exact FMA contraction (2026-12-25) | bit-identical on 16 shapes (LTX, Qwen-Image, Z-Image, batch 2, ragged) and end to end (Z-Image, Qwen-Image pixel diff 0). Kernel +2.5-4.6 %; Z-Image 32.25 -> 32.2 s, Qwen-Image 106.8 -> 106.2 s | not used: under 1 % a picture, and exactness depends on copying where the compiler fused the old kernel's multiply-adds, to recheck on every hipcc change. Attention here is bound by LDS reads (one b128 read costs 8 clocks a wave), not by waves |
| Software-pipelined fp16 GEMM: next tile's LDS store and global loads moved into the k-loop, ping-pong LDS, LDS-only barrier (2026-12-25) | all variants bit-identical, all 1.5-5 % slower: ping-pong needs 145-256 VGPR (1 block per CU or spills), the mid-tile variant fits at 125 VGPR but the compiler schedules the inner loop worse. A pure dot2 loop issues at 12.3-12.7 TMAC/s at 8 waves per CU; GPU-Tuning's GEMM reaches 8.75-9.05 (72 %). Ablation: ~12 % of its time is global loads and the barrier | not used. The rest would need hand-written ISA or a 3-stage pipeline with BK=16: days, uncertain |
| LTX-2.5 round 3 (2026-12-25), cards 6+7, 225 W: `ltx_text_projection_gpu`, `ltx_audio_decode_async`, `ltx_split2` | small clip 108.0 -> 79.4 s, new prompt 113.9 -> 82.2 s (-28 %); full 1024x768 123.1 s, new prompt 124.9 s against 175.9 / 183.5 s (-30 %). Stock now runs out of memory in the full-size video decode on cuda:0 (3.75 GiB, fragmented); with the split it does not. Peak host RAM the same (~113 GB). Video and audio identical | used |
| Qwen-Image new prompt (2026-12-25): ~116 s against ~107 s for the same prompt with a new seed | ~7.5 s of the gap is the text encoder (6.86 GB) moved off the card and back at 3-4 GB/s, plus a NaN fill of its load buffers | `pinned_offload` and the fill fix |
| `pinned_offload` + no NaN fill, cards 4/5 swapped, 3 new prompts per arm | Qwen-Image new prompt 114.3 -> 109.4 s (-4.2 %); LTX small, new prompts 138.1/129.4 -> 131.8/126.5 s; SeedVR2 after LTX unchanged. Identical (12 comparisons) | used |
| HBM clock forced to 800 MHz at 225 W, to give the core clock headroom; `HSA_ENABLE_INTERRUPT=0`; Qwen's negative at cfg 1 from `ConditioningZeroOut` | +10 MHz core, Qwen 0.6-1 % slower; no change; identical but -0.3-0.5 s | not used |
| LTX round 3, tried: PR18581 tile feathering, `HSA_ENABLE_INTERRUPT=0`, GPU-side event waits in the split's K/V exchange | the PR's `addcmul_` fuses the multiply-add (~20 % of blended values differ by up to 1.8e-7); an exact per-tile-shape mask cache blends 281 -> 50 ms a tile but `ltx_vae_pipeline` already hides the blend (79.4 vs 81.2 s). The other two: no change | not used. The split gives 1.3-1.7x, not 2x: stage 1 is bound by host memory bandwidth (~63 GB of streamed blocks a step at 22-26 GiB/s, no peer access between the cards), stage 2 by the K/V syncs |
| Image round 3 (2026-12-25), profile per step at 768x768 | Z-Image: GEMM 83.5 %, attention 13.1 %, everything else 3.4 %, no CPU gaps. Qwen-Image: GEMM 82.7 %, attention 10.8 %, bf16 -> fp16 weight casts 4.6 % | the casts were the only sizeable non-kernel item: `fast_weight_cast` |
| fp16 GEMM: tail wave on smaller tiles, hipcc scheduler options, XOR-swizzled LDS rows | all bit-identical, none faster than -1.1 % on one shape, most slower | not used: bank conflicts and scheduling are not what limits it |
| fp16 GEMM with x in SGPRs (patch 13, 2026-12-30), one MI50 at 190 W, M 4096, N 10240, K 3840; rows x columns a wave | stock 8.56 TMAC/s. 16x64: 8.6-9.3, 32x64: 8.6-9.0, 16x128: 9.3-10.2, 16x256: 9.9-10.3, 32x128: 9.0-10.4 by waves a group (1x2 best). Without x loads 10.7, without w loads 9.8, without both 12.6. Repacking row blocks first cost 13.5 ms on Qwen-Image's 24576x4096 weight (one memory channel), column tiles first 0.55 ms | used: 32x128, two waves a group |
| `image_split2` in the instance that also makes video (2026-12-30) | LTX after a Qwen-Image picture ran out of memory: the helper kept the unloaded model's 13 GB on the card. With weak references Qwen, LTX, Z-Image, LTX full size, Qwen, Z-Image, LTX in a row all ran. With patch 13: Z-Image 20.0 s, Qwen-Image 60.1 s on two cards, pixel-identical to one card and the stock kernel | used |
| Four cards per step, fast loading (2026-12-31), 190 W, cards 4-7 (`bench/comfyui/workflows/ltx-i2v-4cards.json` shows the card layout), measured in the live instance, against two cards a step in the same layout | Z-Image 1024x1024, loaded: 19-21 -> 13-15 s, right after a clip 23-25 -> 15 s. Clip after an image 110 -> 86 s (large step 16 -> 9.5 s; the small first stage gains nothing from four cards), first clip after a start 205 -> 151 s. First image after a start without a warm-up, in a test container: 46 -> 29-31 s. Six reference images, three clips and two images compared: identical | used |
| Qwen-Image 2.1 on four cards (2026-12-31), 190 W, 1024x1024, 25 steps: patches 16 and 17, the first step split too (`IMAGE_SPLIT_FIRST`), patch 13's column groups dispatched four per row block | same prompt 39.7 -> 35.3 s, new prompt 53.0 -> 37.1 s. The split first step alone gives 2.2-3.3 s. Seven pictures of 25 steps compared: identical | used |
| Every other picture 0.17 s a step slower on four cards (2026-12-31) | the calculation took the same time, the swap 330 or 500 ms a step. HIP 10.1 gives a stream one of the card's two copy engines, for both directions, and hands them all out again after a device synchronize, in turns once there are more streams than engines (`AMD_LOG_LEVEL=4 AMD_LOG_MASK=256` shows it). The helpers had three: default, weights, compute with the swap. In every other picture the swap queued behind 13 GB of weights. With the weights on the default stream every picture takes 1.35 s a step, identical. In `ltx_split2` the step's inputs go through the weights' stream instead: large step 8.9 s, where it was 9.7 s in some clips | used |
| LTX-2.5 clips and Qwen-Image pictures in turn (2026-12-31), live, four cards, against the morning's version | patch 16 takes the large step from 9.8 to 8.9 s. Two things ate that at first: `ltx_split2` freed exactly the room it needed, was short again at the next step and paid 0.6 s each time (now 2 GB more at once), and `distorch_pin` pinned idle text encoders after every switch, 2-5 s (now only the model that samples). First clip after a start 151 -> 135 s, clip after a clip or a picture 85-87 s (86), Qwen-Image right after a clip 35 s with a known prompt, 41 s with a new one. Three clips and two pictures compared: identical | used |
| Dispatch order of patch 13: four column groups of one row block next to each other (2026-12-31) | L2 misses of the GEMM halve, 0.6-2.8 % less time from 2304 rows, nothing at 1024; bitwise equal on 12 shapes. Padding the last group to four cost 7 % | used |
| What limits patch 13's kernel (2026-12-31, counters, 190 W) | 96 % of the issue slots filled at 1.42 GHz; without any loads 11.8 against 10.6 TMAC/s, so moving x and w costs ~11 %. 48 rows a wave +1 to +2 % on one shape and slower on others, three or four columns, w through LDS or through L1, dwordx8 loads, other operand banks: no gain or slower | power-bound |
| Qwen-Image weights kept on the helper cards instead of streamed at every step (2026-12-31) | 1.40-1.55 against 1.39-1.40 s a step, 13 GB more per card | not used |
| K and V repacked contiguously for the stock attention kernel (2026-12-31) | 24.5 against 24.3 ms | not used |
| Zero or duplicate rows and columns in Qwen-Image 2.1's weights (2026-12-31) | none, also after bf16 -> fp16 (`gate_up` and `modulation` not checked for duplicates) | nothing to skip |
| HBM at 800 instead of 1000 MHz at the same 190 W, for patch 13's kernel | 10.07 against 10.15-10.22 TMAC/s | no gain |
| Patch 13 with more columns a wave (2026-12-30), same shape and card | 32x128 10.4 TMAC/s, 32x192 10.3-10.4, 32x256 9.3 | no gain |
| One step after patch 13, 1024x1024, one card (torch profiler, 2026-12-30) | Z-Image 3.14 s: GEMM 72 %, attention 23 %, repacking 1.6 %. Qwen-Image 3.74 s: GEMM 75 %, attention 21 %, repacking 1.6 %, bf16 to fp16 1 %. The card is busy the whole step | attention is next |
| `bench/comfyui/quality.py`, stock kernel on one card against patch 13 on two (2026-12-30) | ten of ten images identical, 768x768; 223 -> 151 s for the set, model loads included | in use |
| LTX-2.5 full size at 190 W in the live instance, patch 13 and both splits (2026-12-30) | `ltx-i2v-fast.json` (fp16 file, 16 GB on cuda:0) after a Qwen-Image picture: runs; model loaded 117 s. `ltx-i2v.json` (bf16 file, 22 GB on cuda:0) after Qwen-Image runs out of memory, on the image before patch 13 (`859a442`) as well, and is not split over two cards | use the `-fast` workflows |
| SeedVR2 DiT fully resident (`MEM_ESTIMATES=1 MEM_EST_VAE=0`) | sampling 22.5 -> 22.1 s, decode on the same card 23-26 s | not used |
| Few-step LoRAs for Qwen-Image 2.1 bf16 (fp16 compute, GPU-Tuning), 1024x1024, warm, 3 prompts, seed 42, card 4 (2026-12-25): lightx2v Lightning v1 4-step (rank 16), lightx2v Lightning v2-RL 4-step LoRA (rank 64), Comfy-Org's official Turbo LoRA (8 steps), Pruna P-Q v0.2 (6), Viggle turbo v0.3 r128 (6) | 25 steps 104-106 s; v1 18.2-18.6 s, v2-RL 18-20 s, P-Q and Viggle 26-28 s, Turbo 35-36 s. All give clean images; by eye v1 gets the lettering best (v2-RL garbled small text) but moves the composition more. v1's schedule is KSampler euler/simple at 4 steps with ComfyUI's Qwen-Image 2.1 shift (0.69). Edit with a reference: 26 s against 130 s. Loading the LoRA after a 25-step image ~5 s, back ~0 s; the 25-step output after LoRA runs is bit-identical to a fresh load | v1 as a separate fast option (`bench/comfyui/workflows/qwen-image-lightning.json`); it changes the image, so never the default |
| Two-card image steps (`nodes/image_split2.py`): rows split over the model's card and a streaming helper card, K/V halves swapped through pinned host memory, as `ltx_split2` (Qwen-Image 2.1 on 4 with 5 as helper, Z-Image on 5 with 4), 1024x1024, warm (2026-12-25) | Qwen-Image 25 steps 105.8 -> 65.9 s, 8 steps 35.2 -> 23.2 s, edit 8 steps 46.0 -> 31.9 s, Lightning 4 steps 18.4 -> 13.6 s; Z-Image 8 steps 28.7 -> 18.3 s (768: 15.7 -> 10.3 s). Max pixel diff 0 for all, incl. after a LoRA run. The first Qwen step (fills the prefix cache) stays on one card. Helper: 2-3 GB on its card per step (handed back after each), 13 / 10 GB pinned host per instance. Needs `GPU_ENABLE_COOP_GROUPS=0`: with two processes per card each keeps a GWS queue, KFD oversubscribes and both run ~3x slower even idle. When the other card is busy (flock per card) a step runs on one card at full single-card speed | ready; needs both cards visible to both instances (Ansible) |

## Measured

Images, warm, 1024x1024, 190 W, bf16 files computed in fp16, with patch 13 (2026-12-30; four cards 2026-12-31):

| Model | Steps | One card | Two cards (`image_split2`) | Four cards | Before patch 13, one card |
|---|---|---|---|---|---|
| Z-Image Turbo | 8 | 29.5 s | 20.0 s | **13-15 s** | 33.1 s |
| Qwen-Image 2.1 | 25 | 97.1 s | 60.1 s | **35 s** (new prompt 37 s; patches 16, 17) | 112.1 s |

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

## Which model

One model per card, so nothing swaps: an image model with its text encoder fits one 32 GB card in 16-bit, a 22B video
model does not and streams the rest of its weights from RAM.

- **Z-Image Turbo** (Apache 2.0, 8 steps): the fast default, 20 s an image in 16-bit on two cards.
- **Qwen-Image 2.1** (7B, Qwen3-VL 8B text encoder, 14 + 17.5 GB in bf16): editing, and long text in an image.
- **LTX-2.5 22B distilled** (42 GB in bf16, Gemma 12B text encoder): image-to-video with sound.
- **SeedVR2 7B** (fp16, Comfy-Org's file): video upscaling; needs the VAE patch, use the multi-GPU VAE nodes.

For clips: the start frame from the image model at the final size, drafts at 1024x768 to settle prompt and motion,
the final at about 1080p natively (1536x1152: both stages need sizes divisible by 32), and SeedVR2 only for 4K.

### Other video models, measured (2026-12-22)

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

- Fused Z-Image kernels: built and measured (above), off because the output differs slightly.
- LTX after SeedVR2 reloads every model from disk (~234 s, like a cold start): ComfyUI's RAM cache drops the inactive
  workflow's models. `--cache-ram 10 32` keeps them (160-172 s) but slows SeedVR2 after LTX (47 s) and takes much more
  host RAM, so it is not on.
- SeedVR2 7B on a whole 121-frame clip with the chunk and VAE nodes over two cards, and 4K.
- Some LTX-2.5 runs in test containers took 280-291 s warm (stage 2 43 s a step, cards at ~60 W) where the same
  workflow normally takes 117-126 s. It happened with the MultiGPU loaders putting the text encoder and VAE on cuda:1
  while the box was swapping; the cause is not found. Check `vmstat` and the card power before trusting a slow baseline.
