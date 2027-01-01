# Our patches and nodes for ComfyUI

What each one fixes or speeds up. Overview: [README](../README.md).

## The two node packs we build on

- [ComfyUI-GPU-Tuning](https://github.com/LaoBro/ComfyUI-GPU-Tuning) (MIT), measured runtime patches for gfx906:
  its own HIP attention, fp16 GEMM and int8 kernels (compiled here for this image's HIP), int8 linears through
  triton, fp16 guards and a faster VAE. Its author measured Qwen-Image 2.1 int8 at 1024x1024 on an MI50 at
  19.73 -> 3.55 s a step with the node on. The node was measured on PyTorch 2.15 + triton 3.9, which is why this
  image uses ttdxq's stack: mixa3607's gfx906 PyTorch has no triton, and without it the int8 path fails on this card
  (`torch._int_mm` throws on gfx906). That smaller build stays as [Dockerfile.mixa](../Dockerfile.mixa).
- [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) (GPL-3.0, archived upstream on 2026-09-30, pinned
  at its last commit): each loader picks its card, so with two cards visible the text encoder sits on one and the
  image or video model on the other. Its plain loaders (`CLIPLoaderMultiGPU`, `VAELoaderMultiGPU`) work; its DisTorch2
  loaders do not on ComfyUI v0.49 (see [the log](log.md)). It also replaces ComfyUI's global model loader, which broke every
  model larger than its card until our patch 03.

## Patches

The patches make the pinned pieces work together on v0.49 or faster. Each is one file in [patches/](../patches/), with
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
| `16` GPU-Tuning fp16 attention: a second kernel for head dim 128, 1024 rows and 512 keys and up, k and v in SGPRs, four waves share 128 rows and a 64-key tile | the stock kernel fills 55 % of its issue slots (counters), waiting for LDS. 4096 rows x 4160 keys x 32 heads 24.1 -> 17.9 ms, 1024 rows 6.5 -> 4.9 ms, bitwise equal on 14 shapes ([attn_equal.py](../../bench/comfyui/attn_equal.py)); Qwen-Image on one card, 8 steps 32.0 -> 30.4 s, 25 steps 97.1 -> 93.5 s. `ATTN_SG=0` goes back |
| `17` `partially_unload` does not pin weights that live in their file; loads read with 8 threads through 512 MB | Qwen-Image's text encoder and transformer swap places at every new prompt; pinning 13-17 GB on the way out cost 1.3-5 s, and the next load read the file again anyway. New prompt, 8 steps, four cards: 20.3 -> 16.0 s. `MI50_UNLOAD_PIN=1` pins as before |
| `18` entries next to patch 13's GEMM for `nodes/packed_weights.py`: repack a weight once (bf16 converted on the way), and q, k and v in one dispatch | every call converted and repacked the same weights again: about 0.08 s of a 3.2 s Qwen-Image step. Same bits |
| `19` PNGs are written with 8 threads (`lib/mi50_fast_png.py`), `FAST_PNG=0` turns it off | 0.14-0.28 -> 0.07-0.10 s a picture; same pixels and text chunks, files 1-5 % larger |
| `20`, `22` the kernels of `ltx_fused_block.py` and `ltx_vae_fast.py` | see [Nodes](#nodes) |
| `23` our own version of MIOpen's two fp32 Winograd convolutions for `ltx_vae_fast.py` | see [Nodes](#nodes) |
| `24` weights larger than the 512 MB read ring of patch 14 go through it in pieces, `MI50_BIG_WEIGHTS=0` turns it off | they went to the card straight from the mmap at 1 GB/s: LTX-2.5's text encoder (24 GB) 4.8-5.7 -> 1.7-1.8 s |
| `25` a kernel for `ltx_text_projection_gpu.py` from 48 tokens up, `LTX_TE_HIP=0` turns it off | same sums in the same order: a prompt of 713 tokens 3.6 -> 2.9 s |
| `26` a weight that a LoRA changed gets its link to the model file back afterwards | before, 128 of Qwen-Image's 192 block weights stayed unpacked after one picture with a LoRA, until the model was loaded again, and the fused block stayed off. Same pixels (6 of 6) |
| `21` SaveVideo converts its frames on a thread of their own while x264 encodes the ones before them, `MI50_SAVE_THREAD=0` turns it off | 121 frames at 1024x768: 1.9 -> 1.5 s; the mp4 is byte for byte the same |

## Nodes

Our own custom nodes, one file each in [nodes/](../nodes/):

- `fused_block.py` (2027-01-01): a Qwen-Image 2.1 block without the 15 small kernels between the GEMMs and the attention
  (LayerNorm, QK norm and rope, gated residual, SiLU gate): each is part of its neighbour, which writes the layout the next one
  reads. Same arithmetic, same roundings, same pixels. Used when the block's six weights are packed and nothing hooks into it;
  a picture with a LoRA, hook or merge takes ComfyUI's own code. Off when a picture is split
  over cards (`FUSED_BLOCK=0` turns it off). Compare pixels again after a compiler, triton or comfy-kitchen update.
- `packed_weights.py`: Qwen-Image 2.1's weights stay on the card in the layout patch 13 reads, and q, k and v share one
  dispatch (`PACKED_WEIGHTS=0`, `FUSED_QKV=0`; both are off when a picture is split over cards). Any bf16 weight is converted
  while it is repacked (`PACK_CONVERT=0`).
- `qwen_te_stay.py`: Qwen-Image's text encoder, model and VAE stay on one 32 GB card together, so a new prompt moves nothing
  (`QWEN_TE_STAY=0`). A decode that runs out of memory is repeated without the text encoder.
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
- `qwen_edit_encode.py`: `TextEncodeQwenImage21` encodes the negative prompt too, with a second pass of the vision
  tower and the language model over the photo, and at cfg 1 the sampler never reads it. Here it is encoded only when
  something reads it. The vision features and VAE latents of the last 4 photos are remembered (`QWEN_EDIT_MEMO`), so
  another prompt for the same photo skips both. An edit on one card, 6 steps: 38.5 -> 34.9 and 38.7 -> 35.2 s, both
  pictures identical. `QWEN_EDIT_ENCODE=0` disables.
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
- `ltx_fused_block.py` with patch `20`: a whole LTX-2.5 video block without sound on patches 13 and 16's kernels, without most
  of the small kernels in between. Same bits. On one MI50 at 190 W, a block with random weights: 431 -> 417 ms at 12288 tokens,
  88.7 -> 84.2 at 3072; with weights streamed from RAM 432.5 -> 417.9 and 92.3 -> 84.8, as it copies them ahead through its own
  buffers. It also leaves out the ada values of the audio-video attentions, which nothing reads without sound: 135 ms a large
  step, 35 a small one. Sound, masks, LoRA and hooks take ComfyUI's code. `LTX_FUSED_BLOCK=0` disables.
- `ltx_vae_fast.py` with patch `22`: LTX-2.5's video decoder in fp32 with everything between the convolutions merged into
  three kernels (`ltx_vae.cu`): PixelNorm with SiLU, the sum of the three time taps with bias and residual, and the pixel
  shuffle, each written straight into the next convolution's input. The convolutions stay MIOpen's. Same bits, in PyTorch's own
  order of adding up, so check it again after a PyTorch upgrade. 121 frames at 1024x768, 18 tiles, one MI50 at 190 W:
  23.0 -> 20.4 s, peak memory 9.3 -> 6.9 GB. `LTX_VAE_FAST=0` disables. `LTX_VAE_WINO=1` (off) takes another Winograd,
  F(4x4,3x3): 13.3-13.9 s, but 0.002 % of the 8-bit values come out 1 higher or lower.
  With patch `23` the convolutions are ours too: MIOpen's F(2x2,3x3) operation by operation, with the transformed frames shared by the
  three time taps and read through SGPRs: 20.4 -> 18.1 s. The first convolution of every shape runs on MIOpen and is compared;
  without the same bits that shape stays there. `LTX_VAE_W32=0` disables.
- `sampler_setup.py`: at cfg 1 the model's preparation of the negative prompt is left out until something reads it, 0.25 s before
  each of LTX-2.5's two samplers. Other cfg values, hooks and cfg_pp samplers take the stock path. `SAMPLER_SETUP=0` disables.
- `ltx_vae_pipeline.py` copies a tile to pinned RAM while the next one decodes (`LTX_VAE_ASYNC_COPY=0` disables).
- `ltx_te_real_rows.py`: LTX-2.5's text encoder (Gemma 4 12B) computes only the prompt's own tokens; it padded every prompt to
  1024 and sent the padding through all layers. Same conditioning on 21 lengths from 3 to 1001 tokens, and the first prompt of
  a process checks two layers against the padded ones: on any different bit it switches itself off. New prompt of 80 tokens
  2.93 -> 1.01 s, 317 tokens 3.36 -> 1.81, 712 tokens 4.33 -> 3.83. `LTX_TE_REAL_ROWS=0` disables. In a whole clip every frame is the same.

CI (`.github/workflows/build.yml`, job `comfyui`) builds the image on every change and every Monday, and starts
ComfyUI once on the CPU (`--quick-test-for-ci`), checking that the GPU-Tuning node loads and its kernels exist.
