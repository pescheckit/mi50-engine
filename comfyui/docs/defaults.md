# ComfyUI's settings in this image, and why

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
rocBLAS. Everything tried since is in [the log](log.md).
