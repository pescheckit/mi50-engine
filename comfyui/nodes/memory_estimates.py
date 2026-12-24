"""memory_estimates: ComfyUI's memory estimates on gfx906 are far above what the image models use, so a card that holds
every model of a workflow (Z-Image: text encoder 7.7 + DiT 11.7 + VAE 0.3 GB on 32 GB) still unloads part of the DiT
for every VAE decode and part of the text encoder for every DiT load, and copies them back on the next image (D2H and
H2D at ~3 GB/s, 2-4 s an image). Two estimates are corrected; what runs is unchanged, so the image is the same:
- VAE (AutoencoderKL-type, e.g. Flux/Z-Image "ae"): ComfyUI multiplies its estimate by 2.73 on every AMD card
  (24.9 GB for one 1024x1024 fp32 decode, which needs < 4 GB here). MEM_EST_VAE=1 replaces that factor with
  MEM_EST_VAE_RATIO (default 1.5), for images up to MEM_EST_VAE_MAX_MP megapixels (default 1.05, i.e. 1024x1024 and
  the same area in other aspect ratios); larger images keep ComfyUI's estimate. Reason: the first decode at a size
  that has no MIOpen find-db entry yet takes nearly the whole card (1536x1536: +25.4 GB, against +10.55 GB once the
  entry exists), so with the models kept resident it ran out and fell back to tiles (44 dB vs the untiled image) with
  factor 1.0 and 1.5 alike. A cold 1024x1024 decode needed +5 GB and fit.
- DiT: without flash/xformers ComfyUI assumes attention materializes the score matrix (area x 0.15 MB x factor, 13.4 GB
  for Z-Image at 1024x1024 with CFG batch 2). GPU-Tuning's HIP attention is a flash-style kernel, so MEM_EST_DIT=1
  uses ComfyUI's own flash-attention formula (area x dtype x 0.01 MB x factor) times MEM_EST_DIT_MARGIN (default 1).
Off unless MEM_ESTIMATES=1. Use it where every model of the workflow fits on the card with room for the real peak
(comfyui-turbo, Z-Image: 19.4 GB of weights). NOT on comfyui-qwen: Qwen-Image 2.1's TE (16.7 GB) and DiT (13.6 GB)
leave ~1.4 GB, and ComfyUI's oversized DiT estimate is what pushes 6.4 GB of the TE out before the VAE decode. With
realistic estimates the TE stays, the decode (+2.35 GB; its own estimate is 1.9 GB) runs out of memory and falls back
to tiles, which changes the image; scaling the Qwen VAE estimate x1.5 did not prevent it (fragmentation). The
streaming video models were not tested with it.
Measured on an MI50 (32 GB), 1024x1024, real peaks over the resident weights: Z-Image sampling +0.47 GB, its VAE
decode +2.53 GB, TE +0.14 GB; Qwen-Image 2.1 sampling +0.60 GB, VAE +2.35 GB, TE +0.23 GB."""
import logging
import math
import os
NODE_CLASS_MAPPINGS = {}


def on(name, default="1"):
    return os.environ.get("MEM_ESTIMATES", "0") == "1" and os.environ.get(name, default) == "1"


def install_vae():
    import comfy.sd
    import comfy.model_management as mm
    orig_init = comfy.sd.VAE.__init__

    keep = float(os.environ.get("MEM_EST_VAE_RATIO", "1.5"))
    max_px = float(os.environ.get("MEM_EST_VAE_MAX_MP", "1.05")) * 1e6

    def unratio(fn, px_per_cell):
        code = getattr(fn, "__code__", None)
        if code is None or "VAE_KL_MEM_RATIO" not in code.co_freevars or not fn.__closure__:
            return fn
        ratio = fn.__closure__[code.co_freevars.index("VAE_KL_MEM_RATIO")].cell_contents
        if ratio == 1.0 or keep >= ratio:
            return fn
        def est(shape, dtype, _fn=fn, _s=keep / ratio):
            # the same shape[2] * shape[3] the default lambdas use: latent cells (decode, x64 pixels) or pixels (encode)
            if shape[2] * shape[3] * px_per_cell > max_px:
                return _fn(shape, dtype)
            return _fn(shape, dtype) * _s
        return est

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        if mm.is_amd():
            for attr, px in (("memory_used_decode", 64), ("memory_used_encode", 1)):
                f = getattr(self, attr, None)
                g = unratio(f, px)
                if g is not f:
                    setattr(self, attr, g)
                    logging.info("memory_estimates: %s with factor %s instead of 2.73 up to %.2f MP", attr, keep, max_px / 1e6)

    comfy.sd.VAE.__init__ = __init__


def install_dit():
    import comfy.model_base
    import comfy.model_management as mm
    margin = float(os.environ.get("MEM_EST_DIT_MARGIN", "1"))
    orig = comfy.model_base.BaseModel.memory_required

    def memory_required(self, input_shape, cond_shapes={}):
        if mm.xformers_enabled() or mm.pytorch_attention_flash_attention() or not hip_attention_on():
            return orig(self, input_shape, cond_shapes)
        # the same shape bookkeeping as BaseModel.memory_required, the flash branch of its formula
        input_shapes = [input_shape]
        for c in self.memory_usage_factor_conds:
            shape = cond_shapes.get(c, None)
            if shape is not None:
                if c in self.memory_usage_shape_process:
                    shape = [self.memory_usage_shape_process[c](s) for s in shape]
                if len(shape) > 0:
                    input_shapes += shape
        area = sum(s[0] * math.prod(s[2:]) for s in input_shapes)
        flash = area * mm.dtype_size(self.get_dtype_inference()) * 0.01 * self.memory_usage_factor * 1024 * 1024
        return flash * margin

    # subclasses that add to the base estimate (e.g. Qwen-Image 2.1's prefix cache) call super(), so they keep their part
    comfy.model_base.BaseModel.memory_required = memory_required


def hip_attention_on():
    """GPU-Tuning installed its HIP attention (checked per call: it is installed after the custom nodes load)."""
    import sys
    for name, mod in list(sys.modules.items()):
        st = getattr(mod, "_state", None) if name.endswith("gpu_tuning") else None
        if isinstance(st, dict) and "attention" in st:
            return bool(st["attention"])
    return False


if on("MEM_EST_VAE"):
    install_vae()
if on("MEM_EST_DIT"):
    install_dit()
if on("MEM_EST_VAE") or on("MEM_EST_DIT"):
    logging.info("memory_estimates: vae=%s dit=%s", on("MEM_EST_VAE"), on("MEM_EST_DIT"))
