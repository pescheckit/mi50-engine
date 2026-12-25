"""Exact bf16 -> fp16 weight casts at memory speed.

A bf16 model computed in fp16 (Qwen-Image 2.1 with ModelComputeDtype fp16) casts every Linear weight to fp16 on
every call, in comfy.ops.cast_bias_weight. PyTorch runs that dtype-converting copy on its non-vectorized
elementwise kernel at ~300 GB/s: 105 ms of a 2.3 s Qwen-Image step at 768x768 (4.6 %), ~2.5 % at 1024x1024.
This runs the same conversion (bf16 -> fp32 -> fp16, round to nearest even) in a Triton kernel at ~820 GB/s.
Checked on gfx906 against torch for all 65536 bf16 bit patterns, NaN payloads included: bitwise equal.

Only the plain case is taken: weight already on the compute device, bf16 -> fp16, contiguous, no weight
functions (LoRA etc.), no dynamic-VRAM backing. Everything else goes to ComfyUI's own cast_bias_weight.
FAST_WEIGHT_CAST=0 disables.
"""
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}

if os.environ.get("FAST_WEIGHT_CAST", "1") != "0":
    try:
        import triton
        import triton.language as tl
        import comfy.ops

        @triton.jit
        def _bf16_to_f16(src, dst, n, BLOCK: tl.constexpr):
            off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = off < n
            tl.store(dst + off, tl.load(src + off, mask=m).to(tl.float32).to(tl.float16), mask=m)

        def bf16_to_f16(x):
            out = torch.empty(x.shape, dtype=torch.float16, device=x.device)
            n = x.numel()
            with torch.cuda.device(x.device):   # Triton launches on the current device; multi-GPU nodes use threads
                _bf16_to_f16[(triton.cdiv(n, 2048),)](x, out, n, BLOCK=2048, num_warps=8)
            return out

        _orig = comfy.ops.cast_bias_weight

        def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None, offloadable=False,
                             compute_dtype=None, want_requant=False):
            w = getattr(s, "weight", None)
            if input is not None:
                d = input.dtype if dtype is None else dtype
                dev = input.device if device is None else device
                bd = d if bias_dtype is None else bias_dtype
            else:
                d, dev, bd = dtype, device, bias_dtype
            b = getattr(s, "bias", None)
            if (d is torch.float16 and type(w) in (torch.nn.Parameter, torch.Tensor) and w.dtype is torch.bfloat16
                    and w.is_cuda and w.device == dev and w.is_contiguous() and w.numel() >= 65536
                    and not hasattr(s, "_v") and not s.weight_function
                    and getattr(s, "weight_lowvram_function", None) is None
                    and (b is None or (type(b) in (torch.nn.Parameter, torch.Tensor) and b.device == dev))):
                weight = bf16_to_f16(w)
                bias = None
                if b is not None:
                    bias = b.to(dtype=bd)
                    for f in s.bias_function:
                        bias = f(bias)
                return (weight, bias, (None, w, b)) if offloadable else (weight, bias)
            return _orig(s, input, dtype, device, bias_dtype, offloadable, compute_dtype, want_requant)

        comfy.ops.cast_bias_weight = cast_bias_weight
        logging.info("fast_weight_cast: bf16 -> fp16 weight casts on Triton")
    except Exception as e:  # never block startup
        logging.warning("fast_weight_cast: not active (%s)", e)
