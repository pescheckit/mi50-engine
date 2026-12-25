"""SiLU gate in one pass, bit for bit what PyTorch computes.

Qwen-Image 2.1's SwiGLU (comfy.ops "swiglu": silu(gate).mul_(up) on the two halves of the gate_up GEMM) and
Z-Image's FeedForward (nan_to_num(silu(w1 x) * w3 x)) run two or three fp16 elementwise kernels over the
[tokens, 10240-12288] hidden tensor. This does it in one Triton kernel with the same rounding steps: SiLU in fp32 as
x / (1 + exp(-x)) with the same exp (ocml, what PyTorch's HIP kernel calls), rounded to fp16; the product of two fp16
values in fp32 (exact), rounded to fp16; Z-Image's nan_to_num on that. Checked on gfx906: SiLU equal to
F.silu for all 65536 fp16 inputs, products and clamping equal on random and overflowing tensors.
~0.4 % of a step on both models. FUSED_SILU_GATE=0 disables.
"""
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}

if os.environ.get("FUSED_SILU_GATE", "1") != "0":
    try:
        import triton
        import triton.language as tl
        from triton.language.extra.hip import libdevice

        @triton.jit
        def _silu_gate(a_ptr, b_ptr, o_ptr, H, sa, sb, CLAMP: tl.constexpr, BLOCK: tl.constexpr):
            # column blocks of one row are neighbours in launch order: ~2x faster than row-major on gfx906
            row = tl.program_id(1).to(tl.int64)
            col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = col < H
            a = tl.load(a_ptr + row * sa + col, mask=m).to(tl.float32)
            b = tl.load(b_ptr + row * sb + col, mask=m).to(tl.float32)
            s = (a / (1.0 + libdevice.exp(-a))).to(tl.float16).to(tl.float32)
            y = (s * b).to(tl.float16)
            if CLAMP:
                y = tl.where(y != y, 0.0, y)
                y = tl.minimum(tl.maximum(y, -65504.0), 65504.0).to(tl.float16)
            tl.store(o_ptr + row * H + col, y, mask=m)

        def _rows(t, H):
            """(rows, row stride) when t is a stack of contiguous rows of length H, else None."""
            if t.stride(-1) != 1:
                return None
            lead = t.shape[:-1]
            rows = 1
            for d in lead:
                rows *= d
            # the leading dims must collapse onto one stride
            st = t.stride(-2) if t.dim() >= 2 else H
            exp = st
            for i in range(t.dim() - 2, -1, -1):
                if t.shape[i] != 1 and t.stride(i) != exp:
                    return None
                exp *= t.shape[i]
            return rows, st

        def silu_gate(a, b, clamp):
            if not (a.is_cuda and a.dtype is torch.float16 and b.dtype is torch.float16 and a.shape == b.shape
                    and a.device == b.device and not (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))):
                return None
            H = a.shape[-1]
            ra, rb = _rows(a, H), _rows(b, H)
            if ra is None or rb is None or ra[0] != rb[0] or ra[0] * H < 65536:
                return None
            out = torch.empty(a.shape, dtype=torch.float16, device=a.device)
            BLOCK = 1024 if H >= 1024 else triton.next_power_of_2(H)
            with torch.cuda.device(a.device):   # Triton launches on the current device; multi-GPU nodes use threads
                _silu_gate[(triton.cdiv(H, BLOCK), ra[0])](a, b, out, H, ra[1], rb[1], CLAMP=clamp, BLOCK=BLOCK,
                                                           num_warps=4)
            return out

        import comfy.ops
        _swiglu_orig = comfy.ops.INPUT_ACT_EAGER["swiglu"]

        def _swiglu(x):
            gate, up = x.chunk(2, dim=-1)
            out = silu_gate(gate, up, False)
            return _swiglu_orig(x) if out is None else out

        comfy.ops.INPUT_ACT_EAGER["swiglu"] = _swiglu

        import comfy.ldm.lumina.model as lumina
        _ff_orig = lumina.FeedForward._forward_silu_gating

        def _forward_silu_gating(self, x1, x3):
            out = silu_gate(x1, x3, True)
            return _ff_orig(self, x1, x3) if out is None else out

        lumina.FeedForward._forward_silu_gating = _forward_silu_gating
        logging.info("fused_silu_gate: Qwen-Image SwiGLU and Z-Image SiLU gate in one kernel")
    except Exception as e:
        logging.warning("fused_silu_gate: not active (%s)", e)
