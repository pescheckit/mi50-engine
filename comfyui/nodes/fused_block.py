"""A whole Qwen-Image 2.1 block on the kernels of patches 13, 16 and 18, without the small kernels in between. Same bits.

Between the GEMMs and the attention a block ran 15 small kernels (2.9 ms of 96 at 1024x1024, 190 W) that only read a matrix,
change a little and write it back, or move it to the layout of the next kernel. Here each one is part of a neighbour:
- LayerNorm x scale writes the layout patch 13 reads (_norm_pack)
- the QK norm and rope write the layouts patch 16 reads (_rope_pack); the cached prompt's keys and values go straight there
- attention writes its result in patch 13's layout
- to_out and the MLP's down projection add the gated residual to x themselves, and clamp it
- gate_up's two halves of a column are in one wave, which applies the SiLU gate and writes the next GEMM's input: half the
  bytes, once instead of three times
The arithmetic is that of the kernels replaced (comfy-kitchen's adaln and rms_rope, addcmul_, clamp_, fused_silu_gate), with
the same roundings and the same order of additions.
Used for the image rows of a step when all six weights of the block are packed (packed_weights.py) and nothing hooks into the
block; everything else takes ComfyUI's code. FUSED_BLOCK=0 disables it, "block" in /tmp/packed_weights.off for A/B tests.
"""
import ctypes
import logging
import os
import sys

import torch

NODE_CLASS_MAPPINGS = {}
stats = {"fused": 0, "stock": 0}


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _norm_pack(x_ptr, scale_ptr, px_ptr, KSX, d, eps, D: tl.constexpr):
        # comfy-kitchen's _adaln_fwd_kernel for one scale and no shift, its sums in the same order (4 warps, one pass).
        # d is D at run time: divided by a constant, the compiler fuses the other multiplication of the variance into it.
        row = tl.program_id(0)
        cols = tl.arange(0, D)
        x = tl.load(x_ptr + row * D + cols).to(tl.float32)
        sum_acc = tl.zeros([D], dtype=tl.float32)
        sumsq_acc = tl.zeros([D], dtype=tl.float32)
        sum_acc += x
        sumsq_acc += x * x
        mean = tl.sum(sum_acc) / d
        var = tl.sum(sumsq_acc) / d - mean * mean
        rstd = tl.rsqrt(tl.maximum(var, 0.0) + eps)
        sc = tl.load(scale_ptr + cols).to(tl.float32)
        out = ((x - mean) * rstd * (1.0 + sc) + 0.0).to(tl.float16)
        # patch 13's x: [32 rows][8 columns][row][8 columns of the row]
        w = tl.reshape(out.to(tl.int16, bitcast=True).to(tl.int32) & 0xffff, [D // 2, 2])
        w = tl.sum(w << (tl.arange(0, 2) * 16)[None, :], axis=1)
        at = (row // 32).to(tl.int64) * KSX * 32 + (row % 32) * 4
        tl.store(px_ptr + at + tl.arange(0, D // 8)[:, None] * 128 + tl.arange(0, 4)[None, :], tl.reshape(w, [D // 8, 4]))

    @triton.jit
    def _rope_pack(x_ptr, freqs_ptr, scale_ptr, out_ptr, P, TILES, n_heads, stride_freqs_seq, stride_freqs_dim,
                   stride_freqs_rot, stride_freqs_pair, head_dim, epsilon, KEYS: tl.constexpr, ROWS: tl.constexpr):
        # the body of rms_rope_rows.py (8 heads a program, 2 warps), written in patch 16's layouts
        seq = tl.program_id(1)
        offsets = tl.arange(0, 64)
        full = tl.arange(0, 128)
        scale_0 = tl.load(scale_ptr + offsets * 2).to(tl.float32)
        scale_1 = tl.load(scale_ptr + offsets * 2 + 1).to(tl.float32)
        c = tl.arange(0, 16)[:, None]
        j = tl.arange(0, 4)[None, :]
        fb = freqs_ptr + seq * stride_freqs_seq + offsets * stride_freqs_dim
        f00 = tl.load(fb)
        f01 = tl.load(fb + stride_freqs_pair)
        f10 = tl.load(fb + stride_freqs_rot)
        f11 = tl.load(fb + stride_freqs_rot + stride_freqs_pair)
        if KEYS:   # [64-key tile][4 waves of 16 keys][16 x 8 dims][16 keys] 16 bytes
            key = seq + P
            base = ((key // 64) * 1024 + (key % 64) // 16 * 256 + key % 16) * 4
            at = base + c * 64 + j
            head = TILES * 4096
        else:      # [128 rows][16 x 8 dims][128 rows] 16 bytes
            at = ((seq // 128) * 2048 + seq % 128) * 4 + c * 512 + j
            head = TILES * 8192
        for r in tl.static_range(ROWS):
            h = tl.program_id(0) * ROWS + r
            if h < n_heads:
                xb = x_ptr + (seq * n_heads + h) * 128
                xf = tl.load(xb + full).to(tl.float32)
                inv_rms = tl.math.rsqrt(tl.sum(xf * xf, axis=0) / head_dim + epsilon)
                x0 = tl.load(xb + offsets * 2).to(tl.float32)
                x1 = tl.load(xb + offsets * 2 + 1).to(tl.float32)
                x0 = (x0 * inv_rms * scale_0).to(tl.float16).to(tl.float32)
                x1 = (x1 * inv_rms * scale_1).to(tl.float16).to(tl.float32)
                o0 = (f00 * x0 + f01 * x1).to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
                o1 = (f10 * x0 + f11 * x1).to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
                o = (o0 & 0xffff) | (o1 << 16)
                tl.store(out_ptr + h * head + at, tl.reshape(o, [16, 4]))

    return _norm_pack, _rope_pack


def _named(end, attr):
    for name, m in list(sys.modules.items()):
        if name.endswith(end) and hasattr(m, attr):
            return m
    return None


class _Libs:
    def __init__(self):
        self.pw = _named("packed_weights", "pack_model")
        gemm = self.pw._gemm()
        self.attn = _named("kernels.hip.attention", "attention_fwd")
        self.tune = _named("gpu_tuning", "patch_attention")
        if not gemm or self.attn is None or self.attn._load() is None or self.tune is None:
            raise RuntimeError("GPU-Tuning's kernels are not there")
        self.gemm, self.g, self.a = gemm, gemm._LIB, self.attn._LIB
        p, i = ctypes.c_void_p, ctypes.c_int
        self.g.gfx906_f16_gemm_sg_px.argtypes = [p] * 5 + [i] * 4 + [p, i, p]
        self.g.gfx906_f16_ksx.argtypes = [i]
        self.a.gfx906_attn_sg_packed.argtypes = [p] * 5 + [i] * 5 + [ctypes.c_float, p]
        for f in (self.g.gfx906_f16_gemm_sg_px, self.g.gfx906_f16_ksx, self.a.gfx906_attn_sg_packed):
            f.restype = i
        self.norm_pack, self.rope_pack = _kernels()


_libs = None


def _ready(block, x, mod, pe, attn_fn, prefix_len, options):
    """The six packed weights and the cached prompt's keys and values, or None: the stock block."""
    global _libs
    import comfy.model_management as mm
    prefix = getattr(attn_fn, "_mi50_prefix", None)
    if prefix is None or prefix_len or mm.in_training or not (x.is_cuda and x.dtype is torch.float16 and x.dim() == 3 and x.shape[0] == 1
                                                              and x.is_contiguous()) or torch.is_grad_enabled():
        return None
    if _libs is None:
        try:
            _libs = _Libs()
        except Exception as e:
            logging.warning("fused_block: not active (%s)", e)
            _libs = False
    if not _libs:
        return None
    L, attn, mlp, m, k = _libs, block.attn, block.img_mlp, x.shape[1], x.shape[2]
    if "block" not in L.pw.on or "qkv" not in L.pw.on or not getattr(mlp, "fused", False):
        return None
    if options.get("patches", {}).get("attn1_patch") or "optimized_attention_override" in options or "torus" in options:
        return None
    if L.tune._state.get("attn_backend_fn") is not None or L.tune._state.get("attn_kernel") != "hip":
        return None
    if (m < L.gemm.SG_ROWS or m < L.attn.SG_ROWS or m + prefix[0].shape[1] < L.attn.SG_KEYS or k != 4096 or k != attn.heads * 128
            or os.path.exists("/tmp/attn_sg.off") or os.path.exists("/tmp/f16_gemm_sg.off")):
        return None
    if any(t.dtype is not torch.float16 or not t.is_contiguous() or t.shape[0] != 1 or t.shape[1:] != prefix[0].shape[1:] for t in prefix):
        return None
    if tuple(pe.shape) != (1, m, 1, 64, 2, 2) or pe.dtype is not torch.float32 or any(t.numel() != k or t.dtype is not torch.float16 for p in mod[:4] for t in p[1:]):
        return None
    held = [L.pw._held(w) for w in (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0], mlp.gate_up, mlp.out)]
    if any(h is None or h.device != x.device for h in held) or not held[4].gate or held[4].shape[0] != 2 * mlp.out.weight.shape[1]:
        return None
    return held, prefix


def _block(block, x, mod, pe, held, prefix):
    import comfy.ops
    L, st = _libs, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    _, m, k = x.shape
    heads, P, hidden = block.attn.heads, prefix[0].shape[1], held[5].shape[1]
    scale1, gate1, scale2, gate2 = (p[1].reshape(-1).contiguous() for p in mod[:4])
    q_w, k_w, v_w, out_w, gate_w, down_w = (h.pw.data_ptr() for h in held)
    empty = lambda n, dtype=torch.uint8: torch.empty(n, device=x.device, dtype=dtype)
    packed = lambda k: empty(L.g.gfx906_f16_gemm_sg_x_bytes(m, 128, k))
    ksx = L.g.gfx906_f16_ksx(k)

    def norm(scale, eps):
        px = packed(k)
        L.norm_pack[(m,)](x, scale, px.view(torch.int32), ksx, k, eps, D=k)
        return px

    def gemm(px, ws, out, n, k, gate=0, residual=None, clamp=0):
        ws = ws + [None] * (3 - len(ws))
        rc = L.g.gfx906_f16_gemm_sg_px(px.data_ptr(), *ws, out.data_ptr(), m, n, k, gate, None if residual is None else residual.data_ptr(), clamp, st)
        if rc != 0:
            raise RuntimeError(f"fused_block: gemm launch failed ({rc})")

    # attention
    qkv = empty((3, m, heads, 128), torch.float16)
    gemm(norm(scale1, block.img_norm1.eps), [q_w, k_w, v_w], qkv, k, k)
    keys = P + m
    tiles, rows = (keys + 63) // 64, (m + 127) // 128
    tmp = empty(L.a.gfx906_attn_sg_bytes(1, m, keys, heads))
    at_q = 2 * (heads * tiles * 16384 + 4096)   # k, v and q in there: gfx906_attn_sg_packed
    for norm_, t, to, is_k in ((block.attn.norm_q, qkv[0], tmp[at_q:], False), (block.attn.norm_k, qkv[1], tmp, True)):
        w, _, stream = comfy.ops.cast_bias_weight(norm_, t, offloadable=True)
        L.rope_pack[((heads + 7) // 8, m)](t, pe, w.contiguous(), to.view(torch.int32), P, tiles if is_k else rows, heads, pe.stride(1), pe.stride(3),
                                           pe.stride(4), pe.stride(5), 128, norm_.eps, KEYS=is_k, ROWS=8, num_warps=2)
        comfy.ops.uncast_bias_weight(norm_, w, None, stream)
    px = packed(k)
    rc = L.a.gfx906_attn_sg_packed(prefix[0].data_ptr(), prefix[1].data_ptr(), qkv[2].data_ptr(), px.data_ptr(), tmp.data_ptr(), P, m, keys, heads, ksx, 128 ** -0.5, st)
    if rc != 0:
        raise RuntimeError(f"fused_block: attention launch failed ({rc})")
    del qkv, tmp
    gemm(px, [out_w], x, k, k, residual=gate1)
    # MLP
    hx = packed(hidden)
    gemm(norm(scale2, block.img_norm2.eps), [gate_w], hx, 2 * hidden, k, gate=1)
    gemm(hx, [down_w], x, k, hidden, residual=gate2, clamp=1)
    return x


def _install():
    import comfy.ldm.qwen_image21.model as qm
    import comfy.ops

    cached = qm.prefix_cached_attention

    def prefix_cached_attention(prefix_k, prefix_v, transformer_options={}):
        fn = cached(prefix_k, prefix_v, transformer_options)
        fn._mi50_prefix = (prefix_k, prefix_v)
        return fn

    qm.prefix_cached_attention = prefix_cached_attention
    cls = qm.QwenImage21TransformerBlock
    stock = cls.forward

    def forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}):
        ready = _ready(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
        if ready is None:
            stats["stock"] += 1
            return stock(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
        stats["fused"] += 1
        comfy.ops.run_every_op()
        return _block(self, x, mod, pe, *ready)

    cls.forward = forward


if os.environ.get("FUSED_BLOCK", "1") != "0" and not os.environ.get("IMAGE_SPLIT_DEVICE", "").strip():
    try:
        _install()
        logging.info("fused_block: on")
    except Exception as e:  # never block startup
        logging.warning("fused_block: not active (%s)", e)
