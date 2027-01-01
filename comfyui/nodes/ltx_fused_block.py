"""A whole LTX-2.5 video block on the kernels of patches 13, 16 and 20, without the small kernels in between. Same bits.

For clips without sound. Around its ten GEMMs and two attentions a block ran 63 small kernels: 18.7 ms of 430 at 12288 tokens,
6.8 of 89 at 3072 (190 W). 8.2 and 3.4 ms are left, as most of them are part of a neighbour here:
- RMS norm x scale + shift (a row per latent frame) writes the layout patch 13 reads (_norm_pack)
- q, k and v are one GEMM, and k and v of the prompt; the head gates read the same repacked x
- the RMS norm over all heads (after a pass for the sums), the rope and the repacking of q or k are one pass; attention multiplies by the head gates and
  writes patch 13's layout
- to_out and the feed-forward's second product add the gated residual to x themselves; GELU is in the first one's last stage
Streamed weights (DisTorch2) come in through a few buffers of our own (_Ring), and each is free again as soon as the weight is
repacked, not after the GEMM.
Anything else takes ComfyUI's code: sound, masks, guidance that skips attention, LoRA or other weight functions, block
replacements, hooks on a block's modules, a batch, frames of fewer than 32 tokens, short prompts, other dtypes.

The second part (silent): the ada values of the audio-video attentions are made per video token by three GEMMs of up to
12288 x 4096 x 16384, before the blocks. Without sound nothing reads them: zeros instead.

LTX_FUSED_BLOCK=0 disables both. For A/B tests a file /tmp/ltx_fused.off, read at every step, names what to leave out
(block silent; empty: both).
"""
import ctypes
import logging
import os
import sys

import torch

NODE_CLASS_MAPPINGS = {}
OFF_FILE = "/tmp/ltx_fused.off"
on = {"block", "silent"}
stats = {"fused": 0, "stock": 0, "silent": 0}
GROUP = 128   # columns of a packed column group


def _switches():
    global on
    off = set()
    if os.path.exists(OFF_FILE):
        with open(OFF_FILE) as f:
            off = set(f.read().split()) or {"block", "silent"}
    on = {"block", "silent"} - off


def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _norm_pack(x_ptr, scale_ptr, shift_ptr, px_ptr, KSX, d, group, stride, eps, D: tl.constexpr):
        # comfy-kitchen's _adaln_fwd_kernel without the mean (rms_adaln), its sums in the same order (4 warps, one pass).
        # d is D at run time, as there: divided by a constant, the compiler fuses other operations.
        row = tl.program_id(0)
        cols = tl.arange(0, D)
        ada = (row // group) * stride
        x = tl.load(x_ptr + row * D + cols).to(tl.float32)
        sumsq_acc = tl.zeros([D], dtype=tl.float32)
        sumsq_acc += x * x
        rstd = tl.rsqrt(tl.sum(sumsq_acc) / d + eps)
        sc = tl.load(scale_ptr + ada + cols).to(tl.float32)
        sh = tl.load(shift_ptr + ada + cols).to(tl.float32)
        out = ((x - 0.0) * rstd * (1.0 + sc) + sh).to(tl.float16)
        # patch 13's x: [32 rows][8 columns][row][8 columns of the row]
        w = tl.reshape(out.to(tl.int16, bitcast=True).to(tl.int32) & 0xffff, [D // 2, 2])
        w = tl.sum(w << (tl.arange(0, 2) * 16)[None, :], axis=1)
        at = (row // 32).to(tl.int64) * KSX * 32 + (row % 32) * 4
        tl.store(px_ptr + at + tl.arange(0, D // 8)[:, None] * 128 + tl.arange(0, 4)[None, :], tl.reshape(w, [D // 8, 4]))

    return _norm_pack


def _named(end, attr):
    for name, m in list(sys.modules.items()):
        if name.endswith(end) and hasattr(m, attr):
            return m
    return None


class _Libs:
    def __init__(self):
        gemm, self.attn, self.tune = _named("kernels.hip.f16_gemm", "SG_ROWS"), _named("kernels.hip.attention", "attention_fwd"), _named("gpu_tuning", "patch_attention")
        if not gemm or not self.attn or not self.tune or gemm._load() is None or self.attn._load() is None:
            raise RuntimeError("GPU-Tuning's kernels are not there")
        self.gemm, g, a = gemm, gemm._LIB, self.attn._LIB
        if not hasattr(g, "gfx906_ltx_gemm") or not hasattr(a, "gfx906_ltx_attn"):
            raise RuntimeError("no kernels with patch 20")
        p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        g.gfx906_ltx_w_group.restype, g.gfx906_ltx_w_group.argtypes = ctypes.c_int64, [i]
        g.gfx906_ltx_pack_w.argtypes = [p, p, i, i, p]
        g.gfx906_ltx_gemm.argtypes = [p] * 4 + [i] * 4 + [p, i, i, p]
        g.gfx906_ltx_gates.argtypes = [p] * 4 + [i, i, p]
        g.gfx906_f16_ksx.argtypes = [i]
        g.gfx906_f16_pack_x.argtypes = [p, p, i, i, p]
        a.gfx906_ltx_norm_rope.argtypes = [p, i, p, p, p, p, i, i, i, f, p]
        a.gfx906_ltx_attn.argtypes = [p, i, p, p, p, i, i, i, i, f, p]
        for fn in (g.gfx906_ltx_pack_w, g.gfx906_ltx_gemm, g.gfx906_ltx_gates, g.gfx906_f16_ksx, g.gfx906_f16_pack_x, a.gfx906_ltx_norm_rope, a.gfx906_ltx_attn):
            fn.restype = i
        self.g, self.a, self.norm_pack = g, a, _kernel()


_libs = None


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"ltx_fused_block: {what} failed ({rc})")


def _plain(m, shape, bias):
    w, b = m.weight, m.bias
    return (type(w) in (torch.nn.Parameter, torch.Tensor) and w.dtype is torch.float16 and tuple(w.shape) == shape and w.is_contiguous()
            and (b is not None) == bias and (b is None or (type(b) in (torch.nn.Parameter, torch.Tensor) and b.dtype is torch.float16 and tuple(b.shape) == shape[:1]))
            and not hasattr(m, "_v") and not m.weight_function and not m.bias_function
            and getattr(m, "weight_lowvram_function", None) is None and getattr(m, "bias_lowvram_function", None) is None and "_mi50_packed" not in m.__dict__)


def _hooked(m):
    return bool(m._forward_hooks or m._forward_pre_hooks or "forward" in m.__dict__)


def _weights_ok(block, k):
    for attn in (block.attn1, block.attn2):
        if attn.to_gate_logits is None or attn.heads != 32 or attn.dim_head != 128:
            return False
        if not all(_plain(m, (n, k), True) for m, n in ((attn.to_q, k), (attn.to_k, k), (attn.to_v, k), (attn.to_out[0], k), (attn.to_gate_logits, 32))):
            return False
        for m in (attn.q_norm, attn.k_norm):
            if type(m.weight) is not torch.nn.Parameter or m.weight.dtype is not torch.float16 or m.weight.numel() != k or m.weight_function or hasattr(m, "_v"):
                return False
        if any(_hooked(m) for m in (attn, attn.to_q, attn.to_k, attn.to_v, attn.to_out, attn.to_out[0], attn.to_out[1], attn.to_gate_logits, attn.q_norm, attn.k_norm)):
            return False
    net = block.ff.net
    return (_plain(net[0].proj, (4 * k, k), False) and _plain(net[2], (k, 4 * k), False)
            and not any(_hooked(m) for m in (block.ff, net, net[0], net[0].proj, net[1], net[2])))


def _ready(block, x, v_context, attention_mask, v_timestep, v_pe, options, self_attention_mask, v_prompt_timestep):
    global _libs
    import comfy.model_management as mm
    from comfy.ldm.lightricks.av_model import CompressedTimestep
    vx, ax = x
    if "block" not in on or mm.in_training or torch.is_grad_enabled() or ax.numel() > 0 or attention_mask is not None or self_attention_mask is not None:
        return False
    if not (type(vx) is torch.Tensor and vx.is_cuda and vx.dtype is torch.float16 and vx.dim() == 3 and vx.shape[0] == 1 and vx.shape[2] == 4096 and vx.is_contiguous()):
        return False
    if not options.get("run_vx", True) or options.get("stg_skip_self_attn", False) or "optimized_attention_override" in options or options.get("patches"):
        return False
    m, k = vx.shape[1:]
    if (not block.cross_attention_adaln or not isinstance(v_timestep, CompressedTimestep) or v_timestep.patches_per_frame < 32
            or m != v_timestep.num_frames * v_timestep.patches_per_frame or v_timestep.data.dtype is not torch.float16 or v_prompt_timestep is None):
        return False
    c = v_context
    if not (type(c) is torch.Tensor and c.dtype is torch.float16 and c.dim() == 3 and c.shape[0] == 1 and c.shape[2] == k and c.device == vx.device):
        return False
    if v_pe is None or not v_pe[1] or tuple(v_pe[0].shape) != (1, m, 32, 64, 2, 2) or v_pe[0].dtype is not torch.float16 or not v_pe[0].is_contiguous():
        return False
    if _libs is None:
        try:
            _libs = _Libs()
        except Exception as e:
            logging.warning("ltx_fused_block: not active (%s)", e)
            _libs = False
    if not _libs:
        return False
    L = _libs
    if (m < L.gemm.SG_ROWS or m < L.attn.SG_ROWS or min(c.shape[1], m) < L.attn.SG_KEYS or L.tune._state.get("attn_backend_fn") is not None
            or L.tune._state.get("attn_kernel") != "hip" or os.path.exists("/tmp/attn_sg.off") or os.path.exists("/tmp/f16_gemm_sg.off")):
        return False
    return _weights_ok(block, k)


class _Ring:
    """Buffers on the card for streamed weights, used in turn, filled by one copy stream.

    comfy.ops.cast_bias_weight takes its four streams in rotation, and passes over those whose buffer is too small for the two
    134 MB weights of the feed-forward; a stream passed over waits for all work launched so far. So a block's first weights were
    copied only after the last GEMM of the block before: 3 ms a block idle, more here, where three are needed at once. A
    block's weights come in a fixed order, so a buffer only has to wait for the repacking that read it last."""
    SLOTS = ((1 << 20, 4), (36 << 20, 4), (1 << 62, 2))   # up to so many bytes: so many buffers. 420 MB together

    def __init__(self, device):
        import comfy.model_management as mm
        self.stream = mm.get_offload_stream(device) or torch.cuda.Stream(device)   # one that is there: a card has four hardware queues
        self.device, self.kinds, self.next = device, {}, {}

    def put(self, tensors):
        sizes = [(t.nbytes + 511) // 512 * 512 for t in tensors]
        total, compute = sum(sizes), torch.cuda.current_stream(self.device)
        kind = next(n for n, (limit, _) in enumerate(self.SLOTS) if total <= limit)
        slots = self.kinds.setdefault(kind, [])
        if len(slots) < self.SLOTS[kind][1]:
            slots.append(None)
            at = len(slots) - 1
        else:
            at = self.next.get(kind, 0)
        self.next[kind] = (at + 1) % self.SLOTS[kind][1]
        slot = slots[at]
        if slot is None or slot[0].numel() < total:
            slot = slots[at] = [torch.empty(max(total, 0 if kind == 2 else self.SLOTS[kind][0]), dtype=torch.uint8, device=self.device), compute.record_event()]
        out, pos = [], 0
        self.stream.wait_event(slot[1])
        with torch.cuda.stream(self.stream):
            for t, size in zip(tensors, sizes):
                d = slot[0][pos:pos + t.nbytes].view(t.dtype).view(t.shape)
                d.copy_(t, non_blocking=True)
                out.append(d)
                pos += size
        compute.wait_event(self.stream.record_event())
        return out, slot


_rings = {}


def _drop_rings():
    if _rings:
        for r in _rings.values():
            r.stream.synchronize()
            torch.cuda.current_stream(r.device).synchronize()
        _rings.clear()


class _Cast:
    """A module's weight and bias on the card for a moment."""

    def __init__(self, module, like):
        self.m, self.like = module, like

    def __enter__(self):
        w, b, dev = self.m.weight, self.m.bias, self.like.device
        self.slot = None
        away = [t for t in (w, b) if t is not None and t.device != dev]
        if away:
            if dev not in _rings:
                _rings[dev] = _Ring(dev)
            got, self.slot = _rings[dev].put([t.detach() for t in away])
            w = got.pop(0) if w.device != dev else w
            b = got.pop(0) if b is not None and b.device != dev else b
        return w, b

    def __exit__(self, *exc):
        if self.slot is not None:
            self.slot[1] = torch.cuda.current_stream(self.like.device).record_event()


def _block(block, x, context, ts, prompt_ts, pe):
    L = _libs
    st, dev = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), x.device
    (_, m, k), P, F = x.shape, ts.patches_per_frame, ts.num_frames
    empty = lambda n, dtype=torch.uint8: torch.empty(n, device=dev, dtype=dtype)
    packed = lambda rows, cols: empty(L.g.gfx906_f16_gemm_sg_x_bytes(rows, 128, cols))
    ksx = L.g.gfx906_f16_ksx(k)
    table = block.scale_shift_table
    # [F, 9, D]: the additions of CompressedTimestep.expand_for_computation, all nine at once
    ada = (table.unsqueeze(0).to(device=dev, dtype=torch.float16) + ts.data.reshape(F, table.shape[0], k)).contiguous()
    row = ada.stride(0)

    def norm(scale, shift):
        px = packed(m, k)
        L.norm_pack[(m,)](x, ada[:, scale], ada[:, shift], px.view(torch.int32), ksx, k, P, row, 1e-6, D=k)
        return px

    def weights(mods):
        """The modules' weights side by side in packed form, and their biases."""
        (n, inner), size = mods[0].weight.shape, L.g.gfx906_ltx_w_group(mods[0].weight.shape[1]) * (mods[0].weight.shape[0] // GROUP)
        pw = empty(len(mods) * size + 16384)   # the small tiles read ahead
        bias = None if mods[0].bias is None else empty((len(mods), n), torch.float16)
        for i, mod in enumerate(mods):
            with _Cast(mod, x) as (w, b):
                _check(L.g.gfx906_ltx_pack_w(w.data_ptr(), pw.data_ptr() + i * size, n, inner, st), "repacking")
                if bias is not None:
                    bias[i].copy_(b)
        return pw, bias

    def gemm(px, mods, rows, out=None, kind=0, gate=None):
        (n, inner), (pw, bias) = mods[0].weight.shape, weights(mods)
        n *= len(mods)
        if kind == 0:
            out = empty((rows, n), torch.float16)
        elif kind == 1:
            out = packed(rows, n)
        g = None if gate is None else ada[:, gate].data_ptr()
        _check(L.g.gfx906_ltx_gemm(px.data_ptr(), pw.data_ptr(), None if bias is None else bias.data_ptr(), out.data_ptr(), rows, n, inner, kind, g, row, P, st), "gemm")
        return out

    def gates(px, mod):
        out = empty((m, 32), torch.float16)
        with _Cast(mod, x) as (w, b):
            _check(L.g.gfx906_ltx_gates(px.data_ptr(), w.data_ptr(), b.data_ptr(), out.data_ptr(), m, k, st), "head gates")
        return 2.0 * torch.sigmoid(out)

    def attention(attn, q, kk, v, gate, freqs):
        """q, kk, v: views of GEMM outputs, rows apart by their stride. Out in patch 13's x layout."""
        keys = kk.shape[0]
        tmp = empty(L.a.gfx906_attn_sg_bytes(1, m, keys, 32))
        rms, f = empty(max(m, keys), torch.float32), None if freqs is None else freqs.data_ptr()
        for norm_, t, is_k in ((attn.q_norm, q, 0), (attn.k_norm, kk, 1)):
            with _Cast(norm_, x) as (w, _):
                _check(L.a.gfx906_ltx_norm_rope(t.data_ptr(), t.stride(0), w.data_ptr(), f, rms.data_ptr(), tmp.data_ptr(), t.shape[0], keys, is_k, norm_.eps, st), "norm")
        px = packed(m, k)
        _check(L.a.gfx906_ltx_attn(v.data_ptr(), v.stride(0), gate.data_ptr(), px.data_ptr(), tmp.data_ptr(), m, keys, 32, ksx, 128 ** -0.5, st), "attention")
        return px

    # self-attention
    a = block.attn1
    px = norm(1, 0)
    t, g = gemm(px, [a.to_q, a.to_k, a.to_v], m), gates(px, a.to_gate_logits)
    px = attention(a, t[:, :k], t[:, k:2 * k], t[:, 2 * k:], g, pe)
    del t
    gemm(px, [a.to_out[0]], m, out=x, kind=2, gate=2)
    # the prompt
    a = block.attn2
    shift_kv, scale_kv = (block.prompt_scale_shift_table[None, None].to(device=dev, dtype=x.dtype) + prompt_ts.reshape(1, prompt_ts.shape[1], 2, -1)).unbind(dim=2)
    c = (context * (1 + scale_kv) + shift_kv).contiguous()
    px = packed(c.shape[1], k)
    _check(L.g.gfx906_f16_pack_x(c.data_ptr(), px.data_ptr(), c.shape[1], k, st), "repacking")
    kv = gemm(px, [a.to_k, a.to_v], c.shape[1])
    px = norm(7, 6)
    q, g = gemm(px, [a.to_q], m), gates(px, a.to_gate_logits)
    px = attention(a, q, kv[:, :k], kv[:, k:], g, None)
    del q, kv
    gemm(px, [a.to_out[0]], m, out=x, kind=3, gate=8)
    # feed-forward
    net = block.ff.net
    px = gemm(norm(4, 3), [net[0].proj], m, kind=1)
    gemm(px, [net[2]], m, out=x, kind=2, gate=5)
    return x


def _install():
    import comfy.ldm.lightricks.av_model as avm
    import comfy.model_management as mm
    import comfy.ops
    cls = avm.BasicAVTransformerBlock
    stock = cls.forward

    def forward(self, x, v_context=None, a_context=None, attention_mask=None, v_timestep=None, a_timestep=None, v_pe=None, a_pe=None, v_cross_pe=None,
                a_cross_pe=None, v_cross_scale_shift_timestep=None, a_cross_scale_shift_timestep=None, v_cross_gate_timestep=None, a_cross_gate_timestep=None,
                transformer_options=None, self_attention_mask=None, v_prompt_timestep=None, a_prompt_timestep=None):
        if _ready(self, x, v_context, attention_mask, v_timestep, v_pe, transformer_options or {}, self_attention_mask, v_prompt_timestep):
            stats["fused"] += 1
            comfy.ops.run_every_op()
            return _block(self, x[0], v_context, v_timestep, v_prompt_timestep, v_pe[0]), x[1]
        stats["stock"] += 1
        return stock(self, x, v_context, a_context, attention_mask, v_timestep, a_timestep, v_pe, a_pe, v_cross_pe, a_cross_pe, v_cross_scale_shift_timestep,
                     a_cross_scale_shift_timestep, v_cross_gate_timestep, a_cross_gate_timestep, transformer_options, self_attention_mask,
                     v_prompt_timestep, a_prompt_timestep)

    cls.forward = forward

    reset = mm.reset_cast_buffers

    def reset_cast_buffers(*args, **kwargs):   # after every node: ComfyUI's own buffers go here too
        _drop_rings()
        return reset(*args, **kwargs)

    mm.reset_cast_buffers = reset_cast_buffers

    model = avm.LTXAVModel
    process, prepare = model._process_input, model._prepare_timestep

    def _process_input(self, *args, **kwargs):
        _switches()
        result = process(self, *args, **kwargs)
        self.__dict__["_mi50_silent"] = result[0][1].numel() == 0
        return result

    def _prepare_timestep(self, timestep, batch_size, hidden_dtype, **kwargs):
        import comfy.model_management as mm
        mods = (self.av_ca_video_scale_shift_adaln_single, self.av_ca_a2v_gate_adaln_single)
        if not self.__dict__.pop("_mi50_silent", False) or "silent" not in on or mm.in_training or any(_hooked(m) for m in mods):
            return prepare(self, timestep, batch_size, hidden_dtype, **kwargs)
        stats["silent"] += 1

        def zeros(mod):
            width = mod.linear.weight.shape[0]
            return lambda t, *a, **k: (torch.zeros((1, 1), device=t.device, dtype=hidden_dtype).expand(t.shape[0], width), None)

        try:
            for m in mods:
                m.forward = zeros(m)
            return prepare(self, timestep, batch_size, hidden_dtype, **kwargs)
        finally:
            for m in mods:
                m.__dict__.pop("forward", None)

    model._process_input, model._prepare_timestep = _process_input, _prepare_timestep


if os.environ.get("LTX_FUSED_BLOCK", "1") != "0" and not os.environ.get("LTX_SPLIT_DEVICE", "").strip():
    try:
        _install()
        logging.info("ltx_fused_block: on")
    except Exception as e:  # never block startup
        logging.warning("ltx_fused_block: not active (%s)", e)
