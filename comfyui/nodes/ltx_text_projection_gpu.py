"""ltx_text_projection_gpu: LTX-2.5's text projection (DualLinearProjection, 188160 -> 4096 video + 2048 audio) on the
card, with the CPU's exact arithmetic.

Stock ComfyUI runs this fp32 GEMM on the CPU on cards without bf16: every new prompt copies the 2.3 GB bf16 weights
from the card to RAM, widens them to fp32 and multiplies there (8 s for an 80-token prompt even split over all cores
by ltx_text_projection_threads; a plain rocBLAS GEMM on the card is fast but rounds differently, 16.6 dB on the clip).
This torch build has no MKL/OpenBLAS; its CPU fp32 GEMM computes every output as four lane sums (k = 4j + l), each a
sequential chain of separately rounded products and additions, then ((l0 + l1) + l2) + l3, then bias + sum. The Triton
kernel here does exactly that on the card, products and additions unfused (enable_fp_fusion=False), straight from the
bf16 weights (bf16 -> fp32 is exact). Checked torch.equal against the CPU on the real weights for 1, 37 and 80 tokens.

On the first call in each process one token row is also computed on the CPU and compared; on any difference the node
switches itself off and the stock path runs. Only the two Linear calls inside DualLinearProjection.forward are
replaced, and only when their weights sit on a card without patches. LTX_TE_GPU=0 disables.
"""
import functools
import hashlib
import inspect
import logging
import math
import os
import textwrap
import time

import torch

NODE_CLASS_MAPPINGS = {}
_state = {"checked": False, "ok": True}

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

if triton is not None:
    @triton.jit
    def _lin4_kernel(x_ptr, w_ptr, b_ptr, o_ptr, M, N, K, HAS_BIAS: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, U: tl.constexpr):
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        l4 = tl.arange(0, 4)
        mm = rm < M
        mn = rn < N
        xp = x_ptr + rm[:, None].to(tl.int64) * K + l4[None, :]
        wp = w_ptr + rn[:, None].to(tl.int64) * K + l4[None, :]
        acc = tl.zeros((BM, BN, 4), tl.float32)
        for k0 in range(0, K, 4 * U):
            for u in tl.static_range(U):
                xv = tl.load(xp + (k0 + 4 * u), mask=mm[:, None], other=0.0)
                wv = tl.load(wp + (k0 + 4 * u), mask=mn[:, None], other=0.0).to(tl.float32)
                acc = acc + xv[:, None, :] * wv[None, :, :]
        a = tl.reshape(acc, (BM, BN, 2, 2))
        e, o = tl.split(a)          # e: lanes 0 and 2, o: lanes 1 and 3
        l0, l2 = tl.split(e)
        l1, l3 = tl.split(o)
        s = ((l0 + l1) + l2) + l3
        if HAS_BIAS:
            b = tl.load(b_ptr + rn, mask=mn, other=0.0).to(tl.float32)
            s = b[None, :] + s
        tl.store(o_ptr + rm[:, None] * N + rn[None, :], s, mask=mm[:, None] & mn[None, :])


def linear4(x, w, b=None, BM=16, BN=32, U=8, num_warps=4):
    """x [M, K] fp32, w [N, K] fp32/bf16/fp16, b [N] or None, all on one card -> [M, N] fp32, rounded like the CPU."""
    M, K = x.shape
    N = w.shape[0]
    o = torch.empty(M, N, device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _lin4_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, w, b if b is not None else x, o, M, N, K, b is not None, BM, BN, U,
            num_warps=num_warps, enable_fp_fusion=False)
    return o


def _usable(m, x=None):
    w, b = getattr(m, "weight", None), getattr(m, "bias", None)
    return (w is not None and w.is_cuda and w.dim() == 2 and w.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and w.is_contiguous() and w.shape[1] % 32 == 0
            and (x is None or (x.dtype == torch.float32 and x.shape[-1] == w.shape[1]))
            and (b is None or (b.device == w.device and b.dim() == 1))
            and not getattr(m, "weight_function", None) and not getattr(m, "bias_function", None)
            and type(w) in (torch.Tensor, torch.nn.Parameter))


def _cpu_linear(m, x):
    return torch.nn.functional.linear(x, m.weight.to("cpu", torch.float32),
                                      None if m.bias is None else m.bias.to("cpu", torch.float32))


def _gpu_linear(m, x):
    t0 = time.perf_counter()
    shape = x.shape
    x2 = x.reshape(-1, shape[-1]).to(m.weight.device).contiguous()
    o = linear4(x2, m.weight, m.bias)
    out = o.reshape(*shape[:-1], o.shape[-1]).to(x.device)
    if not _state["checked"]:
        _state["checked"] = True
        row = x.reshape(-1, shape[-1])[:1].to("cpu")
        ref = _cpu_linear(m, row)
        got = o[:1].cpu()
        if not torch.equal(ref, got):
            _state["ok"] = False
            logging.warning("ltx_text_projection_gpu: SELF-CHECK FAILED: the card's projection differs from the CPU's "
                            "(%d of %d values, max abs diff %.3g) on %s; switched off for this process, every prompt "
                            "now takes the stock CPU path (threaded if ltx_text_projection_threads is loaded)",
                            int((ref != got).sum()), ref.numel(), float((ref - got).abs().max()), m.weight.device)
            return None
        logging.info("ltx_text_projection_gpu: %s -> %d on %s in %.0f ms, equal to the CPU on the check row",
                     tuple(shape), o.shape[-1], m.weight.device, (time.perf_counter() - t0) * 1000)
    return out


def _install():
    import comfy.text_encoders.lt as lt
    orig = lt.DualLinearProjection.forward
    # the class source as in the file (other nodes may already have wrapped forward)
    sha = hashlib.sha256(textwrap.dedent(inspect.getsource(lt.DualLinearProjection)).strip().encode()).hexdigest()
    if sha != _UPSTREAM_SHA:
        logging.warning("ltx_text_projection_gpu: DualLinearProjection.forward changed (%s); not enabled", sha[:12])
        return

    @functools.wraps(orig)
    def forward(self, x, *a, **kw):
        mods = (self.video_aggregate_embed, self.audio_aggregate_embed)
        if not (_state["ok"] and x.dtype == torch.float32 and all(_usable(m) for m in mods)):
            if not _state.get("told"):
                _state["told"] = True
                w = getattr(mods[0], "weight", None)
                logging.info("ltx_text_projection_gpu: stock path (x %s %s, weight %s %s %s, functions %s %s)",
                             x.dtype, x.device, None if w is None else w.device, None if w is None else w.dtype,
                             type(w).__name__, getattr(mods[0], "weight_function", None), getattr(mods[0], "bias_function", None))
            return orig(self, x, *a, **kw)

        def make(m):
            def f(inp):
                if _state["ok"] and _usable(m, inp):
                    r = _gpu_linear(m, inp)
                    if r is not None:
                        return r
                return type(m).forward(m, inp)
            return f
        for m in mods:
            m.forward = make(m)
        try:
            return orig(self, x, *a, **kw)
        finally:
            for m in mods:
                m.__dict__.pop("forward", None)
    lt.DualLinearProjection.forward = forward
    logging.info("ltx_text_projection_gpu: LTX text projection on the card, CPU rounding")


# sha256 of the dedented DualLinearProjection class source at ComfyUI v0.49.0
_UPSTREAM_SHA = "07e342c6ade36ad43cb63fdef4005204f86a7a8ec72c70f34fe587807862c874"

if os.environ.get("LTX_TE_GPU", "1") == "1" and triton is None:
    logging.warning("ltx_text_projection_gpu: triton not available; not enabled")
if os.environ.get("LTX_TE_GPU", "1") == "1" and triton is not None:
    try:
        _install()
    except Exception as e:  # never break startup
        logging.warning("ltx_text_projection_gpu: not enabled: %s", e)
