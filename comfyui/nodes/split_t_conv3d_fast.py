"""split_t_conv3d_fast: GPU-Tuning's multi-frame Conv3d-as-Conv2d-taps (feature.vae_t) without its per-tap copies.

GPU-Tuning runs a K_T>1 Conv3d (SeedVR2's VAE, the Wan/LTX video VAEs) as one Conv2d per time tap, summed. For every
tap it permutes the NCDHW input to N*D,C,H,W, which is a full copy of the activation (3 copies for a 3-tap conv), and
adds the taps as permuted (non-contiguous) views, which runs on the slow strided elementwise kernel. On SeedVR2's VAE
at 1536x1152 those copies and adds were ~16% of decode GPU time.

Here the input is permuted to N,D,C,H,W once (no copy at all when it already is that layout, e.g. the output of the
previous conv), every tap is a contiguous slice of it, and the taps are summed contiguously. Every Conv2d gets the same
contiguous input values and the same weights, and the sums run in the same order (tap 0 + tap 1, + tap 2, + bias), so
the result is bitwise identical; it is returned as the same N,C,D,H,W view of N,D,C,H,W memory as before.
SPLIT_T_FAST=0 keeps GPU-Tuning's own function.
"""
import logging
import os
import sys
import threading

import torch

NODE_CLASS_MAPPINGS = {}


def split_t_conv3d(input, weight, bias, stride, padding, dilation, groups):
    if dilation[0] != 1 or input.ndim != 5 or weight.ndim != 5:
        return None
    kt = weight.shape[2]
    if kt < 2 or input.shape[2] + 2 * padding[0] < kt:
        return None
    n, c, d, h, w = input.shape
    sd, pad_t = stride[0], padding[0]
    d_out = (d + 2 * pad_t - kt) // sd + 1
    if d_out < 1:
        return None
    if (d + 2 * pad_t) < (d_out - 1) * sd + kt:
        return None
    if pad_t:
        # the zero-padded N,D,C,H,W input in one buffer, written once (F.pad and then the permute copied twice)
        xp = input.new_empty((n, d + 2 * pad_t, c, h, w))
        xp[:, :pad_t].zero_()
        xp[:, d + pad_t:].zero_()
        xp[:, pad_t:d + pad_t].copy_(input.permute(0, 2, 1, 3, 4))
    else:
        xp = input.permute(0, 2, 1, 3, 4).contiguous()  # N,D,C,H,W; a view, no copy, when input already is that layout
    out = None
    for t in range(kt):
        frames = xp[:, t: t + (d_out - 1) * sd + 1: sd]
        part = torch.nn.functional.conv2d(
            frames.reshape(n * d_out, c, h, w), weight[:, :, t], None, stride[1:], padding[1:], dilation[1:], groups)
        part = part.reshape(n, d_out, *part.shape[1:])
        out = part if out is None else out + part
    if bias is not None:
        out = out + bias.reshape(1, 1, -1, 1, 1)
    return out.permute(0, 2, 1, 3, 4)


_TLS = threading.local()


def _install_padded_layout():
    """SeedVR2's VAE builds each conv's padded input (zero border + causal halo) in a fresh NCDHW buffer, which the
    time-tap split then copies once more into N,D,C,H,W. For a conv that takes the split (K_T > 1, unit time
    dilation) the buffer is allocated as N,D,C,H,W memory instead (still an N,C,D,H,W view), so the split's permute
    is free. Same values written, same conv2d inputs."""
    try:
        import comfy.ldm.seedvr.vae as svae
    except Exception:
        return
    cls = svae.InflatedCausalConv3d
    if getattr(cls, "_split_t_fast", False):
        return
    orig_padded = cls._padded_input
    orig_mlc = cls.memory_limit_conv

    def _padded_input(x, prev_cache, padding, concat_dim, channels_last=None):
        if channels_last or not getattr(_TLS, "ndchw", False) or x.ndim != 5 or x.is_contiguous(memory_format=svae._CL):
            return orig_padded(x, prev_cache, padding, concat_dim, channels_last)
        pads = ((padding[4], padding[5]), (padding[2], padding[3]), (padding[0], padding[1]))
        cache_len = 0 if prev_cache is None else prev_cache.size(concat_dim)
        if cache_len == 0 and not any(lo or hi for lo, hi in pads):
            return x
        shape = list(x.shape)
        for dim, (lo, hi) in zip((2, 3, 4), pads):
            shape[dim] += lo + hi
        shape[concat_dim] += cache_len
        buf = torch.empty((shape[0], shape[2], shape[1], shape[3], shape[4]), dtype=x.dtype,
                          device=x.device).permute(0, 2, 1, 3, 4)
        for dim, (lo, hi) in zip((2, 3, 4), pads):
            if lo:
                buf.narrow(dim, 0, lo).zero_()
            if hi:
                buf.narrow(dim, shape[dim] - hi, hi).zero_()
        core = buf
        for dim, (lo, hi) in zip((2, 3, 4), pads):
            core = core.narrow(dim, lo, shape[dim] - lo - hi)
        if cache_len:
            core.narrow(concat_dim, 0, cache_len).copy_(prev_cache)
            core.narrow(concat_dim, cache_len, x.size(concat_dim)).copy_(x)
        else:
            core.copy_(x)
        return buf

    def memory_limit_conv(self, x, *a, **kw):
        prev = getattr(_TLS, "ndchw", False)
        _TLS.ndchw = self.kernel_size[0] > 1 and self.dilation[0] == 1 and self.groups == 1
        try:
            return orig_mlc(self, x, *a, **kw)
        finally:
            _TLS.ndchw = prev

    cls._padded_input = staticmethod(_padded_input)
    cls.memory_limit_conv = memory_limit_conv
    cls._split_t_fast = True
    logging.info("split_t_conv3d_fast: SeedVR2 VAE padded inputs built as N,D,C,H,W")


def _install():
    if os.environ.get("SPLIT_T_FAST_PAD", "1") == "1":
        _install_padded_layout()
    for name, mod in list(sys.modules.items()):
        if name.endswith("gpu_tuning") and hasattr(mod, "split_t_conv3d"):
            if getattr(mod.split_t_conv3d, "__module__", None) != __name__:
                mod.split_t_conv3d = split_t_conv3d
                logging.info("split_t_conv3d_fast: GPU-Tuning's Conv3d time taps without per-tap copies")
            return True
    return False


if os.environ.get("SPLIT_T_FAST", "1") == "1" and not _install():
    # GPU-Tuning not imported yet: install on the first prompt
    import execution
    _orig_execute = execution.PromptExecutor.execute

    def execute(self, *a, **kw):
        _install()
        return _orig_execute(self, *a, **kw)
    execution.PromptExecutor.execute = execute
