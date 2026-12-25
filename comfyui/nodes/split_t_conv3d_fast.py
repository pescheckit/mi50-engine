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

Two memory-bound steps run in Triton (SPLIT_T_TRITON=0 keeps the PyTorch ops): the tap sum and bias in one pass
(((tap 0 + tap 1) + tap 2) + bias, each add in fp32 rounded to fp16 as PyTorch's add does; 3.2 -> 1.4 ms at
[4, 128, 512, 512]), and the copies into the padded input buffer, row by row (PyTorch's strided copy ran at ~400 GB/s:
1.37 -> 0.74 ms). SeedVR2, 21 frames at 1536x1152 over two cards: decode 22.8 -> 22.2 s, encode 12.2 -> 11.7 s, the
clip identical.
"""
import logging
import os
import sys
import threading

import torch

NODE_CLASS_MAPPINGS = {}

# Triton kernels for the two memory-bound steps around the convs (SPLIT_T_TRITON=0 keeps the PyTorch ops):
# the tap sum + bias in one pass, and the copies into the padded input buffer. Both do exactly what the PyTorch
# ops do: each add in fp32 rounded to fp16 in the same order ((tap 0 + tap 1) + tap 2) + bias; copies move bits.
_tapsum = _rowcopy = None
if os.environ.get("SPLIT_T_TRITON", "1") == "1":
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _tapsum_k(p0, p1, p2, b_ptr, o_ptr, n, HW, C, NT: tl.constexpr, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
            off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            m = off < n
            acc = (tl.load(p0 + off, mask=m).to(tl.float32) + tl.load(p1 + off, mask=m).to(tl.float32)).to(tl.float16)
            if NT == 3:
                acc = (acc.to(tl.float32) + tl.load(p2 + off, mask=m).to(tl.float32)).to(tl.float16)
            if HAS_B:
                c = (off // HW) % C
                acc = (acc.to(tl.float32) + tl.load(b_ptr + c, mask=m).to(tl.float32)).to(tl.float16)
            tl.store(o_ptr + off, acc, mask=m)

        def _tapsum(parts, bias):
            """((p0 + p1) + p2) + bias[c] for contiguous fp16 [n, d, C, H, W] parts, written into p0."""
            p0 = parts[0]
            if (len(parts) not in (2, 3) or p0.dtype is not torch.float16 or p0.ndim != 5
                    or any(p.dtype is not torch.float16 or p.shape != p0.shape or not p.is_contiguous() for p in parts)
                    or (bias is not None and (bias.dtype is not torch.float16 or bias.numel() != p0.shape[2]
                                              or not bias.is_contiguous()))):
                return None
            n = p0.numel()
            with torch.cuda.device(p0.device):   # Triton launches on the current device; the VAE nodes use threads
                _tapsum_k[(triton.cdiv(n, 1024),)](p0, parts[1], parts[-1], bias if bias is not None else p0, p0, n,
                                                   p0.shape[3] * p0.shape[4], p0.shape[2], NT=len(parts),
                                                   HAS_B=bias is not None, BLOCK=1024, num_warps=4)
            return p0

        @triton.jit
        def _rowcopy_k(src, dst, W, rows, s1, s2, s3, ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3,
                       R: tl.constexpr, BLOCK: tl.constexpr):
            r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
            rm = r < rows
            i3 = r % s3; q = r // s3
            i2 = q % s2; q = q // s2
            i1 = q % s1; i0 = q // s1
            so = i0 * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3
            do = i0 * ds0 + i1 * ds1 + i2 * ds2 + i3 * ds3
            col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = rm[:, None] & (col < W)[None, :]
            tl.store(dst + do[:, None] + col[None, :], tl.load(src + so[:, None] + col[None, :], mask=m), mask=m)

        def _rowcopy(dst, src):
            """dst.copy_(src) for same-shape, same-dtype 5D tensors whose last dim is contiguous; False if not taken."""
            if (dst.ndim != 5 or src.shape != dst.shape or src.dtype != dst.dtype or not dst.is_cuda
                    or src.device != dst.device or dst.stride(4) != 1 or src.stride(4) != 1 or dst.numel() < 65536):
                return False
            s0, s1, s2, s3, W = dst.shape
            rows = s0 * s1 * s2 * s3
            BLOCK = min(512, triton.next_power_of_2(W))
            R = max(1, 2048 // BLOCK)
            with torch.cuda.device(dst.device):
                _rowcopy_k[(triton.cdiv(rows, R), triton.cdiv(W, BLOCK))](
                    src, dst, W, rows, s1, s2, s3, *src.stride()[:4], *dst.stride()[:4], R=R, BLOCK=BLOCK, num_warps=4)
            return True
    except Exception as e:
        logging.warning("split_t_conv3d_fast: Triton kernels not active (%s)", e)
        _tapsum = _rowcopy = None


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
        if _rowcopy is None or not _rowcopy(xp[:, pad_t:d + pad_t], input.permute(0, 2, 1, 3, 4)):
            xp[:, pad_t:d + pad_t].copy_(input.permute(0, 2, 1, 3, 4))
    else:
        xp = input.permute(0, 2, 1, 3, 4).contiguous()  # N,D,C,H,W; a view, no copy, when input already is that layout
    parts = []
    for t in range(kt):
        frames = xp[:, t: t + (d_out - 1) * sd + 1: sd]
        part = torch.nn.functional.conv2d(
            frames.reshape(n * d_out, c, h, w), weight[:, :, t], None, stride[1:], padding[1:], dilation[1:], groups)
        parts.append(part.reshape(n, d_out, *part.shape[1:]))
    out = _tapsum(parts, bias) if _tapsum is not None else None
    if out is None:
        for part in parts:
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
        copy = (lambda d, s_: _rowcopy(d, s_) or d.copy_(s_)) if _rowcopy is not None else (lambda d, s_: d.copy_(s_))
        if cache_len:
            copy(core.narrow(concat_dim, 0, cache_len), prev_cache)
            copy(core.narrow(concat_dim, cache_len, x.size(concat_dim)), x)
        else:
            copy(core, x)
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
