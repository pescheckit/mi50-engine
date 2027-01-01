"""ltx_vae_fast: the LTX video VAE's decoder with everything that is not a convolution merged into three kernels.

The convolutions give the bits of the same MIOpen conv2d per time tap (see LTX_VAE_W32), on the same inputs in the same chunks. What
ran between them as separate PyTorch kernels (x^2, mean, + eps, sqrt, division, SiLU, the cat with the causal cache,
the copy into frames-first layout, tap 0 + tap 1, + tap 2, + bias, + residual, pixel shuffle) runs as one kernel per
step that writes straight into the next convolution's input buffer, with the same operations in the same order, each
rounded as PyTorch rounds it (ltx_vae.cu). The frames are collected on the card and copied to the CPU once.
Bit-identical. PyTorch's mean also asked for 256 KB of staging per output value in the 512-channel stages (the GiB-sized
PixelNorm temporaries ltx_vae_pipeline tells about); that is gone. LTX_VAE_FAST=0 disables; a decoder that is not the plain one (noise, timestep, other norms, fp16,
offloaded weights) keeps ComfyUI's code.
"""
import ctypes
import logging
import os
import threading

import torch
import torch.nn.functional as F

import comfy.ldm.lightricks.vae.causal_video_autoencoder as cva
from comfy.ldm.lightricks.vae.causal_conv3d import CausalConv3d
from comfy.ldm.lightricks.vae.pixel_norm import PixelNorm

NODE_CLASS_MAPPINGS = {}
ENABLED = True      # read at every decode
_LIB = os.environ.get("LTX_VAE_FAST_LIB", "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/arch/gfx906/kernels/libgfx906_ltx_vae.so")
_V, _I, _L = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
_lib = None


def _load():
    global _lib
    lib = ctypes.CDLL(_LIB)
    lib.ltxvae_ns.argtypes = [_V] * 5 + [_I] * 4 + [_V]
    lib.ltxvae_sum.argtypes = [_V] * 6 + [_I] * 3 + [_V]
    lib.ltxvae_shuf.argtypes = [_V] * 5 + [_I] * 9 + [_L] * 2 + [_V]
    lib.ltxvae_wino_in.argtypes = [_V] * 2 + [_I] * 4 + [_V]
    lib.ltxvae_wino_out.argtypes = [_V] * 3 + [_I] * 4 + [_V]
    _lib = lib


def _call(fn, dev, *a):
    with torch.cuda.device(dev):
        r = fn(*[x.data_ptr() if torch.is_tensor(x) else x for x in a], torch.cuda.current_stream(dev).cuda_stream)
    if r:
        raise RuntimeError(f"ltx_vae_fast: kernel launch failed ({r})")


_TARGET = [0]


def _grouped(d, c, hw):
    """Does PyTorch's mean over c channels split them over 64 blocks? setReduceConfig in Reduce.cuh, for 128 threads
    a block: from 256 values a thread, while there are fewer blocks than the card can hold."""
    if c < 512:
        return 0
    if not _TARGET[0]:
        _TARGET[0] = torch.cuda.get_device_properties(0).multi_processor_count * (_THREADS // 128)
    grid = -(-(d * hw // 4) // 64)
    return int(grid < _TARGET[0] or (grid == _TARGET[0] and c > 512))


_THREADS = 2560     # hipDeviceProp maxThreadsPerMultiProcessor


def _nd(x):
    """N,C,D,H,W -> contiguous N,D,C,H,W; no copy when the memory already is that"""
    return x.permute(0, 2, 1, 3, 4).contiguous()


def _vw(x):
    return x.permute(0, 2, 1, 3, 4)


# Between two steps a tensor is (parts, bias): either three time taps still to be summed with the bias, or ([x], None).
def _sum(src, res=None, out=None):
    parts, bias = src
    if len(parts) == 1:
        x = parts[0]
        return x if res is None else x + res
    n, d, c, h, w = parts[0].shape
    out = parts[0].new_empty(parts[0].shape) if out is None else out
    if d:
        _call(_lib.ltxvae_sum, out.device, *parts, bias, res, out, d, c, h * w)
    return out


# --- LTX_VAE_WINO=1: another convolution, not the same bits ------------------------------------------------------------
# Winograd F(4x4, 3x3) in fp32 with the three time taps added up between the transforms: one input transform per frame
# and one output transform per result instead of three each, and 2.25 products a pixel where MIOpen's F(2x2, 3x3)
# takes 4. The products are rocBLAS sgemms. Against fp64 the rounding error is 1.1-1.5e-6 of the output's spread,
# MIOpen's is 4-5e-7. The transformed weights (4x the plain ones) live on the card for the length of one decode.
WINO = os.environ.get("LTX_VAE_WINO", "0") == "1"
_wino_w = {}


def _wino_weights(conv):
    w = conv.conv.weight
    ent = _wino_w.get(id(conv))
    if ent is None or ent[0] != w.data_ptr():
        a, b, a2, b2 = 0.5 ** 0.5, 2.0 ** 0.5, 0.5, 2.0
        fa, fb = 1 / (2 * a2 * (a2 - b2)), 1 / (2 * b2 * (b2 - a2))
        g = torch.tensor([[1 / (a2 * b2), 0, 0], *[[f, f * p, f * p * p] for f, p in ((fa, a), (fa, -a), (fb, b), (fb, -b))],
                          [0, 0, 1]], dtype=torch.float64, device=w.device)
        taps = [torch.einsum("ih,nchw,jw->ijnc", g, w[:, :, t].double(), g).float().reshape(36, *w.shape[:2]).contiguous()
                for t in range(3)]
        ent = _wino_w[id(conv)] = (w.data_ptr(), taps)
    return ent[1]


def _wino(conv, buf):
    """conv of the padded buf [1,T,C,H,W] -> [1,T-2,C',H,W], bias added"""
    taps = _wino_weights(conv)
    _, t, c, h, w = buf.shape
    n, d, co = ((h + 3) // 4) * ((w + 3) // 4), t - 2, conv.conv.weight.shape[0]
    v = buf.new_empty((36, c, t * n))
    _call(_lib.ltxvae_wino_in, buf.device, buf, v, t, c, h, w)
    y = torch.bmm(taps[0], v[:, :, :d * n])
    for k in (1, 2):
        y.baddbmm_(taps[k], v[:, :, k * n:(k + d) * n])
    del v
    out = buf.new_empty((1, d, co, h, w))
    _call(_lib.ltxvae_wino_out, buf.device, y, conv.conv.bias, out, d, co, h, w)
    return out


# --- LTX_VAE_W32=0 switches it off: MIOpen's convolution with a faster multiply loop, the same bits ---------------------
# wino32.cu does MIOpen's fp32 Winograd F(2x2, 3x3) operation by operation: same transforms, every product and sum rounded
# on its own, channels in the same order. MIOpen has two such solvers that differ in one row of the weights' transform and
# picks one per shape from its database. So the first convolution of every shape runs through conv2d, is compared with
# both, and only a variant with exactly those bits is used from then on; without one the shape stays with conv2d.
W32 = os.environ.get("LTX_VAE_W32", "1") == "1"     # read at every convolution
_W32_LIB = os.environ.get("LTX_VAE_W32_LIB", os.path.join(os.path.dirname(_LIB), "libgfx906_wino32.so"))
_W32_R, _W32_SCRATCH = 24, int(os.environ.get("LTX_VAE_W32_SCRATCH_MB", "768")) << 18    # tiles a group; floats for the transformed frames
_w32, _w32_choice = None, {}


def _w32_load():
    global _w32
    lib = ctypes.CDLL(_W32_LIB)
    lib.w32_vf.restype = lib.w32_wf.restype = _L
    lib.w32_vf.argtypes, lib.w32_wf.argtypes = [_I] * 5, [_I] * 2
    lib.w32_in.argtypes = [_V] * 2 + [_I] * 5 + [_V]
    lib.w32_w.argtypes = [_V] * 2 + [_I] * 4 + [_V]
    lib.w32_mul.argtypes = [_V] * 3 + [_I] * 7 + [_V]
    _w32 = lib


def _w32_taps(x, weight, variant, taps=(0, 1, 2)):
    """x [T,C,H,W], weight [C',C,3,3,3] -> the time taps' conv2d, each [T-2,C',H,W]"""
    t, c, h, w = x.shape
    co, do, dev, r = weight.shape[0], t - 2, x.device, _W32_R
    step = max(1, min(t, _W32_SCRATCH // (_w32.w32_vf(8, c, h, w, r) // 8)))
    v, p = x.new_empty(_w32.w32_vf(step, c, h, w, r)), x.new_empty(_w32.w32_wf(c, co) * (len(taps) if step < t else 1))
    ps = p.reshape(len(taps), -1) if step < t else p.expand(len(taps), -1)
    out = {k: x.new_empty((do, co, h, w)) for k in taps}
    if step < t:
        for i, k in enumerate(taps):
            _call(_w32.w32_w, dev, weight, ps[i], c, co, k, variant)
    for a in range(0, t, step):
        b = min(t, a + step)
        _call(_w32.w32_in, dev, x[a:b], v, r, b - a, c, h, w)
        for i, k in enumerate(taps):
            f0, f1 = max(a, k), min(b, k + do)     # tap k reads frames k .. k+do-1
            if f0 >= f1:
                continue
            if step >= t:
                _call(_w32.w32_w, dev, weight, ps[i], c, co, k, variant)
            _call(_w32.w32_mul, dev, v, ps[i], out[k][f0 - k:f1 - k], r, c, co, h, w, f0 - a, f1 - f0)
    return [out[k] for k in taps]


def _same_bits(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def _taps(x, weight):
    """[conv2d(x[k:k+T-2], weight[:,:,k], padding 1) for k in 0, 1, 2]"""
    t, c, h, w = x.shape
    co, do = weight.shape[0], t - 2
    plain = lambda k: F.conv2d(x[k:k + do], weight[:, :, k], None, 1, 1)
    # worth it from four full rounds over the compute units
    if (not W32 or _w32 is None or c % 8 or co % 128 or h < 4 or w < 4 or not weight.is_contiguous() or not x.is_contiguous()
            or do * ((h + 1) // 2) * ((w + 1) // 2) // _W32_R * (co // 128) < 240):
        return [plain(k) for k in range(3)]
    key = (c, co, h, w, do)
    choice = _w32_choice.get(key)
    if choice is not None:
        return _w32_taps(x, weight, choice) if choice >= 0 else [plain(k) for k in range(3)]
    ref = [plain(k) for k in range(3)]
    # two frames of each tap tell the variants apart: MIOpen's choice depends on the number of frames, our bits do not
    m = min(do, 2)
    fits = [v for v in (0, 1) if all(_same_bits(a, b[:m]) for a, b in zip(_w32_taps(x[:m + 2], weight, v), ref))]
    if len(fits) == 2:      # all zeros or the like: says nothing, decide at the next one
        return ref
    _w32_choice[key] = fits[0] if fits else -1
    if not fits:
        logging.warning("ltx_vae_fast: convolution %s does not give MIOpen's bits, it stays with conv2d", key)
    return ref


def _conv(conv, src, act):
    """causal_conv3d.CausalConv3d(act(src)) for causal=False, 3x3x3, stride 1, as (parts, bias); the same cache state"""
    parts, bias = src
    tid = threading.get_ident()
    cached, is_end = conv.temporal_cache_state.get(tid, (None, False))
    n, d, c, h, w = parts[0].shape
    lead = 1 if cached is None else cached.shape[2]
    t = lead + d + (1 if is_end else 0)
    # too few frames for a convolution: ComfyUI's own bookkeeping; under 256 values a channel (the first blocks of a
    # narrow edge tile) PyTorch's mean runs with fewer threads a block and adds up in another order: its own ops
    if d == 0 or t < 3 or (act and d * h * w < 256):
        x = _vw(_sum(src))
        if act:
            x = F.silu(x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-8))
        return [_nd(conv(x, causal=False))], None
    buf = parts[0].new_empty((n, t, c, h, w))
    body = buf[:, lead:lead + d]
    if act:
        p = list(parts) + [None] * (3 - len(parts))
        _call(_lib.ltxvae_ns, buf.device, *p, bias, body, d, c, h * w, _grouped(d, c, h * w))
    elif len(parts) == 1:
        body.copy_(parts[0])
    else:
        _sum(src, out=body)
    buf[:, :lead].copy_(body[:, :1] if cached is None else _nd(cached))
    if is_end:
        buf[:, -1:].copy_(body[:, -1:])
    conv.temporal_cache_state[tid] = (None, True) if is_end else (_vw(buf[:, -2:]), False)
    del parts, src, cached
    weight, do = conv.conv.weight, t - 2
    if WINO and weight.shape[1] <= 512 and h >= 16 and w >= 16:
        return [_wino(conv, buf)], None
    if n == 1:
        return [y[None] for y in _taps(buf[0], weight)], conv.conv.bias
    return [F.conv2d(buf[:, k:k + do].reshape(n * do, c, h, w), weight[:, :, k], None, 1, 1).reshape(n, do, -1, h, w)
            for k in range(3)], conv.conv.bias


def _resnet(self, x):
    x = _nd(x)
    src = _conv(self.conv2, _conv(self.conv1, ([x], None), True), True)
    tid = threading.get_ident()
    cached = self.temporal_cache_state.get(tid, None)
    cached = None if cached is None else _nd(cached)
    parts, bias = src
    d = parts[0].shape[1]
    k = 0 if cached is None else min(d, cached.shape[1])
    if k == 0:
        out = _sum(src, x[:, :d]) if d else parts[0]
    elif k == d:
        out = _sum(src, cached[:, :k])
    else:
        out = parts[0].new_empty(parts[0].shape)
        for a, b, r in ((0, k, cached[:, :k]), (k, d, x[:, :d - k])):
            o = _sum(([p[:, a:b] for p in parts], bias), r, out[:, a:b])
            if o.data_ptr() != out[:, a:b].data_ptr():
                out[:, a:b].copy_(o)
    rest = [r for r in (None if cached is None else cached[:, k:], x[:, d - k:]) if r is not None and r.shape[1]]
    self.temporal_cache_state[tid] = None if not rest else _vw(rest[0] if len(rest) == 1 else torch.cat(rest, 1))
    return _vw(out)


def _shuffle(src, strides, drop, swap, out=None):
    """pixel shuffle of the summed taps; into frames-first memory, or into out (N,C,D,H,W)"""
    parts, bias = src
    s1, s2, s3 = strides
    parts = list(parts) + [None] * (3 - len(parts))
    n, d, c, h, w = parts[0].shape
    do, co, ho, wo = d * s1 - drop, c // (s1 * s2 * s3), h * s2, w * s3
    if out is None:
        ret = parts[0].new_empty((n, do, co, ho, wo))
        fs, cs = co * ho * wo, ho * wo
    else:
        ret, fs, cs = out, out.stride(2), out.stride(1)
    _call(_lib.ltxvae_shuf, ret.device, *parts, bias, ret, do, c, h, w, s1, s2, s3, drop, swap, fs, cs)
    return ret


def _upsample(self, x):
    tid = threading.get_ident()
    _, drop_conv, _ = self.temporal_cache_state.get(tid, (None, True, True))
    src = _conv(self.conv, ([_nd(x)], None), False)
    n, d, c, h, w = src[0][0].shape
    s1, s2, s3 = self.stride
    drop = 1 if s1 == 2 and d > 0 and drop_conv else 0
    self.temporal_cache_state[tid] = (None, drop_conv and not drop, False)
    if d == 0:
        return x.new_empty((n, c // (s1 * s2 * s3), 0, h * s2, w * s3))
    return _vw(_shuffle(src, self.stride, drop, 0))


def _plain_conv(m):
    c = m.conv if isinstance(m, CausalConv3d) else None
    return (c is not None and tuple(c.kernel_size) == (3, 3, 3) and tuple(c.stride) == (1, 1, 1) and c.groups == 1
            and tuple(c.dilation) == (1, 1, 1) and tuple(c.padding) == (0, 1, 1) and c.padding_mode == "zeros"
            and c.bias is not None and c.weight.dtype is torch.float32 and c.bias.dtype is torch.float32
            and c.weight.is_cuda and c.bias.is_cuda and not getattr(c, "comfy_cast_weights", False)
            and not getattr(c, "weight_function", None) and not getattr(c, "bias_function", None))


def _plain_res(r):
    return (isinstance(r.norm1, PixelNorm) and isinstance(r.norm2, PixelNorm) and r.norm1.eps == r.norm2.eps == 1e-8
            and not r.inject_noise and not r.timestep_conditioning and r.in_channels == r.out_channels
            and isinstance(r.norm3, torch.nn.Identity) and isinstance(r.conv_shortcut, torch.nn.Identity)
            and _plain_conv(r.conv1) and _plain_conv(r.conv2))


def _eligible(dec, x):
    if not ENABLED or dec.causal or dec.training or dec.timestep_conditioning or x.shape[0] != 1 or not x.is_cuda:
        return False
    if (x.dtype is not torch.float32 or torch.is_grad_enabled() or not isinstance(dec.conv_norm_out, PixelNorm)
            or dec.conv_norm_out.eps != 1e-8 or not isinstance(dec.conv_act, torch.nn.SiLU)
            or not _plain_conv(dec.conv_in) or not _plain_conv(dec.conv_out)):
        return False
    if x.shape[3] * x.shape[4] % 4:   # the mean adds up in another order there
        return False
    for b in dec.up_blocks:
        if isinstance(b, cva.UNetMidBlock3D):
            if b.timestep_conditioning or not all(_plain_res(r) for r in b.res_blocks):
                return False
        elif not isinstance(b, cva.DepthToSpaceUpsample) or b.residual or not _plain_conv(b.conv):
            return False
    return True


_on = threading.local()


def _install():
    _load()
    try:
        _w32_load()
    except (OSError, AttributeError) as e:
        logging.warning("ltx_vae_fast: MIOpen's convolutions stay (%s)", e)
    o_fwd, o_run = cva.Decoder.forward, cva.Decoder.run_up
    o_res, o_up = cva.ResnetBlock3D.forward, cva.DepthToSpaceUpsample.forward

    def forward(self, sample, timestep=None, output_buffer=None):
        if not _eligible(self, sample):
            return o_fwd(self, sample, timestep=timestep, output_buffer=output_buffer)
        _on.v = True
        try:
            buf = output_buffer
            if buf is None:
                buf = torch.empty(self.decode_output_shape(sample.shape), dtype=sample.dtype, device=sample.device)
            return o_fwd(self, sample, timestep=timestep, output_buffer=buf)
        finally:
            _on.v = False

    def run_up(self, idx, sample_ref, ended, tss, st, ck, output_buffer, output_offset, max_chunk_size):
        if not getattr(_on, "v", False) or idx < len(self.up_blocks):
            return o_run(self, idx, sample_ref, ended, tss, st, ck, output_buffer, output_offset, max_chunk_size)
        x = _nd(sample_ref[0])
        sample_ref[0] = None
        if ended:
            cva.mark_conv3d_ended(self.conv_out)
        src = _conv(self.conv_out, ([x], None), True)
        t = src[0][0].shape[1]
        if t == 0:
            return
        o, p = output_buffer[:, :, output_offset[0]:output_offset[0] + t], self.patch_size
        if o.device == x.device and output_buffer.is_contiguous():
            _shuffle(src, (1, p, p), 0, 1, o)
        else:
            o.copy_(cva.unpatchify(_vw(_sum(src)), patch_size_hw=p, patch_size_t=1))
        output_offset[0] += t

    def res_forward(self, input_tensor, causal=True, timestep=None):
        if getattr(_on, "v", False):
            return _resnet(self, input_tensor)
        return o_res(self, input_tensor, causal=causal, timestep=timestep)

    def up_forward(self, x, causal=True, timestep=None):
        if getattr(_on, "v", False):
            return _upsample(self, x)
        return o_up(self, x, causal=causal, timestep=timestep)

    import comfy.sd
    for name in ("decode", "decode_tiled"):
        orig = getattr(comfy.sd.VAE, name)

        def decode(self, *a, _orig=orig, **kw):
            try:
                return _orig(self, *a, **kw)
            finally:
                _wino_w.clear()
        setattr(comfy.sd.VAE, name, decode)
    cva.Decoder.forward, cva.Decoder.run_up = forward, run_up
    cva.ResnetBlock3D.forward, cva.DepthToSpaceUpsample.forward = res_forward, up_forward


if os.environ.get("LTX_VAE_FAST", "1") == "1":
    try:
        _install()
        logging.info("ltx_vae_fast: LTX video decoder with merged kernels between the convolutions")
    except (OSError, AttributeError) as e:
        logging.warning("ltx_vae_fast: not active (%s)", e)
