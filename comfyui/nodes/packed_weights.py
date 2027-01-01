"""Linear weights in the layout patch 13's fp16 GEMM reads, and q, k and v in one GEMM (patch 18). Same bits everywhere.

A bf16 model computed in fp16 converts every weight to fp16 and then repacks it, at every call. Three steps away from that:
- PACK_CONVERT: one kernel converts while it repacks. Nothing stays on the card, any plain bf16 weight, LoRA-patched too.
- PACKED_WEIGHTS: the blocks of Qwen-Image 2.1 stay packed on the card, instead of their bf16 weights (0.4 % larger), from
  the first sampling run after a load until they are unloaded. Only weights whose original is still in RAM or in the file
  (mi50_fast_load.home), so nothing has to be converted back. The parameter then points at one NaN that is expanded to the
  weight's shape and dtype: sizes still add up, and whoever reads it by mistake sees it. Unloading points it at the
  original as always; LoRA patches, hooks and state dicts get the real weight back first. Calls with fewer rows than patch
  13 takes (a short prompt's prefix) unpack the fp16 weight and take the same path as before.
- FUSED_QKV: to_q, to_k and to_v of Qwen-Image 2.1 in one dispatch: x repacked once, and shared by more waves.

The last two are off when image_split2 spreads a picture over cards (IMAGE_SPLIT_DEVICE): it copies the weights itself and
runs a block from several threads. PACK_CONVERT=0, PACKED_WEIGHTS=0, FUSED_QKV=0 disable. For A/B tests a file
/tmp/packed_weights.off, read at the start of every sampling run, names what to leave out (convert keep qkv block; empty: all). "block" is nodes/fused_block.py, which needs the packed weights.
"""
import ctypes
import logging
import os
import sys
import time

import torch

NODE_CLASS_MAPPINGS = {}
_SPLIT = bool(os.environ.get("IMAGE_SPLIT_DEVICE", "").strip())
_ENV = {name for name, var in (("convert", "PACK_CONVERT"), ("keep", "PACKED_WEIGHTS"), ("qkv", "FUSED_QKV"), ("block", "FUSED_BLOCK"))
        if os.environ.get(var, "1") != "0" and not (_SPLIT and name != "convert")}
OFF_FILE = "/tmp/packed_weights.off"
on = set(_ENV)
stats = {"packed": 0, "converted": 0, "unpacked": 0, "qkv": 0, "restored": 0}


def _switches():
    global on
    off = set()
    if os.path.exists(OFF_FILE):
        with open(OFF_FILE) as f:
            off = set(f.read().split()) or set(_ENV)
    on = _ENV - off


_mod = None


def _gemm():
    """GPU-Tuning's f16_gemm module when its library has patch 18, else False."""
    global _mod
    if _mod is None:
        _mod = False
        for name, m in list(sys.modules.items()):
            if name.endswith("kernels.hip.f16_gemm") and hasattr(m, "SG_ROWS"):
                lib = m._load()
                if lib is not None and hasattr(lib, "gfx906_f16_gemm_sg_p"):
                    lib.gfx906_f16_pack_w.restype = lib.gfx906_f16_gemm_sg_p.restype = ctypes.c_int
                    lib.gfx906_f16_pack_w_gate.restype = ctypes.c_int
                    lib.gfx906_f16_pack_w_gate.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
                    lib.gfx906_f16_pack_w.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
                    lib.gfx906_f16_gemm_sg_p.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
                    _mod = m
                    break
        if not _mod:
            logging.warning("packed_weights: no kernel with patch 18, not active")
    return _mod


def _stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _pack(w, gate=False):
    """A bf16 or fp16 weight [N, K] on the current card -> patch 13's layout. gate: a [gate; up] weight, packed as 64 gates, 64
    ups, 64 gates, ..., so that one wave has both (fused_block)."""
    lib = _gemm()._LIB
    n, k = w.shape
    pw = torch.empty(lib.gfx906_f16_gemm_sg_w_bytes(1, n, k), device=w.device, dtype=torch.uint8)
    rc = (lib.gfx906_f16_pack_w_gate if gate else lib.gfx906_f16_pack_w)(w.data_ptr(), pw.data_ptr(), n, k, int(w.dtype is torch.bfloat16), _stream())
    if rc != 0:
        raise RuntimeError(f"packed_weights: repacking failed ({rc})")
    return pw


def _unpack(pw, n, k, gate=False):
    """The fp16 weight again: [N/128][K/8 and padding][2][64 lanes][8] -> [N, K]. The buffer has room to read ahead behind that."""
    steps = (k // 8 + 1) // 2 * 2 + 2
    t = pw.view(torch.float16)[:n * steps * 8].view(n // 128, steps, 2, 64, 8)[:, :k // 8]
    return t.permute(*((2, 0, 3, 1, 4) if gate else (0, 2, 3, 1, 4))).reshape(n, k)


def _run(x, pws, n, bias=None):
    """x [.., K] times one or three packed weights [N, K]."""
    lib = _gemm()._LIB
    k = x.shape[-1]
    m = x.numel() // k
    out = torch.empty((len(pws), m, n), device=x.device, dtype=torch.float16)
    px = torch.empty(lib.gfx906_f16_gemm_sg_x_bytes(m, n, k), device=x.device, dtype=torch.uint8)
    p = [t.data_ptr() for t in pws] + [None] * (3 - len(pws))
    rc = lib.gfx906_f16_gemm_sg_p(x.data_ptr(), px.data_ptr(), *p, bias.data_ptr() if bias is not None else None, out.data_ptr(),
                                  m, n, k, _stream())
    if rc != 0:
        raise RuntimeError(f"packed_weights: gemm launch failed ({rc})")
    return [t.view(*x.shape[:-1], n) for t in out.unbind(0)]


class _Packed:
    """What a module holds while its weight is packed."""

    def __init__(self, param, pw, nan, gate=False):
        self.param, self.pw, self.ptr, self.gate = param, pw, nan.data_ptr(), gate
        self.home, self.device, self.shape = param._mi50_home, pw.device, tuple(param.shape)

    def __deepcopy__(self, memo):   # the copied module has another Parameter: _held gives that one the original
        return self


def _drop(module, device):
    """Take the packed weight away and give the parameter its original, on ``device``."""
    pk = module.__dict__.pop("_mi50_packed", None)
    p = module.weight
    if pk is None or p is not pk.param and not (p.shape == pk.shape and p.dtype is pk.home.dtype and p.flatten()[:1].isnan().item()):
        return   # set_attr_param put another weight in place; a deep copy of the module has a copy of the NaN instead
    with torch.inference_mode(False):
        p.data = pk.home if device is None or torch.device(device).type == "cpu" else pk.home.to(device)
    stats["restored"] += 1


def _restore(module):
    pk = module.__dict__.get("_mi50_packed")
    if pk is not None:
        _drop(module, pk.device)


def _restore_all(model):
    """All of them, read from the file by several threads as in a load."""
    import comfy.memory_management as cmm
    import comfy.model_management as mm
    held = [m for m in model.modules() if "_mi50_packed" in m.__dict__]
    if not held:
        return
    device = held[0]._mi50_packed.device
    for m in held:
        _drop(m, "cpu")
    torch.cuda.empty_cache()
    staging = mm.weight_staging_bytes(device)
    if staging > 0:
        with mm.reserve_pinned_bytes(staging):
            cmm.move_modules_reading_files(held, device, staging)
    for m in held:
        m.to(device)


def _held(module):
    """The packed weight of a module, or None. Heals a module that something moved without asking."""
    pk = module.__dict__.get("_mi50_packed")
    if pk is None:
        return None
    if module.weight is pk.param and pk.param.data_ptr() == pk.ptr and not module.weight_function:
        return pk
    logging.warning("packed_weights: a packed weight was moved or patched, back to the original")
    _drop(module, pk.device)
    return None


def _plain(module, w):
    """fast_weight_cast's conditions, and the shapes patch 13 takes."""
    return (type(w) in (torch.nn.Parameter, torch.Tensor) and w.dtype is torch.bfloat16 and w.is_cuda and w.dim() == 2
            and w.is_contiguous() and w.numel() >= 65536 and w.shape[0] % 128 == 0 and w.shape[1] % 32 == 0
            and not hasattr(module, "_v") and not module.weight_function
            and getattr(module, "weight_lowvram_function", None) is None and module.comfy_cast_weights)


def _x_ok(mod, x, k):
    return (type(x) is torch.Tensor and x.dtype is torch.float16 and x.is_cuda and x.shape[-1] == k and x.is_contiguous()
            and x.numel() // k >= mod.SG_ROWS and not torch.is_grad_enabled() and not os.path.exists("/tmp/f16_gemm_sg.off"))


def _weight_for(module, x):
    """The packed weight to multiply x with, kept or made now, or None."""
    pk = _held(module)
    if pk is not None:
        return pk.pw if pk.device == x.device else None
    w = module.weight
    if "convert" in on and _plain(module, w) and w.device == x.device:
        stats["converted"] += 1
        return _pack(w)
    return None


def _linear(module, x):
    """The module's result, or None for the stock path."""
    done = module.__dict__.pop("_mi50_done", None)
    if done is not None and done[0] is x:
        return done[1]
    mod = _gemm()
    if not mod or not isinstance(x, torch.Tensor):
        return None
    pk = _held(module)
    if pk is None and "convert" not in on:
        return None
    w, bias = module.weight, module.bias
    if w is None or w.dim() != 2:
        return None
    if _x_ok(mod, x, w.shape[1]) and (bias is None or (type(bias) in (torch.nn.Parameter, torch.Tensor) and not module.bias_function
                                                       and bias.device == x.device)):
        pw = _weight_for(module, x)
        if pw is not None:
            b = None if bias is None else bias.to(torch.float16).contiguous()
            out = _run(x, [pw], w.shape[0], b)[0]
            if pk is not None and pk.gate:   # back to [gates, ups]
                out = out.unflatten(-1, (-1, 2, 64)).transpose(-3, -2).flatten(-3)
            return out
    if pk is None:
        return None
    if x.dtype is not torch.float16 or x.device != pk.device or torch.is_grad_enabled():
        _restore(module)
        return None
    stats["unpacked"] += 1
    w16 = _unpack(pk.pw, *pk.shape, pk.gate)
    out = mod.linear(x, w16, None)
    return torch.nn.functional.linear(x, w16) if out is None else out


def _qkv(attn, x):
    """to_q, to_k and to_v of x in one GEMM, left with the modules for their own forward."""
    mod = _gemm()
    ms = (attn.to_q, attn.to_k, attn.to_v)
    if not mod or any(m.bias is not None or m.weight is None or m.weight.shape != ms[0].weight.shape for m in ms):
        return
    n, k = ms[0].weight.shape
    if n % 128 or not _x_ok(mod, x, k):
        return
    if not all(_held(m) or ("convert" in on and _plain(m, m.weight) and m.weight.device == x.device) for m in ms):
        return
    pws = [_weight_for(m, x) for m in ms]
    if any(p is None for p in pws):
        return
    stats["qkv"] += 1
    for m, out in zip(ms, _run(x, pws, n)):
        m._mi50_done = (x, out)


def pack_model(patcher, rows):
    """Pack the block weights of a loaded Qwen-Image 2.1 that computes in fp16; cheap when they are packed already.

    rows: image tokens of the picture. Below patch 13's threshold every call would unpack (320x320: 0.59 -> 0.64 s a step),
    so such a picture does not pack; one that finds the weights packed uses them, as getting them back costs more."""
    import comfy.ldm.qwen_image21.model as qm
    from comfy import mi50_fast_load
    dm = getattr(patcher.model, "diffusion_model", None)
    if not isinstance(dm, qm.QwenImage21Transformer2DModel) or not _gemm():
        return
    if "keep" not in on or patcher.is_dynamic() or not mi50_fast_load.enabled() or patcher.model.get_dtype_inference() is not torch.float16:
        return _restore_all(dm)
    if getattr(patcher, "hook_patches", None) or rows < _gemm().SG_ROWS:
        return
    todo = [[m for m in b.modules() if isinstance(m, torch.nn.Linear) and "_mi50_packed" not in m.__dict__ and m.bias is None
             and _plain(m, m.weight) and mi50_fast_load.home(m.weight) is not None] for b in dm.transformer_blocks]
    if not any(todo):
        return
    t0, size, n = time.perf_counter(), 0, 0
    try:
        with torch.inference_mode(False), torch.no_grad():
            for i, ms in enumerate(todo):
                for m in ms:
                    p = m.weight
                    with torch.cuda.device(p.device):
                        gate = m is getattr(dm.transformer_blocks[i].img_mlp, "gate_up", None) and "block" in _ENV
                        pw = _pack(p.data, gate)
                        nan = torch.full((1,), float("nan"), dtype=p.dtype, device=p.device)
                    m._mi50_packed = _Packed(p, pw, nan, gate)
                    p.data = nan.expand(p.shape)
                    size, n = size + pw.nbytes, n + 1
                if i % 4 == 3:   # the packed size needs other blocks than the weights had: give those back, or 13 GB stays cached
                    torch.cuda.empty_cache()
    except torch.OutOfMemoryError:   # every weight is whole: packed or not
        logging.warning("packed_weights: no room to pack all weights")
    torch.cuda.empty_cache()
    stats["packed"] += n
    logging.info("packed_weights: %d weights, %.1f GB, packed in %.2f s", n, size / 2 ** 30, time.perf_counter() - t0)


def _install():
    import comfy.ldm.qwen_image21.model as qm
    import comfy.model_patcher
    import comfy.ops
    import comfy.sampler_helpers
    from comfy import mi50_fast_load

    cls = comfy.ops.disable_weight_init.Linear
    stock = cls.forward

    def forward(self, *args, **kwargs):
        if len(args) == 1 and not kwargs:
            out = _linear(self, args[0])
            if out is not None:
                comfy.ops.run_every_op()
                return out
        else:
            _restore(self)
        return stock(self, *args, **kwargs)

    for a in ("_gfx906_f16",):   # GPU-Tuning's own mark, when it came first
        if hasattr(stock, a):
            setattr(forward, a, getattr(stock, a))
    cls.forward = forward

    attention = qm.Attention.forward

    def attention_forward(self, x, *args, **kwargs):
        if "qkv" not in on:
            return attention(self, x, *args, **kwargs)
        try:
            _qkv(self, x)
            return attention(self, x, *args, **kwargs)
        finally:
            for m in (self.to_q, self.to_k, self.to_v):
                m.__dict__.pop("_mi50_done", None)

    qm.Attention.forward = attention_forward

    prepare = comfy.sampler_helpers.prepare_sampling

    def prepare_sampling(model, noise_shape, *args, **kwargs):
        _switches()
        result = prepare(model, noise_shape, *args, **kwargs)
        pack_model(model, noise_shape[-2] * noise_shape[-1])
        return result

    comfy.sampler_helpers.prepare_sampling = prepare_sampling

    go_home = mi50_fast_load.go_home

    def go_home_packed(module, device_to):
        if device_to is not None:
            for m in module.modules():
                if "_mi50_packed" in m.__dict__:
                    _drop(m, device_to)
        return go_home(module, device_to)

    mi50_fast_load.go_home = go_home_packed

    mp = comfy.model_patcher.ModelPatcher

    def restore_key(patcher, key):
        name = key.rpartition(".")[0]
        try:
            _restore(comfy.utils.get_attr(patcher.model, name))
        except AttributeError:
            pass

    def before_key(name, wanted):
        fn = getattr(mp, name)

        def call(self, *args, **kwargs):
            for key in wanted(self, *args, **kwargs):
                restore_key(self, key)
            return fn(self, *args, **kwargs)
        setattr(mp, name, call)

    before_key("patch_weight_to_device", lambda self, key, device_to=None, inplace_update=False, return_weight=False, force_cast=False:
               [key] if key in self.patches or force_cast or return_weight else [])
    before_key("patch_hook_weight_to_device", lambda self, hooks, combined_patches, key, *a, **k: [key] if key in combined_patches else [])

    for name in ("model_state_dict", "model_state_dict_for_saving"):
        def wrap(fn):
            def call(self, *args, **kwargs):
                _restore_all(self.model)
                return fn(self, *args, **kwargs)
            return call
        setattr(mp, name, wrap(getattr(mp, name)))


if _ENV:
    try:
        _install()
        logging.info("packed_weights: %s", ", ".join(sorted(_ENV)))
    except Exception as e:  # never block startup
        logging.warning("packed_weights: not active (%s)", e)
