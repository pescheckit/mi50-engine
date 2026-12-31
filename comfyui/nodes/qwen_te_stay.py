"""qwen_te_stay: Qwen-Image 2.1's text encoder, transformer and VAE stay on one 32 GB card together.

Stock, a new prompt moves 7 GB of the text encoder back to the card and off again (1.5 s). Two causes, two changes:
1. Parts of the text encoder that encoding a prompt does not need on the card stay in RAM: lm_head (1.16 GiB, only for
   writing text), the token table (1.16 GiB; the rows of the prompt are looked up in RAM) and the vision tower (1.1 GiB;
   on the card only while it looks at a photo). Text generation or a LoRA on one of them puts them back.
2. ComfyUI's memory estimates are 2-9 times what the models use. The first picture of a size runs with the stock ones, and
   its VAE decode with the text encoder off the card, because MIOpen's search for a new size needs far more memory than the
   decode. The peak is measured, and from the second picture on the room made is that peak x 1.4 + 0.6 GB, at least
   QWEN_TE_STAY_FREE_GB (3), counted in memory the driver has free. Text layers leave the card when there is less.
A VAE that runs out of memory anyway tries once more without the text encoder before ComfyUI falls back to tiles, which
would change the picture, and makes 1 GB more room for that size from then on.
Weights and arithmetic are the stock ones. QWEN_TE_STAY=0 disables all of it.
"""
import functools
import logging
import os
import threading
import weakref

import torch

import comfy.model_management as mm
import comfy.model_patcher
import comfy.sampler_helpers
import comfy.samplers
import comfy.sd

NODE_CLASS_MAPPINGS = {}
GB = 1024 ** 3
FLOOR = float(os.environ.get("QWEN_TE_STAY_FREE_GB", "3")) * GB
LEAVE = float(os.environ.get("QWEN_TE_STAY_LEAVE_GB", "0.5")) * GB   # for the driver during a VAE run
_peaks = {}   # what ran -> bytes it took on top of the weights, the last time
_more = {}    # what ran -> bytes added after it ran out with the room made (fragmentation differs per size)
_tls = threading.local()


# --- the parts that stay in RAM ----------------------------------------------------------------------------------------

def _parts(te):
    """(name, module) of the parts, or None when this is not the model we know."""
    t = te.qwen3vl_8b.transformer
    parts = [("qwen3vl_8b.transformer.model.lm_head", t.model.lm_head),
             ("qwen3vl_8b.transformer.model.embed_tokens", t.model.embed_tokens),
             ("qwen3vl_8b.transformer.visual", t.visual)]
    for _, part in parts:
        for m in part.modules():
            if next(m.parameters(recurse=False), None) is not None and not hasattr(m, "comfy_cast_weights"):
                return None   # its forward would not fetch the weights itself
    return parts


def _lookup(weight, input, out_dtype=None):
    x = torch.nn.functional.embedding(input.cpu(), weight).to(input.device)
    return x if out_dtype is None else x.to(dtype=out_dtype)


def _look(visual, *a, **k):
    """The vision tower's forward: its weights are on the card for as long as it runs."""
    device = a[0].device
    params = [p for p in visual.parameters() if p.device.type == "cpu"]
    if not mm.is_device_cuda(device) or not params:
        return type(visual).forward(visual, *a, **k)
    # its attention grows with the square of the patches: 1.13 GB for 1024x1024 (4096), 3.2 GB for 1328x1328
    room = sum(p.nbytes for p in params) + (1.7 * (a[0].shape[0] / 4096) ** 2 + 0.6) * GB
    if torch.cuda.mem_get_info(device)[0] < room:
        torch.cuda.empty_cache()
        te = _encoder(device)
        mm.free_memory(room, device, keep_loaded=[te] if te is not None else [])
        torch.cuda.empty_cache()
    homes = [p.data for p in params]
    try:
        for p in params:
            p.data = p.data.to(device)
        return type(visual).forward(visual, *a, **k)
    finally:
        for p, h in zip(params, homes):
            p.data = h


def _stay(fn, recurse=True):
    """In place of a part's _apply: .to() of the whole model leaves it where it is."""


def _patched(patcher, parts):
    return any(k.startswith(n + ".") for k in list(patcher.patches) + list(patcher.weight_wrapper_patches) for n, _ in parts)


def _park(clip):
    patcher, te = clip.patcher, clip.cond_stage_model
    state = te.__dict__.get("_te_stay")
    if state is None:
        if (type(te).__name__ != "QwenImage21TEModel_" or patcher.is_dynamic() or patcher.loaded_size() > 0
                or not mm.is_device_cuda(patcher.load_device)):
            return
        parts = _parts(te)
        if parts is None or _patched(patcher, parts) or any(p.device.type != "cpu" for _, m in parts for p in m.parameters()):
            te.__dict__["_te_stay"] = {}
            return
        full = mm.module_size(te)
        size = sum(mm.module_size(m) for _, m in parts)
        state = te.__dict__["_te_stay"] = {"parts": parts, "ids": {id(x) for _, m in parts for x in m.modules()},
                                           "size": full - size, "full": full, "cast": []}
        for _, part in parts:
            part._apply = _stay
            for m in part.modules():
                if hasattr(m, "comfy_cast_weights"):
                    state["cast"].append((m, m.__dict__.get("comfy_cast_weights")))
                    m.comfy_cast_weights = True
        embed = parts[1][1]
        embed.forward = functools.partial(_lookup, embed.weight)
        visual = weakref.ref(parts[2][1])   # no reference cycle: the model must go when its last user goes
        parts[2][1].forward = lambda *a, **k: _look(visual(), *a, **k)
        logging.info("qwen_te_stay: %.2f of %.2f GB of the text encoder stay in RAM", size / GB, full / GB)
    if state:
        if _patched(patcher, state["parts"]):
            _unpark(clip)
        else:
            patcher.size = state["size"]


def _unpark(clip):
    te = clip.cond_stage_model
    state = te.__dict__.get("_te_stay")
    if not state:
        te.__dict__["_te_stay"] = {}
        return
    for i in range(len(mm.current_loaded_models) - 1, -1, -1):
        loaded = mm.current_loaded_models[i]
        if loaded.model is not None and loaded.model.model is te:
            loaded.model_unload()
            mm.current_loaded_models.pop(i)
            loaded.model.size = state["full"]
    te.__dict__["_te_stay"] = {}
    for _, part in state["parts"]:
        del part.__dict__["_apply"]
    for _, part in state["parts"][1:]:
        del part.__dict__["forward"]
    for m, old in state["cast"]:
        if old is None:
            m.__dict__.pop("comfy_cast_weights", None)
        else:
            m.comfy_cast_weights = old
    clip.patcher.size = state["full"]
    logging.info("qwen_te_stay: the whole text encoder goes to the card again")


_orig_load_list = comfy.model_patcher.ModelPatcher._load_list


def _load_list(self, *a, **k):
    out = _orig_load_list(self, *a, **k)
    state = self.model.__dict__.get("_te_stay")
    return [x for x in out if id(x[-2]) not in state["ids"]] if state else out


_orig_load_model = comfy.sd.CLIP.load_model
_orig_generate = comfy.sd.CLIP.generate


def _load_model(self, *a, **k):
    _park(self)
    return _orig_load_model(self, *a, **k)


def _generate(self, *a, **k):
    if type(self.cond_stage_model).__name__ == "QwenImage21TEModel_":
        _unpark(self)
    return _orig_generate(self, *a, **k)


# --- room for the transformer and the VAE ------------------------------------------------------------------------------

def _encoder(device):
    """The loaded text encoder on this card, if its parts stay in RAM."""
    for m in mm.current_loaded_models:
        if m.model is not None and m.device == device and m.model.model.__dict__.get("_te_stay") and m.model.loaded_size() > 0:
            return m
    return None


def _others(device, te):
    return [m for m in mm.current_loaded_models if m is not te]


def _make_room(device, need):
    """Take text layers off the card until the driver has ``need`` bytes free. Returns False without an encoder there."""
    te = _encoder(device)
    if te is None:
        return False
    if torch.cuda.mem_get_info(device)[0] < need:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(device)[0]
        if free < need:
            # free_memory counts cached memory as free; what the driver can't have back is not
            cached = mm.get_free_memory(device) - free
            mm.free_memory(need + cached, device, keep_loaded=_others(device, te))
            torch.cuda.empty_cache()
    return True


def _need(key):
    peak = _peaks.get(key)
    return None if peak is None else max(FLOOR, peak * 1.4 + 0.6 * GB) + _more.get(key, 0)   # 1024x1024 decode: peak 2.35, fits from 3.15 GB free


class _Measure:
    """Remembers the peak of what runs inside, on top of what was allocated before. With ``leave``, PyTorch gives cached
    blocks back when the driver has that many bytes left, not at 0: HIP allocates there too (code, scratch)."""

    def __init__(self, key, device, leave=0):
        self.key, self.device, self.leave = key, device, leave

    def __enter__(self):
        if self.leave:
            free, total = torch.cuda.mem_get_info(self.device)
            most = free + torch.cuda.memory_reserved(self.device) - self.leave
            torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.1, most / total)), self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self.before = torch.cuda.memory_allocated(self.device)

    def __exit__(self, exc, *_):
        if self.leave:
            torch.cuda.set_per_process_memory_fraction(1.0, self.device)
        if exc is None:
            _peaks[self.key] = torch.cuda.max_memory_allocated(self.device) - self.before
        else:
            _peaks.pop(self.key, None)


_orig_estimate = comfy.sampler_helpers.estimate_memory
_orig_inner = comfy.samplers.CFGGuider.inner_sample


def _estimate_memory(model, noise_shape, conds):
    stock = _orig_estimate(model, noise_shape, conds)
    _tls.sampling = None
    device = model.load_device
    if type(model.model).__name__ != "QwenImage21" or not mm.is_device_cuda(device):
        return stock
    dm = model.model.diffusion_model
    try:
        # the prompt's and the photos' keys and values are kept for the whole run, so their length counts
        lengths = [(c["cross_attn"].shape[0], c["cross_attn"].shape[1],
                    tuple(tuple(r.shape) for r in c.get("reference_latents") or ())) for cs in conds.values() for c in cs]
        shapes = tuple(sorted((b, n // 256, refs) for b, n, refs in lengths))
        rows = sum(b * (n + sum(r[-2] * r[-1] for r in refs)) for b, n, refs in lengths)
        kept = 2 * len(dm.transformer_blocks) * rows * dm.inner_dim * mm.dtype_size(model.model.get_dtype_inference())
    except (KeyError, AttributeError, TypeError):
        return stock
    key = ("sampling", str(device), tuple(noise_shape), shapes, str(model.patches_uuid) if model.patches else "")
    _tls.sampling = key
    need = _need(key)
    if need is None:
        return stock
    # they go to RAM, which makes every step slower, unless 4 x their size is free (select_prefix_cache)
    need = max(need, 4 * kept + GB)
    if need >= stock[0]:
        return stock
    # what of the transformer still has to come to the card needs room as well
    if not _make_room(device, need + model.model_size() - model.loaded_size()):
        return stock
    return need - mm.extra_reserved_memory(), need - mm.extra_reserved_memory()


def _inner_sample(self, *a, **k):
    key, _tls.sampling = getattr(_tls, "sampling", None), None
    if key is None:
        return _orig_inner(self, *a, **k)
    with _Measure(key, self.model_patcher.load_device):
        return _orig_inner(self, *a, **k)


class _Vae:
    """VAE.decode or VAE.encode, with the text encoder making room first."""

    def __init__(self, name):
        self.name, self.orig = name, getattr(comfy.sd.VAE, name)

    def run(self, vae, pixels, *a, **k):
        device = vae.device
        model = vae.first_stage_model
        if not mm.is_device_cuda(device) or _encoder(device) is None or self.name in model.__dict__:
            return self.orig(vae, pixels, *a, **k)
        key = (self.name, str(device), type(model).__name__, str(vae.vae_dtype), tuple(pixels.shape))
        need, inner = _need(key), getattr(model, self.name)
        weights = vae.patcher.model_size() - vae.patcher.loaded_size()
        _make_room(device, 1e15 if need is None else need + weights)

        def once_more(*a, **k):
            try:
                with _Measure(key, device, LEAVE):
                    return inner(*a, **k)
            except Exception as e:
                mm.raise_non_oom(e)
                if _encoder(device) is None:
                    raise
            _more[key] = _more.get(key, 0) + GB
            logging.warning("qwen_te_stay: VAE %s ran out of memory, once more without the text encoder", self.name)
            _make_room(device, 1e15)
            with _Measure(key, device, LEAVE):
                return inner(*a, **k)

        setattr(model, self.name, once_more)
        try:
            return self.orig(vae, pixels, *a, **k)
        finally:
            delattr(model, self.name)

    def method(self):
        def call(vae, pixels, *a, **k):
            return self.run(vae, pixels, *a, **k)
        call.__name__ = self.name
        return call


if os.environ.get("QWEN_TE_STAY", "1") == "1" and torch.cuda.is_available():
    comfy.model_patcher.ModelPatcher._load_list = _load_list
    comfy.sd.CLIP.load_model = _load_model
    comfy.sd.CLIP.generate = _generate
    comfy.sampler_helpers.estimate_memory = _estimate_memory
    comfy.samplers.CFGGuider.inner_sample = _inner_sample
    comfy.sd.VAE.decode = _Vae("decode").method()
    comfy.sd.VAE.encode = _Vae("encode").method()
    logging.info("qwen_te_stay: on, at least %.1f GB kept free", FLOOR / GB)
