"""qwen_edit_encode: TextEncodeQwenImage21 without the work nobody reads.

1. The node encodes the negative prompt too, with a second full pass of the vision tower and the language model over the
   reference picture. At cfg 1 the sampler never reads it. Here the negative is encoded when something first reads it, and
   comfy.samplers.sample gets the positive in its place when cfg is 1 and the negative is still unread.
2. The vision features and the VAE latent of a reference picture are remembered by content (the last QWEN_EDIT_MEMO, 4), so
   another prompt for the same photo skips both.
The values are the stock ones. QWEN_EDIT_ENCODE=0 disables all of it.
"""
import collections
import hashlib
import logging
import math
import os
import threading

import torch

import comfy.samplers
import comfy.sd
import comfy.text_encoders.qwen3vl as qwen3vl
import node_helpers
import nodes
from comfy_api.latest import io

NODE_CLASS_MAPPINGS = {}
MEMO = int(os.environ.get("QWEN_EDIT_MEMO", "4"))
stats = collections.Counter()
_tls = threading.local()


class LazyCond:
    """A conditioning list that is computed at the first read. Not a list: ComfyUI's cache sizing walks through lists."""

    def __init__(self, fn):
        self._fn, self._value, self._lock = fn, None, threading.Lock()

    def unread(self):
        return self._fn is not None

    def get(self):
        with self._lock:
            if self._fn is not None:
                stats["negative encoded"] += 1
                self._value = self._fn()
                self._fn = None
        return self._value

    def __iter__(self):
        return iter(self.get())

    def __len__(self):
        return len(self.get())

    def __getitem__(self, i):
        return self.get()[i]

    def __add__(self, other):
        return self.get() + list(other)

    def __radd__(self, other):
        return list(other) + self.get()

    def copy(self):
        return self.get().copy()


def _digest(t):
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest(), tuple(t.shape), str(t.dtype)


def _tree(v, fn):
    if torch.is_tensor(v):
        return fn(v)
    if isinstance(v, (list, tuple)):
        return type(v)(_tree(x, fn) for x in v)
    return v


def _memo(owner, key, make):
    """make()'s tensors, remembered in host memory on the module that made them (so they go when it goes)."""
    if MEMO <= 0:
        return make()
    store = owner.__dict__.setdefault("_qwen_edit_memo", collections.OrderedDict())
    hit = store.get(key)
    if hit is not None:
        store.move_to_end(key)
        stats["remembered"] += 1
        return _tree(hit[0], lambda t, d=iter(hit[1]): t.to(next(d), copy=True))
    out = make()
    devices = []
    store[key] = (_tree(out, lambda t: (devices.append(t.device), t.detach().to("cpu", copy=True))[1]), devices)
    while len(store) > MEMO:
        store.popitem(last=False)
    return out


class _Clip:
    """The node's clip: the first encode runs, the second is only written down."""

    def __init__(self, clip):
        self._clip, self.later, self._n = clip, None, 0

    def __getattr__(self, name):
        return getattr(self._clip, name)

    def encode_from_tokens_scheduled(self, tokens, *a, **k):
        self._n += 1
        if self._n == 1:
            return self._clip.encode_from_tokens_scheduled(tokens, *a, **k)
        clip = self._clip
        self.later = lambda: clip.encode_from_tokens_scheduled(tokens, *a, **k)
        return []


class _Vae:
    def __init__(self, vae):
        self._vae = vae

    def __getattr__(self, name):
        return getattr(self._vae, name)

    def encode(self, pixels):
        v = self._vae
        return _memo(v.first_stage_model, (_digest(pixels), str(v.patcher.patches_uuid)), lambda: v.encode(pixels))


# ComfyUI loads comfy_extras by path: the registered class is not the one an import gives
_node = nodes.NODE_CLASS_MAPPINGS.get("TextEncodeQwenImage21")
_orig_execute = _node.execute.__func__ if _node is not None else None


def _execute(cls, clip, prompt, negative_prompt, vae=None, resolution=1024, images=None):
    c = _Clip(clip)
    out = _orig_execute(cls, c, prompt, negative_prompt, _Vae(vae) if vae is not None else None, resolution, images)
    positive, negative, latent = out.args
    if c.later is None or c._n != 2 or negative != []:
        raise RuntimeError("qwen_edit_encode: TextEncodeQwenImage21 changed; set QWEN_EDIT_ENCODE=0")
    refs = positive[0][1].get("reference_latents")

    def make():
        cond = c.later()
        return node_helpers.conditioning_set_values(cond, {"reference_latents": refs}, append=True) if refs else cond
    return io.NodeOutput(positive, LazyCond(make), latent)


_orig_preprocess = qwen3vl.Qwen3VL.preprocess_embed
_orig_encode = comfy.sd.CLIP.encode_from_tokens


def _encode_from_tokens(self, *a, **k):
    prev = getattr(_tls, "uuid", None)
    _tls.uuid = str(self.patcher.patches_uuid)
    try:
        return _orig_encode(self, *a, **k)
    finally:
        _tls.uuid = prev


def _preprocess_embed(self, embed, device):
    uuid = getattr(_tls, "uuid", None)
    if embed.get("type") != "image" or uuid is None or not torch.is_tensor(embed.get("data")):
        return _orig_preprocess(self, embed, device)
    key = (_digest(embed["data"]), uuid, str(device))

    def make():
        merged, extra = _orig_preprocess(self, embed, device)
        return [merged, extra["grid"], extra["deepstack"]]
    merged, grid, deepstack = _memo(self.visual, key, make)
    return merged, {"grid": grid, "deepstack": deepstack}


_orig_sample = comfy.samplers.sample


def _sample(model, noise, positive, negative, cfg, device, sampler, *a, **k):
    if isinstance(negative, LazyCond) and negative.unread():
        name = getattr(getattr(sampler, "sampler_function", None), "__name__", "cfg_pp")
        if (math.isclose(cfg, 1.0) and not model.model_options.get("disable_cfg1_optimization", False)
                and "cfg_pp" not in name):   # the cfg_pp samplers read the negative at cfg 1 too
            stats["negative skipped"] += 1
            negative = positive
    return _orig_sample(model, noise, positive, negative, cfg, device, sampler, *a, **k)


if os.environ.get("QWEN_EDIT_ENCODE", "1") == "1" and _node is not None:
    _node.execute = classmethod(_execute)
    qwen3vl.Qwen3VL.preprocess_embed = _preprocess_embed
    comfy.sd.CLIP.encode_from_tokens = _encode_from_tokens
    comfy.samplers.sample = _sample
    logging.info("qwen_edit_encode: the negative is encoded only when read; %d reference pictures remembered", MEMO)
