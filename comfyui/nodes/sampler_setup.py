"""sampler_setup: at cfg 1 the model's preparation of the negative prompt is left out, as no step reads it.

For LTX-2.5 that is eight transformer blocks for video and eight for sound before every sampler, mostly streamed from RAM.
Here it is written down and computed, the stock way, if something reads it after all. Only for the plain guiders with every
scale exactly 1 and without wrappers, hooks, sampler functions, masks or control; anything else takes the stock path. The
prompt itself is still encoded by its node. SAMPLER_SETUP=0 disables.
"""
import contextvars
import logging
import os

import comfy.samplers

NODE_CLASS_MAPPINGS = {}
GUIDERS = {"CFGGuider": ("cfg",), "Guider_LTXAVDualCFG": ("video_cfg", "audio_cfg", "cfg")}
stats = {"left out": 0, "read after all": 0}
_lazy = contextvars.ContextVar("sampler_setup_lazy", default=False)


class LaterConds(dict):
    """A cond's model_conds, completed by ``fn`` at the first look inside."""

    def __init__(self, known, fn):
        super().__init__(known)
        self._fn = fn

    def _now(self):
        fn, self._fn = self._fn, None
        if fn is not None:
            stats["read after all"] += 1
            super().update(fn())

    def copy(self):
        self._now()
        return dict(self)

    def __reduce__(self):
        self._now()
        return (dict, (dict(self),))

    __copy__ = copy


def _first(name):
    plain = getattr(dict, name)

    def f(self, *a, **k):
        if self.__dict__.get("_fn") is not None:
            self._now()
        return plain(self, *a, **k)
    f.__name__ = name
    return f


for _n in ("__getitem__", "__setitem__", "__delitem__", "__contains__", "__iter__", "__len__", "__eq__", "__ne__", "__or__", "__ror__", "__ior__",
           "__repr__", "__reversed__", "get", "items", "keys", "values", "pop", "popitem", "update", "setdefault", "clear"):
    setattr(LaterConds, _n, _first(_n))


def _unread(guider):
    """Nothing reads the negative prompt in any step of this run, as far as can be seen beforehand."""
    scales = GUIDERS.get(type(guider).__name__)
    if scales is None or any(getattr(guider, n, None) != 1.0 for n in scales) or not guider.conds.get("positive") or set(guider.conds) != {"positive", "negative"}:
        return False
    if type(guider).__name__ == "CFGGuider" and type(guider) is not comfy.samplers.CFGGuider:
        return False
    if any(n in guider.__dict__ for n in ("predict_noise", "outer_predict_noise", "inner_sample")):
        return False
    o = guider.model_options
    if (any(o.get(n) for n in ("disable_cfg1_optimization", "sampler_cfg_function", "sampler_calc_cond_batch_function", "sampler_pre_cfg_function",
                               "sampler_post_cfg_function", "context_handler", "multigpu_clones", "registered_hooks", "denoise_mask_function"))):
        return False
    t = o.get("transformer_options", {})
    for kind in ("wrappers", "callbacks"):
        for d in (t.get(kind, {}), getattr(guider.model_patcher, kind, {})):
            if any(fns for by_key in d.values() for fns in by_key.values()):
                return False
    extra = ("control", "gligen", "area", "mask", "hooks", "default", "start_percent", "end_percent", "timestep_start", "timestep_end")
    return not any(c.get(n) is not None for cs in guider.conds.values() for c in cs for n in extra)


def _install():
    inner, encode = comfy.samplers.CFGGuider.inner_sample, comfy.samplers.encode_model_conds

    def inner_sample(self, noise, latent_image, device, sampler, *a, **k):
        fn = getattr(getattr(sampler, "sampler_function", None), "__name__", "cfg_pp")   # cfg_pp samplers want both predictions
        token = _lazy.set("cfg_pp" not in fn and _unread(self))
        try:
            return inner(self, noise, latent_image, device, sampler, *a, **k)
        finally:
            _lazy.reset(token)

    def encode_model_conds(model_function, conds, noise, device, prompt_type, **kwargs):
        if prompt_type != "negative" or not _lazy.get():
            return encode(model_function, conds, noise, device, prompt_type, **kwargs)
        for t, c in enumerate(conds):
            later = c.copy()
            later["model_conds"] = LaterConds(c["model_conds"], lambda c=c: encode(model_function, [c], noise, device, prompt_type, **kwargs)[0]["model_conds"])
            conds[t] = later
            stats["left out"] += 1
        return conds

    comfy.samplers.CFGGuider.inner_sample = inner_sample
    comfy.samplers.encode_model_conds = encode_model_conds


if os.environ.get("SAMPLER_SETUP", "1") == "1":
    _install()
    logging.info("sampler_setup: at cfg 1 the negative prompt is prepared only when read")
