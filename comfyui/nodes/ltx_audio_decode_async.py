"""ltx_audio_decode_async: LTX-2.5's audio VAE decode runs at the same time as the video VAE decode, on its own card.

In the LTX graph both decodes become ready together (after LTXVSeparateAVLatent) and ComfyUI runs them one after the
other: the tiled video decode on the transformer's card (~12.5 s for the small clip), then the audio VAE and vocoder
(~5-6 s) on the second card, which idles meanwhile. Here `LTXVAudioVAEDecode.execute` is a coroutine: ComfyUI starts
async nodes first, so the audio decode is started, its model is loaded on the calling thread exactly as VAE.decode would
load it, and the decode itself (the unchanged node code) then runs in a worker thread while ComfyUI goes on with the
video decode. Same model, same card, same kernels, so the waveform is bit-identical; only the two decodes overlap.

While the worker runs, its model is added to `keep_loaded` of every `free_memory` call, so the video side can never
unload it mid-decode, and the worker's own `load_models_gpu` call is skipped (the model was loaded just before).
Only when the audio VAE sits on another card than ComfyUI's main device (the LTX workflows put it on cuda:1);
LTX_AUDIO_ASYNC=1 enables, =force overlaps on one card too, 0 (default) disables.

Thread safety: ComfyUI's model management (current_loaded_models, LoadedModel.real_model) is not thread-safe. The
first version raced: the worker's VAE.decode went through MultiGPU's patched load_models_gpu (it wraps ours, so the
skip below never ran), whose free_memory unloads set LoadedModel.real_model = None on entries still in the list,
while the main thread's cleanup_models_gc called real_model() on them ("'NoneType' object is not callable").
Now (1) every model-management entry point that reads or changes current_loaded_models (load_models_gpu,
free_memory, cleanup_models_gc, cleanup_models, unload_all_models, unload_model_and_clones, loaded_models) is wrapped,
outermost, in one re-entrant lock, installed when the node first runs so MultiGPU's patches sit inside it; and
(2) the worker's own load_models_gpu returns at that outermost wrapper, so the worker never enters model management
at all: it only runs the decode kernels on a model the main thread loaded and pins in keep_loaded.
"""
import asyncio
import logging
import os
import threading
import time

import torch

import comfy.model_management as mm
import comfy.model_prefetch

NODE_CLASS_MAPPINGS = {}
_MODE = os.environ.get("LTX_AUDIO_ASYNC", "0")
_local = threading.local()
_inflight = []


_MM_LOCK = threading.RLock()
_LOCKED = ("load_models_gpu", "free_memory", "cleanup_models_gc", "cleanup_models", "unload_all_models",
           "unload_model_and_clones", "loaded_models")


def _wrap_mm():
    """Wrap the model-management entry points (outermost, idempotent) in one re-entrant lock; see the docstring."""
    for name in _LOCKED:
        f = getattr(mm, name, None)
        if f is None or getattr(f, "_ltx_audio_locked", False):
            continue
        if name == "load_models_gpu":
            def w(models, *a, _f=f, **kw):
                pre = getattr(_local, "preloaded", None)
                if pre is not None and len(models) > 0 and all(any(m is p for p in pre) for m in models):
                    return   # the worker: loaded and pinned by the main thread
                with _MM_LOCK:
                    return _f(models, *a, **kw)
        elif name == "free_memory":
            def w(memory_required, device, keep_loaded=[], *a, _f=f, **kw):
                with _MM_LOCK:
                    if _inflight:
                        keep_loaded = list(keep_loaded) + [m for m in list(_inflight) if m not in keep_loaded]
                    return _f(memory_required, device, keep_loaded, *a, **kw)
        else:
            def w(*a, _f=f, **kw):
                with _MM_LOCK:
                    return _f(*a, **kw)
        w._ltx_audio_locked = True
        w.__wrapped__ = f
        w.__name__ = name
        setattr(mm, name, w)


def _install():
    import nodes  # ComfyUI loads comfy_extras under path-derived module names, so take the registered class
    node = nodes.NODE_CLASS_MAPPINGS["LTXVAudioVAEDecode"]
    orig = node.__dict__["execute"].__func__
    _wrap_mm()   # once now (keep_loaded protection from the start); again per call, outermost over later patches

    def overlap(vae):
        if _MODE == "force":
            return True
        try:
            return torch.device(vae.device) != torch.device(mm.get_torch_device())
        except Exception:
            return False

    async def execute(cls, samples, audio_vae):
        if not overlap(audio_vae):
            return orig(cls, samples, audio_vae)
        _wrap_mm()
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[-1]
        # the load VAE.decode would do first, here on ComfyUI's thread
        with mm.cuda_device_context(audio_vae.device):
            mem = audio_vae.memory_used_decode(latent.shape, audio_vae.vae_dtype)
            with comfy.model_prefetch.pause_malloc_graph():
                mm.load_models_gpu([audio_vae.patcher], memory_required=mem, force_full_load=audio_vae.disable_offload)
        with _MM_LOCK:
            held = [m for m in mm.current_loaded_models if m.model is audio_vae.patcher]
            _inflight.extend(held)
        t0 = time.perf_counter()

        def run():
            _local.preloaded = [audio_vae.patcher]
            try:
                with torch.inference_mode():
                    return orig(cls, samples, audio_vae)
            finally:
                _local.preloaded = None
        try:
            return await asyncio.to_thread(run)
        finally:
            with _MM_LOCK:
                for m in held:
                    _inflight.remove(m)
            logging.info("ltx_audio_decode_async: audio decoded alongside in %.1f s", time.perf_counter() - t0)

    node.execute = classmethod(execute)
    logging.info("ltx_audio_decode_async: LTX audio VAE decode overlaps the video decode (mode %s)", _MODE)


if _MODE != "0":
    try:
        _install()
    except Exception as e:  # never break startup
        logging.warning("ltx_audio_decode_async: not enabled: %s", e)
