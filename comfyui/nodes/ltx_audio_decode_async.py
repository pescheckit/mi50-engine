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
Off by default (LTX_AUDIO_ASYNC=1 enables, =force overlaps on one card too): the worker thread and the video decode
race over current_loaded_models, which crashed cleanup_models_gc together with ltx_split2.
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


def _install():
    import nodes  # ComfyUI loads comfy_extras under path-derived module names, so take the registered class
    node = nodes.NODE_CLASS_MAPPINGS["LTXVAudioVAEDecode"]
    orig = node.__dict__["execute"].__func__

    orig_free = mm.free_memory

    def free_memory(memory_required, device, keep_loaded=[], *a, **kw):
        if _inflight:
            keep_loaded = list(keep_loaded) + [m for m in list(_inflight) if m not in keep_loaded]
        return orig_free(memory_required, device, keep_loaded, *a, **kw)
    mm.free_memory = free_memory

    orig_load = mm.load_models_gpu

    def load_models_gpu(models, *a, **kw):
        pre = getattr(_local, "preloaded", None)
        if pre is not None and len(models) > 0 and all(any(m is p for p in pre) for m in models):
            return
        return orig_load(models, *a, **kw)
    mm.load_models_gpu = load_models_gpu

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
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[-1]
        # the load VAE.decode would do first, here on ComfyUI's thread
        with mm.cuda_device_context(audio_vae.device):
            mem = audio_vae.memory_used_decode(latent.shape, audio_vae.vae_dtype)
            with comfy.model_prefetch.pause_malloc_graph():
                orig_load([audio_vae.patcher], memory_required=mem, force_full_load=audio_vae.disable_offload)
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
