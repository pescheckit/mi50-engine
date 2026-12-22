"""KSampler for the SeedVR2 temporal chunk list, with the chunks spread over several GPUs.

Drop-in for the KSampler between Split SeedVR2 Latent (+ Apply SeedVR2 Conditioning) and Merge SeedVR2
Latents. ComfyUI runs that KSampler once per chunk, one after another, each with the same seed; this node
takes the whole list (INPUT_IS_LIST) and hands each chunk to a worker thread per card. Every chunk is the
same call KSampler makes (nodes.common_ksampler minus the preview callback): noise from the seed on the
CPU, comfy.sample.sample on the card's model. The chunks are independent, so the result per chunk is the
sequential one; the list comes back in chunk order.

The first device in the list (or the model's own card if it is listed) runs the model as given; every other
card a deep clone made once from the UNETLoader factory (ModelPatcher.deepclone_multigpu), cached, and per
call re-patched like the given model (as ComfyUI's match_multigpu_clones does). ComfyUI's model management
is not thread safe, so loading (prepare_sampling) and cleanup run under one lock, and get_torch_device answers
each worker with its own card (ComfyUI-MultiGPU keeps one global device); the sampling itself runs concurrently.
"""
import logging
import queue
import threading
import time

import torch

import comfy.model_management as mm
import comfy.sample
import comfy.sampler_helpers as sh
import comfy.samplers

_LOCK = threading.Lock()        # one node call at a time: module functions are swapped for its duration
_MM_LOCK = threading.RLock()    # model management (load/cleanup) from one thread at a time
_CLONES = {}                    # (clone_base_uuid, device) -> deep-cloned ModelPatcher on that device
_TLS = threading.local()        # .device: the card of the worker thread


def _thread_device(orig):
    """get_torch_device answering per worker thread: ComfyUI-MultiGPU keeps one global current device."""
    def get_torch_device(*args, **kwargs):
        d = getattr(_TLS, "device", None)
        return d if d is not None else orig(*args, **kwargs)
    return get_torch_device


def _parse_devices(spec):
    out = []
    for part in str(spec).replace(";", ",").split(","):
        p = part.strip()
        if not p:
            continue
        d = torch.device(f"cuda:{p}" if p.isdigit() else p)
        if d.type != "cuda" or d.index is None:
            raise ValueError(f"seedvr2-chunks: device {p!r}: give CUDA devices as cuda:N")
        if d.index >= torch.cuda.device_count():
            raise ValueError(f"seedvr2-chunks: device {p!r}: this process sees {torch.cuda.device_count()} GPU(s)")
        if d not in out:
            out.append(d)
    if not out:
        raise ValueError("seedvr2-chunks: no devices given")
    return out


def _norm(d):
    d = torch.device(d)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def _patcher_for(model, device):
    """The given model's patches on a model copy that lives on `device`."""
    uid = model.clone_base_uuid
    for k in [k for k in _CLONES if k[0] != uid]:   # a different model was loaded since: drop the old clones
        del _CLONES[k]
    key = (uid, str(device))
    if key not in _CLONES:
        _CLONES[key] = model.deepclone_multigpu(new_load_device=device)
    base = _CLONES[key]
    n = model.clone(model_override=base.get_clone_model_override())
    n.load_device = device
    n.remove_additional_models("multigpu")
    return n


def _locked(fn):
    def wrapped(*args, **kwargs):
        with _MM_LOCK:
            return fn(*args, **kwargs)
    return wrapped


def _sample_one(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise):
    # nodes.common_ksampler without the preview callback / progress bar (no node context in a worker thread)
    latent_image = latent["samples"]
    latent_image = comfy.sample.fix_empty_latent_channels(model, latent_image, latent.get("downscale_ratio_spacial", None),
                                                          latent.get("downscale_ratio_temporal", None))
    batch_inds = latent["batch_index"] if "batch_index" in latent else None
    noise = comfy.sample.prepare_noise(latent_image, seed, batch_inds)
    noise_mask = latent.get("noise_mask", None)
    samples = comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image,
                                  denoise=denoise, noise_mask=noise_mask, callback=None, disable_pbar=True, seed=seed)
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = samples
    return out


class SeedVR2MultiGPUChunkSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "steps": ("INT", {"default": 1, "min": 1, "max": 10000}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
            "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "latent_image": ("LATENT",),
            "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "devices": ("STRING", {"default": "cuda:0,cuda:1",
                                   "tooltip": "Cards to spread the chunks over, e.g. cuda:0,cuda:1. The model's own card "
                                              "runs the given model, the others a clone of it."}),
        }}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("LATENT",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "sample"
    CATEGORY = "sampling"
    DESCRIPTION = "KSampler over the SeedVR2 temporal chunk list, chunks run in parallel on several GPUs."

    def sample(self, model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, denoise, devices):
        # the per-element arguments, exactly as ComfyUI's list mapping would give them to KSampler
        lists = dict(model=model, seed=seed, steps=steps, cfg=cfg, sampler_name=sampler_name, scheduler=scheduler,
                     positive=positive, negative=negative, latent=latent_image, denoise=denoise)
        n = max(len(v) for v in lists.values())
        jobs = [{k: v[min(i, len(v) - 1)] for k, v in lists.items()} for i in range(n)]
        if len({id(j["model"]) for j in jobs}) != 1:
            raise ValueError("seedvr2-chunks: give one model")
        main_patcher = jobs[0]["model"]
        devs = _parse_devices(devices[0])
        main = _norm(main_patcher.load_device)
        if main in devs:
            devs.remove(main)
            devs.insert(0, main)
        devs = devs[:n]
        if len(devs) < 2:
            return ([_sample_one(**j) for j in jobs],)

        with _LOCK:
            patchers = {devs[0]: main_patcher if devs[0] == main else _patcher_for(main_patcher, devs[0])}
            for d in devs[1:]:
                patchers[d] = _patcher_for(main_patcher, d)
            results = [None] * n
            work = queue.Queue()
            for i in range(n):
                work.put(i)
            errors = []
            done = {}

            def worker(dev):
                _TLS.device = dev
                try:
                    with torch.inference_mode(), torch.cuda.device(dev):
                        while not errors:
                            try:
                                i = work.get_nowait()
                            except queue.Empty:
                                return
                            j = dict(jobs[i], model=patchers[dev])
                            t0 = time.perf_counter()
                            results[i] = _sample_one(**j)
                            done.setdefault(str(dev), []).append((i, round(time.perf_counter() - t0, 1)))
                except BaseException as e:
                    errors.append(e)
                finally:
                    _TLS.device = None

            orig = (sh.prepare_sampling, sh.cleanup_models, mm.get_torch_device)
            sh.prepare_sampling, sh.cleanup_models = _locked(orig[0]), _locked(orig[1])
            mm.get_torch_device = _thread_device(orig[2])
            t0 = time.perf_counter()
            threads = [threading.Thread(target=worker, args=(d,), name=f"seedvr2-chunks-{d}", daemon=True) for d in devs]
            try:
                for t in threads:
                    t.start()
                while any(t.is_alive() for t in threads):
                    for t in threads:
                        t.join(0.25)
                    mm.throw_exception_if_processing_interrupted()   # the workers stop after their current chunk
            except BaseException as e:
                errors.append(e)
                raise
            finally:
                for t in threads:
                    t.join()
                sh.prepare_sampling, sh.cleanup_models, mm.get_torch_device = orig
            if errors:
                raise errors[0]
            logging.info("seedvr2-chunks: %d chunks in %.1f s (%s)", n, time.perf_counter() - t0,
                         "; ".join(f"{k}: {v}" for k, v in sorted(done.items())))
            return (results,)


NODE_CLASS_MAPPINGS = {"SeedVR2MultiGPUChunkSampler": SeedVR2MultiGPUChunkSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"SeedVR2MultiGPUChunkSampler": "KSampler (SeedVR2 chunks, multi-GPU)"}
