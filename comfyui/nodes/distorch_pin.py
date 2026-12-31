"""distorch_pin: pin the weights DisTorch2 keeps in system RAM.

DisTorch2's partially_load moves the blocks that do not fit on the card to the CPU with a plain module.to("cpu"),
so every step copies them from pageable memory (15 GB/s on an MI50). ComfyUI's own partial load pins its offloaded
weights; this does the same for DisTorch2's: ComfyUI's pin_memory (cudaHostRegister) on each CPU-resident parameter,
recorded in the patcher's `pinned` set so the normal unload unpins it. Same bytes, only the host memory type changes
(26 GB/s), so the output is identical. DisTorch2 replaces partially_load and load_models_gpu at its first load, so
this hooks the sampler's load step instead. DISTORCH_PIN=0 disables.
"""
import logging
import os
import time

import comfy.model_management as mm
import comfy.model_patcher as mp
import comfy.sampler_helpers as sh

NODE_CLASS_MAPPINGS = {}


def pin_cpu_blocks(patcher):
    t = time.time()
    n = size = tried = 0
    for name, m in patcher.model.named_modules():
        if not getattr(m, "comfy_cast_weights", False):
            continue
        for pname, p in m.named_parameters(recurse=False):
            if p.device.type != "cpu":
                continue
            key = mp.key_param_name_to_key(name, pname)
            tried += 1
            if key not in patcher.pinned and mm.pin_memory(p):
                patcher.pinned.add(key)
                n += 1
                size += p.nbytes
    if tried:
        logging.info("distorch_pin: %s: pinned %d of %d CPU-resident params, %.2f GB, in %.1f s",
                     type(patcher.model).__name__, n, tried, size / 2**30, time.time() - t)


_orig = sh.prepare_sampling


def prepare_sampling(*a, **kw):
    r = _orig(*a, **kw)
    if getattr(mp.ModelPatcher, "_distorch_patched", False):
        for lm in list(mm.current_loaded_models):
            p = lm.model
            # only the model that samples now: pinning an idle text encoder cost 2-4 s at every switch
            if p is not None and getattr(p, "model", None) is not None and p.model is r[0]:
                pin_cpu_blocks(p)
    return r


if os.environ.get("DISTORCH_PIN", "1") == "1":
    sh.prepare_sampling = prepare_sampling
    logging.info("distorch_pin: DisTorch2 CPU blocks get pinned")
