"""resident_small_params: keep the small non-Linear parameters of RAM-offloaded blocks on the card.

DisTorch2 moves the blocks that do not fit on the card to RAM with module.to("cpu"). Their Linear/Conv weights are
streamed by comfy.ops (pinned by distorch_pin, copied asynchronously on the offload streams), but a block's own
parameters, such as LTX-2.5's per-block scale_shift_table (9 x 4096) and its audio, prompt and a2v/v2a tables, are
plain tensors that the forward reads with `table[idx].to(device=x.device, dtype=x.dtype)`. From pageable RAM that
is a blocking copy: the host waits for the card's queue to drain before every one of them (~890 a step, 88 % of the
host time in a profiled step), so the host can never run ahead and the weight prefetch on the offload streams cannot
overlap the compute. Here those parameters (and buffers) of modules that comfy.ops does not cast are moved to the
compute device after each load, ~10 MB for LTX-2.5. Values are unchanged; a blocking CPU->GPU copy with a dtype
change converts on the CPU, the GPU copy converts on the card, and both round bf16->fp16 to nearest even (checked
for all 65536 bf16 patterns), so the output is bit-identical. RESIDENT_SMALL_PARAMS=0 disables.
"""
import logging
import os
import time

import torch

import comfy.model_management as mm
import comfy.sampler_helpers as sh

NODE_CLASS_MAPPINGS = {}
MAX_BYTES = 64 << 20   # per model; only small leftovers, never a real block


def move_small_params(patcher):
    model = getattr(patcher, "model", None)
    dm = getattr(model, "diffusion_model", None)
    dev = getattr(patcher, "load_device", None)
    if dm is None or dev is None or torch.device(dev).type != "cuda":
        return
    todo = []
    for name, m in dm.named_modules():
        if getattr(m, "comfy_cast_weights", False):
            continue
        for pname, p in list(m._parameters.items()):
            if p is not None and p.device.type == "cpu":
                todo.append((m, "_parameters", pname, p))
        for bname, b in list(m._buffers.items()):
            if b is not None and b.device.type == "cpu":
                todo.append((m, "_buffers", bname, b))
    size = sum(t[3].nbytes for t in todo)
    if not todo or size > MAX_BYTES:
        if todo:
            logging.info("resident_small_params: %d CPU tensors, %.1f MB: too large, left alone", len(todo), size / 2**20)
        return
    t = time.time()
    with torch.no_grad():
        for m, kind, n, p in todo:
            if kind == "_parameters":
                m._parameters[n] = torch.nn.Parameter(p.data.to(dev), requires_grad=p.requires_grad)
            else:
                m._buffers[n] = p.to(dev)
    logging.info("resident_small_params: %s: moved %d small CPU tensors, %.1f MB, to %s in %.2f s",
                 type(dm).__name__, len(todo), size / 2**20, dev, time.time() - t)


_orig = sh.prepare_sampling


def prepare_sampling(*a, **kw):
    r = _orig(*a, **kw)
    for lm in list(mm.current_loaded_models):
        p = lm.model
        if p is not None and getattr(p, "model", None) is not None:
            move_small_params(p)
    return r


if os.environ.get("RESIDENT_SMALL_PARAMS", "1") == "1":
    sh.prepare_sampling = prepare_sampling
    logging.info("resident_small_params: small parameters of offloaded blocks stay on the card")
