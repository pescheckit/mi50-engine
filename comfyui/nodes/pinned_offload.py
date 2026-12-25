"""pinned_offload: weights that ComfyUI moves off the card to make room go into pinned host buffers kept per weight, so
the next unload and reload of the same weights run at PCIe speed (28 GB/s here) instead of through fresh pageable memory.
ComfyUI's partial unload does `module.to("cpu")` (a new pageable tensor per weight: page faults, 5 GB/s) and then pins
each weight with cudaHostRegister (~0.9 ms a call); its load unpins every weight first and then copies from pageable
memory. Qwen-Image 2.1 (text encoder 16.7 GB + DiT 13.6 GB on a 32 GB card) moves 6.9 GB of the text encoder off and
back on for every new prompt: ~3 s out and ~2 s in. With a buffer per weight, the copy out goes straight into pinned
memory (asynchronous, one synchronize at the end), ComfyUI's own pin step sees a pinned tensor and leaves it, so the
load copies from pinned memory too. The bytes are the same; only where they wait changes.
Host RAM: each weight that has been offloaded once keeps its pinned buffer (PyTorch's pinned allocator, sizes rounded
up to a power of two) for the life of the model; PINNED_OFFLOAD_MAX_GB (default 48) caps the total, beyond which the
stock path is used. Only plain tensors on a CUDA device going to the CPU in ComfyUI's partial unload are handled.
PINNED_OFFLOAD=0 disables."""
import contextvars
import logging
import os

import torch

NODE_CLASS_MAPPINGS = {}

_active = contextvars.ContextVar("pinned_offload_active", default=None)
_budget = [int(float(os.environ.get("PINNED_OFFLOAD_MAX_GB", "48")) * 1024 ** 3)]
_PLAIN = (torch.Tensor, torch.nn.Parameter)


def _is_cpu(args, kwargs):
    dev = kwargs.get("device", args[0] if args else None)
    if dev is None or isinstance(dev, torch.dtype):
        return False
    try:
        return torch.device(dev).type == "cpu"
    except (TypeError, RuntimeError):
        return False


def _move_to_pins(module, state):
    tensors = []
    for mod in module.modules():
        for name, t in list(mod._parameters.items()) + list(mod._buffers.items()):
            if t is None or t.device.type != "cuda":
                continue
            if type(t) not in _PLAIN or t.layout != torch.strided or not t.is_contiguous():
                return False
            tensors.append((mod, name, t))
    pins = []
    for mod, name, t in tensors:
        store = mod.__dict__.setdefault("_pinned_offload", {})
        buf = store.get(name)
        if buf is None or buf.shape != t.shape or buf.dtype != t.dtype:
            if t.nbytes > _budget[0]:
                return False
            buf = None
        pins.append(buf)
    for (mod, name, t), buf in zip(tensors, pins):
        if buf is None:
            buf = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            _budget[0] -= t.nbytes
            mod.__dict__["_pinned_offload"][name] = buf
        buf.copy_(t.detach(), non_blocking=True)
        if name in mod._parameters:
            mod._parameters[name].data = buf
        else:
            mod._buffers[name] = buf
        state["copied"] = True
    return True


def install():
    import comfy.model_patcher as mp

    orig_to = torch.nn.Module.to

    def module_to(self, *args, **kwargs):
        state = _active.get()
        if state is not None and _is_cpu(args, kwargs) and _move_to_pins(self, state):
            return self
        return orig_to(self, *args, **kwargs)

    orig_unload = mp.ModelPatcher.partially_unload

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        if type(self) is not mp.ModelPatcher and type(self).partially_unload is not partially_unload:
            return orig_unload(self, device_to, memory_to_free, force_patch_weights)
        state = {"copied": False}
        token = _active.set(state)
        try:
            return orig_unload(self, device_to, memory_to_free, force_patch_weights)
        finally:
            _active.reset(token)
            if state["copied"]:
                # weights are read from the pinned buffers by the next load or by casts on other streams
                torch.cuda.synchronize()

    torch.nn.Module.to = module_to
    mp.ModelPatcher.partially_unload = partially_unload
    logging.info("pinned_offload: partial unloads go to pinned buffers kept per weight (cap %.0f GB)", _budget[0] / 1024 ** 3)


if os.environ.get("PINNED_OFFLOAD", "1") == "1" and torch.cuda.is_available():
    install()
