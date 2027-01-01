"""Model files to the card without the slow copies, for ComfyUI's legacy (non-DynamicVRAM) loader on ROCm.

Stock, a 16-bit safetensors model is copied from the mmap into new RAM by load_state_dict (one thread, page by page),
then moved to the card; DisTorch2 also moves the blocks that end up in RAM to the card and back first. Here:

- assign_file_backed: parameters whose dtype and shape match the file simply become the file's tensors (no copy).
- patch 14 (ComfyUI PR 17931) then reads them with several threads through a small pinned buffer to the card.
- distorch_place: DisTorch2's RAM blocks are read straight from the file into pinned RAM, its card blocks as above.
- go_home: unloading points a weight back at its original in RAM or in the file; stock copies it back from the card into
  new RAM, which took 33 s for 5 GB with the RAM full of page cache.
- pinned_copies: pinned copies of tensors for the nodes that stream weights to a second card (ltx_split2, image_split2).

Only the way the bytes travel changes. MI50_FAST_LOAD=0 or a file /tmp/fast_load.off turns it off.
"""
import ctypes
import logging
import os
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch

THREADS = int(os.environ.get("MI50_FAST_LOAD_THREADS", "8"))
CHUNK = 1 << 30            # tensors are packed into pinned chunks of this size
POOL_GB = int(os.environ.get("MI50_FAST_LOAD_POOL_GB", "0"))
PIECE = 32 << 20           # one read
ALIGN = 4096

def enabled():
    return os.environ.get("MI50_FAST_LOAD", "1") == "1" and not os.path.exists("/tmp/fast_load.off")


def file_slice(t):
    """The TensorFileSlice of a CPU tensor that is exactly one tensor of a safetensors file, else None."""
    if type(t) not in (torch.Tensor, torch.nn.Parameter) or t.device.type != "cpu":
        return None
    info = getattr(t.untyped_storage(), "_comfy_mmap_file_slice", None)
    if info is None or t.storage_offset() != 0 or not t.is_contiguous() or t.nbytes != info.size:
        return None
    return info


def _with_home(t):
    """A parameter that is ``t`` and remembers it (see go_home)."""
    p = torch.nn.Parameter(t, requires_grad=False)
    p._mi50_home = t
    return p


def home(p):
    """The unchanged original of a parameter in RAM or in its file, or None. LoRA patches put a new Parameter in place
    (no home), and comfy.utils.copy_to_param, which writes into one, drops it (patch 15)."""
    h = getattr(p, "_mi50_home", None)
    return h if h is not None and h.dtype == p.dtype and h.shape == p.shape else None


def backup(weight, device, copy):
    """What ModelPatcher keeps of a weight before a LoRA changes it: its original when it still has one, else a copy (patch 26)."""
    h = home(weight) if enabled() and not copy else None
    return h if h is not None else weight.to(device=device, copy=copy)


def set_home(model, name, weight):
    """A backup was put back as a new parameter: that backup is its original from here on (patch 26)."""
    if enabled() and type(weight) in (torch.Tensor, torch.nn.Parameter) and weight.device.type == "cpu":
        import comfy.utils
        p = comfy.utils.get_attr(model, name)
        if type(p) is torch.nn.Parameter:
            p._mi50_home = weight


def key(p):
    """Changes when the parameter's values may have changed, not when it only moves between card and RAM."""
    h = home(p)
    return (id(p), (p if h is None else h).data_ptr())


def go_home(module, device_to):
    """Before module.to(device_to): weights on a card that still have their original in RAM just point to it again."""
    if device_to is None or torch.device(device_to).type != "cpu" or not enabled():
        return
    for p in module.parameters():
        if p.device.type == "cuda":
            h = home(p)
            if h is not None:
                p.data = h


# --- pinned memory ---------------------------------------------------------------------------------------------------

# Reserving pinned RAM is slow here and varies a lot (0.5-6 GB/s, page cache and other processes decide), so chunks are
# reserved once, POOL_GB of them right after the start in the background, and go back to _idle when unused.
_idle, _lock = [], threading.Lock()


def _give_back(chunk):
    for d in range(torch.cuda.device_count()):   # nothing may still be copying from it
        torch.cuda.synchronize(d)
    with _lock:
        if sum(c.nbytes for c in _idle) + chunk.nbytes <= POOL_GB * CHUNK:
            _idle.append(chunk)


def _chunk(size):
    """A pinned uint8 tensor of at least ``size`` bytes; its memory returns to the pool with the last tensor on it."""
    with _lock:
        k = next((k for k, c in enumerate(_idle) if c.nbytes >= size), None)
        chunk = _idle.pop(k) if k is not None else None
    if chunk is None:
        with torch.inference_mode(False):
            chunk = torch.empty(max(size, CHUNK), dtype=torch.uint8, pin_memory=True)
    buf = (ctypes.c_ubyte * chunk.nbytes).from_address(chunk.data_ptr())
    weakref.finalize(buf, _give_back, chunk).atexit = False
    return torch.frombuffer(buf, dtype=torch.uint8)


def _fill_pool():
    t0 = time.perf_counter()
    try:
        def one(_):
            c = torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True)
            with _lock:
                _idle.append(c)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(one, range(POOL_GB)))
        logging.info("fast_load: %d GB of pinned RAM reserved in %.1f s", POOL_GB, time.perf_counter() - t0)
    except Exception as e:
        logging.warning("fast_load: pinned pool not filled: %s", e)


def _pinned_like(tensors, pool):
    """Uninitialised pinned tensors with the shapes and dtypes of ``tensors``."""
    places, sizes = [], []
    for t in tensors:
        n = -(-max(t.nbytes, 1) // ALIGN) * ALIGN
        if not sizes or sizes[-1] + n > max(CHUNK, n):
            sizes.append(0)
        places.append((len(sizes) - 1, sizes[-1]))
        sizes[-1] += n
    chunks = list(pool.map(_chunk, sizes))
    with torch.inference_mode(False):   # ordinary tensors: worker threads, outside inference mode, fill them
        return [chunks[c][o:o + t.nbytes].view(t.dtype).view(t.shape) for t, (c, o) in zip(tensors, places)]


def _read(info, address, start, size):
    view = memoryview((ctypes.c_ubyte * size).from_address(address + start))
    fd, done = info.file_ref.fileno(), 0
    while done < size:
        n = os.preadv(fd, [view[done:]], info.offset + start + done)
        if n <= 0:
            raise OSError("unexpected end of file")
        done += n


def pinned_copies(tensors):
    """Pinned host copies of ``tensors`` (on any card, in RAM or in a file), in the same order. An original that is
    pinned already is returned itself."""
    homes = [home(t) for t in tensors]
    homes = [h if h is not None and h.is_pinned() else None for h in homes]
    if any(h is not None for h in homes):
        rest = iter(pinned_copies([t for t, h in zip(tensors, homes) if h is None]))
        return [h if h is not None else next(rest) for h in homes]
    with ThreadPoolExecutor(THREADS) as pool:
        out = _pinned_like(tensors, pool)
        jobs, devs = [], set()
        for t, h in zip(tensors, out):
            info = file_slice(t)
            if info is not None:
                jobs += [pool.submit(_read, info, h.data_ptr(), s, min(PIECE, info.size - s))
                         for s in range(0, info.size, PIECE)]
            elif t.device.type == "cpu":
                jobs.append(pool.submit(h.copy_, t.detach()))
            else:
                h.copy_(t.detach(), non_blocking=True)
                devs.add(t.device)
        for j in jobs:
            j.result()
        for d in devs:
            torch.cuda.synchronize(d)
    return out


# --- loading ---------------------------------------------------------------------------------------------------------

def assign_file_backed(module, sd, prefix=""):
    """Let parameters that match their file tensor in dtype and shape be that tensor; returns the names taken from sd.

    A file in another floating point format (bf16 for an fp16 model) is converted by several threads into pinned RAM,
    from where the move to the card is fast; the conversion is the copy_ that load_state_dict does.
    Modules with their own _load_from_state_dict (quantized weights) keep the stock path.
    """
    taken, convert = set(), []
    if not enabled():
        return taken
    t0, size = time.perf_counter(), 0
    stock = torch.nn.Module._load_from_state_dict
    import comfy.ops
    plain = {stock, comfy.ops.disable_weight_init.Linear._load_from_state_dict,
             comfy.ops.disable_weight_init.Embedding._load_from_state_dict}
    for name, m in module.named_modules():
        if type(m)._load_from_state_dict not in plain or m._load_state_dict_pre_hooks:
            continue
        for n, p in list(m._parameters.items()):
            key = f"{prefix}{name}.{n}" if name else f"{prefix}{n}"
            t = sd.get(key)
            if p is None or t is None or t.shape != p.shape or p.device.type != "cpu" or file_slice(t) is None:
                continue
            if t.dtype != p.dtype:
                if t.is_floating_point() and p.is_floating_point():
                    convert.append((key, m, n, p, t))
                continue
            m._parameters[n] = _with_home(t)
            taken.add(key)
            size += t.nbytes
    converted = sum(p.nbytes for _, _, _, p, _ in convert)
    if converted > 1 << 28:
        try:
            with ThreadPoolExecutor(THREADS) as pool:
                hosts = _pinned_like([p for _, _, _, p, _ in convert], pool)
                list(pool.map(lambda x: x[0].copy_(x[1][4]), zip(hosts, convert)))
            for h, (key, m, n, _, _) in zip(hosts, convert):
                m._parameters[n] = _with_home(h)
                taken.add(key)
        except MemoryError as e:
            converted = 0
            logging.warning("fast_load: slow conversion (%s)", e)
    else:
        converted = 0
    for key in taken:
        sd.pop(key)
    if size + converted > 1 << 28:
        logging.info("fast_load: %s: %.1f GB used straight from the file, %.1f GB converted (%d tensors, %.1f s), %d copied",
                     type(module).__name__, size / 2 ** 30, converted / 2 ** 30, len(taken), time.perf_counter() - t0, len(sd))
    return taken


def load_state_dict(module, sd, assign=False):
    """module.load_state_dict(sd, strict=False), with the file-backed tensors assigned instead of copied."""
    if assign:
        return module.load_state_dict(sd, strict=False, assign=True)
    sd = dict(sd)
    taken = assign_file_backed(module, sd)
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=False)
    return [k for k in missing if k not in taken], unexpected


def distorch_place(patcher, items, assignments, device_to):
    """Put DisTorch2's unpatched modules in their final place at once; its own loop then finds them there."""
    if not enabled():
        return
    import comfy.memory_management as cmm
    import comfy.model_management as mm
    t0 = time.perf_counter()
    card, ram = [], []
    for name, m in items:
        if getattr(m, "comfy_patched_weights", False) or getattr(m, "weight_function", None) or getattr(m, "bias_function", None):
            continue
        keys = [f"{name}.{n}" if name else n for n in m._parameters]
        if any(k in patcher.patches or k in patcher.weight_wrapper_patches for k in keys):
            continue
        ps = [p for p in m._parameters.values() if p is not None]
        if not ps or any(file_slice(p) is None for p in ps) or any(True for _ in m.children()):
            continue
        target = str(assignments.get(name, device_to))
        if target == "cpu" and hasattr(m, "comfy_cast_weights"):
            ram.append((m, ps))
        elif target == str(device_to):
            card.append(m)
    flat = [p for _, ps in ram for p in ps]
    if flat:
        for p, h in zip(flat, pinned_copies(flat)):
            p.data = h
        for m, _ in ram:
            m.comfy_cast_weights = True
            m.comfy_patched_weights = True
    t1 = time.perf_counter()
    staging = mm.weight_staging_bytes(device_to)
    if card and staging > 0:
        with mm.reserve_pinned_bytes(staging):
            cmm.move_modules_reading_files(card, device_to, staging, THREADS)
    if flat or card:
        logging.info("fast_load: DisTorch2 blocks placed: %.1f GB in pinned RAM in %.1f s, %d modules on %s in %.1f s",
                     sum(h.nbytes for h in flat) / 2 ** 30, t1 - t0, len(card), device_to, time.perf_counter() - t1)


if POOL_GB > 0 and enabled():
    threading.Thread(target=_fill_pool, name="fast-load-pool", daemon=True).start()
