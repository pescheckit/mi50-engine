"""ltx_vae_pipeline: the LTX video VAE's tiled decode with the next tile decoding while the last one is blended.

ComfyUI's tiled decode (VAE.decode_tiled_3d -> comfy.utils.tiled_scale_multidim) runs, per tile: the decode on the
card, a blocking copy of the tile to the CPU, then on the CPU the feather mask (a few hundred narrow mul_) and the
weighted add into the output, while the card waits. For a 121-frame 896x512 clip that is ~1.5 s of a 12.5 s decode.
Here a worker thread decodes the tiles in tiled_scale_multidim's order, one after another, and moves each to the
CPU; tiled_scale_multidim still runs unchanged on the calling thread (grid, masks, accumulation order) and only its
per-tile decode call is replaced by "take the tile the worker made for this slice". Each tile gets exactly
`decode(a.to(vae_dtype).to(device)).to(vae_output_dtype())` on the same card, so the result is bit-identical.
Only the LTX VideoVAE is touched. If ComfyUI's tiling code is not the version this was written against (sha256 of
the sources), the stock path runs. LTX_VAE_PIPELINE=0 disables.

Fragmentation fix (LTX_VAE_ALLOC, default "max_split_size_mb:1024,max_non_split_rounding_mb:8192"; 0 disables): at
full size (1024x768) the decode failed from the second clip of a process on ("Tried to allocate 3.75 GiB ... 7.65 GiB
reserved but unallocated"). Memory snapshots: the state before the decode is the same in both clips (19.45 GiB
allocated: DisTorch's 16 GiB of transformer blocks, the VAE, a cast buffer; 12.3 GiB free for a 6.6 GiB peak), but
in a process's first clip MIOpen's first convolution calls run short of workspace and PyTorch empties the cache after
each, so every PixelNorm temporary (3.75, 3.5, 3.25 ... GiB, one per causal chunk) gets a fresh segment that is
released again. From the second clip on MIOpen's choices are cached, nothing empties the cache, and the caching
allocator carves the following smaller requests, down to 120 MiB conv outputs, out of the cached 3.5-3.75 GiB blocks;
the next 3.75 GiB request then finds 7.65 GiB free only in pieces, inside segments that a live 120 MiB tensor pins.
empty_cache() cannot release those, which is why it did not help. While the video decode runs, the allocator
therefore does not split cached blocks of 1 GiB and more (max_split_size_mb) and lets a large request take any
cached large block up to 8 GiB bigger whole (max_non_split_rounding_mb), so the shrinking temporaries reuse the
same few blocks instead of a cudaMalloc/cudaFree pair each (~90 instead of ~830 a decode). Set at runtime, put back
afterwards, cache emptied on the way in and out. Only where tensors live changes, not the arithmetic.

Two cards (LTX_VAE_DEVICES=cuda:0,cuda:1, opt-in): the tiles are decoded by one worker per card, pulling the next
tile index from a shared counter; the extra card gets a structural copy of the loaded VAE whose tensors are copied
bit for bit from pinned host copies of the loaded weights, and ComfyUI frees LTX_VAE_LANE_WORK_GB (default 10) plus
the weights there first (it moves ~7 GB of Gemma off; reloaded on the next new prompt). The blend stays on the calling
thread in tiled_scale_multidim's order. A tile the extra card runs out of memory on goes back to the main card.
Not used when the decoder injects noise (the draws would come from the other card's generator).
"""
import hashlib
import inspect
import itertools
import logging
import os
import queue
import textwrap
import threading
import time

import torch

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import comfy.ldm.lightricks.vae.causal_video_autoencoder as ltxvae

NODE_CLASS_MAPPINGS = {}
_SHA = {   # dedented sources at ComfyUI v0.49.0
    "tiled_scale_multidim": "d2880876a6c72f9fc38de557e7b47242fb7d35062e2812d184d953d2a39e4dac",
    "decode_tiled_3d": "bc9a69e881bff3cc30e54968997694780c087340e6027cc6ec969df244812734",
}
# a decoder that returns its tile on the card (ltx_vae_fast): copy it to pinned memory without waiting
_ASYNC_COPY = os.environ.get("LTX_VAE_ASYNC_COPY", "1") == "1"
_AHEAD = 2   # tiles decoded ahead of the blending (CPU memory: ~200 MB a 512x512x65-frame tile)


def _src_sha(fn):
    return hashlib.sha256(textwrap.dedent(inspect.getsource(inspect.unwrap(fn))).strip().encode()).hexdigest()


def _tile_grid(shape, tile, overlap):
    """The slices tiled_scale_multidim visits for batch item 0, in its order (repeats its lines)."""
    dims = len(tile)
    if all(shape[d + 2] <= tile[d] for d in range(dims)):
        return None
    positions = [range(0, shape[d + 2] - overlap[d], tile[d] - overlap[d]) if shape[d + 2] > tile[d] else [0]
                 for d in range(dims)]
    grid = []
    for it in itertools.product(*positions):
        sl = []
        for d in range(dims):
            pos = max(0, min(shape[d + 2] - overlap[d], it[d]))
            sl.append((pos, min(tile[d], shape[d + 2] - pos)))
        grid.append(tuple(sl))
    return grid


def _cut(s, sl):
    for d, (pos, l) in enumerate(sl):
        s = s.narrow(d + 2, pos, l)
    return s


_orig_decode_tiled_3d = comfy.sd.VAE.decode_tiled_3d
_PIPELINE = False   # set below
# allocator settings while the LTX video decode runs (see the docstring); "" or "0" disables
_ALLOC = os.environ.get("LTX_VAE_ALLOC", "max_split_size_mb:1024,max_non_split_rounding_mb:8192")
_ALLOC = "" if _ALLOC.strip() in ("", "0") else _ALLOC.strip()
_set_alloc = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
_DEFAULTS = {"max_split_size_mb": str((2 ** 64 - 1) // 2 ** 20),   # clamped to SIZE_MAX: no limit
             "max_non_split_rounding_mb": "20"}                     # kLargeBuffer
_split_lock = threading.Lock()
_split_depth = [0]


def _restore_conf():
    """The keys _ALLOC sets, back to PYTORCH_CUDA_ALLOC_CONF's values or PyTorch's defaults."""
    conf = {}
    for item in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").replace(";", ",").split(","):
        k, _, v = item.partition(":")
        if v.strip():
            conf[k.strip()] = v.strip()
    keys = [item.partition(":")[0].strip() for item in _ALLOC.split(",")]
    return ",".join(f"{k}:{conf.get(k, _DEFAULTS[k])}" for k in keys if k in conf or k in _DEFAULTS)


class _DecodeAllocator:
    """_ALLOC while inside (re-entrant, any thread), with the cache emptied on the way in and out."""

    def __enter__(self):
        if _ALLOC and _set_alloc is not None:
            with _split_lock:
                if _split_depth[0] == 0:
                    torch.cuda.empty_cache()
                    _set_alloc(_ALLOC)
                _split_depth[0] += 1
        return self

    def __exit__(self, *exc):
        if _ALLOC and _set_alloc is not None:
            with _split_lock:
                _split_depth[0] -= 1
                if _split_depth[0] == 0:
                    _set_alloc(_restore_conf())
                    torch.cuda.empty_cache()
        return False


def decode_tiled_3d(self, samples, tile_t=999, tile_x=32, tile_y=32, overlap=(1, 8, 8)):
    if not isinstance(getattr(self, "first_stage_model", None), ltxvae.VideoVAE):
        return _orig_decode_tiled_3d(self, samples, tile_t=tile_t, tile_x=tile_x, tile_y=tile_y, overlap=overlap)
    with _DecodeAllocator():
        if _PIPELINE:
            return _decode_tiled_3d(self, samples, tile_t, tile_x, tile_y, overlap)
        return _orig_decode_tiled_3d(self, samples, tile_t=tile_t, tile_x=tile_x, tile_y=tile_y, overlap=overlap)


_EXTRA_DEVICES = [d.strip() for d in os.environ.get("LTX_VAE_DEVICES", "").split(",") if d.strip()]
_host_weights = {}   # id(first_stage_model) -> (data_ptrs, {name: pinned host copy})


def _extra_lanes(vae, model, n_tiles):
    """[(device, copy of the VAE there)] for LTX_VAE_DEVICES other than the VAE's own card. The copy gets the very
    tensors of the loaded VAE (through pinned host copies, bit for bit), so each tile is computed the same way on
    either card. Skipped when the decoder draws noise (inject_noise: the draws would come from another card's
    generator) or when the card has no room even after ComfyUI moved other models off it."""
    lanes = []
    if not _EXTRA_DEVICES or n_tiles < 2:
        return lanes
    if any(getattr(m, "inject_noise", False) for m in model.modules()):
        return lanes
    sd = dict(model.named_parameters(remove_duplicate=False))
    sd.update(model.named_buffers(remove_duplicate=False))
    key = tuple(t.data_ptr() for t in sd.values())
    ent = _host_weights.get(id(model))
    if ent is None or ent[0] != key:
        host = {}
        for k, t in sd.items():
            h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            h.copy_(t.detach())
            host[k] = h
        _host_weights.clear()
        _host_weights[id(model)] = ent = (key, host)
    host = ent[1]
    nbytes = sum(t.numel() * t.element_size() for t in host.values())
    for d in _EXTRA_DEVICES:
        d = torch.device(d)
        if d == torch.device(vae.device) or d.type != "cuda":
            continue
        need = nbytes + int(_LANE_WORK_GB * 2 ** 30)
        mm.free_memory(need, d)
        torch.cuda.empty_cache()
        if mm.get_free_memory(d) < need:
            logging.info("ltx_vae_pipeline: no room on %s for a decode lane", d)
            continue
        with torch.cuda.device(d):
            m2 = _clone_on(model, host, d)
        lanes.append((d, m2))
    return lanes


_LANE_WORK_GB = float(os.environ.get("LTX_VAE_LANE_WORK_GB", "10"))


def _clone_on(model, host, dev):
    """A structural copy of model whose parameters and buffers are copies of host on dev."""
    import copy

    def tree(m, prefix):
        c = copy.copy(m)
        c._parameters = {}
        for n, p in m._parameters.items():
            c._parameters[n] = None if p is None else torch.nn.Parameter(
                host[prefix + n].to(dev, non_blocking=True), requires_grad=False)
        c._buffers = {n: (None if b is None else host[prefix + n].to(dev, non_blocking=True))
                      for n, b in m._buffers.items()}
        c._modules = {n: (None if sm is None else tree(sm, prefix + n + ".")) for n, sm in m._modules.items()}
        return c
    out = tree(model, "")
    torch.cuda.synchronize(dev)
    return out


def _release_lanes(lanes):
    if lanes:
        lanes.clear()
        torch.cuda.empty_cache()


def _decode_tiled_3d(self, samples, tile_t=999, tile_x=32, tile_y=32, overlap=(1, 8, 8)):
    tile = (tile_t, tile_x, tile_y)
    ov = list(overlap) if isinstance(overlap, (tuple, list)) else [overlap] * 3
    grid = _tile_grid(samples.shape, tile, ov)
    if (not isinstance(getattr(self, "first_stage_model", None), ltxvae.VideoVAE) or grid is None or len(grid) < 2
            or samples.shape[0] != 1):
        return _orig_decode_tiled_3d(self, samples, tile_t=tile_t, tile_x=tile_x, tile_y=tile_y, overlap=overlap)

    dev, model = self.device, self.first_stage_model
    storage = self.output_device
    lanes = [(torch.device(dev), model)] + _extra_lanes(self, model, len(grid))
    done = {}
    cond = threading.Condition()
    nxt = [0]           # next tile index to hand out
    retry = []          # tiles an extra lane ran out of memory on: the main lane takes them first
    stop = threading.Event()

    def worker(ldev, lmodel, main):
        i = None
        try:
            with torch.inference_mode(), torch.cuda.device(ldev):
                while True:
                    with cond:
                        while (not stop.is_set() and not (main and retry) and nxt[0] < len(grid)
                               and nxt[0] - calls[0] >= _AHEAD * len(lanes)):
                            cond.wait(0.25)
                        if stop.is_set():
                            return
                        if main and retry:
                            i = retry.pop(0)
                        elif nxt[0] < len(grid):
                            i = nxt[0]
                            nxt[0] += 1
                        elif main and len(done) + calls[0] < len(grid):
                            cond.wait(0.25)   # an extra lane may still hand a tile back
                            continue
                        else:
                            return
                    a = _cut(samples, grid[i])
                    try:
                        out = lmodel.decode(a.to(self.vae_dtype).to(ldev)).to(dtype=self.vae_output_dtype())
                        ready = None
                        if _ASYNC_COPY and out.is_cuda and torch.device(storage).type == "cpu":
                            # the next tile starts while this one is copied; feed() waits for the event
                            host = torch.empty(out.shape, dtype=out.dtype, pin_memory=True)
                            host.copy_(out, non_blocking=True)
                            ready = torch.cuda.Event()
                            ready.record()
                            out = host
                        else:
                            out = out.to(storage)
                    except torch.OutOfMemoryError:
                        if main:
                            raise
                        logging.warning("ltx_vae_pipeline: %s ran out of memory on tile %d; the main card takes "
                                        "the rest", ldev, i)
                        del a
                        with cond:
                            retry.append(i)
                            alive[0] -= 1
                            cond.notify_all()
                        torch.cuda.empty_cache()
                        return
                    with cond:
                        done[i] = (out, ready)
                        cond.notify_all()
                    i = None
        except BaseException as e:
            with cond:
                done[-1] = (None, e)
                stop.set()
                cond.notify_all()

    alive = [len(lanes)]

    calls = [0]

    def feed(s_in):
        i = calls[0]
        want = tuple(l for _, l in grid[i]) if i < len(grid) else None
        if want is None or tuple(s_in.shape[2:]) != want:
            raise RuntimeError(f"ltx_vae_pipeline: tile {i} is {tuple(s_in.shape[2:])}, the grid says {want}")
        with cond:
            while i not in done and -1 not in done:
                cond.wait(0.25)
                if i not in done and -1 not in done:
                    cond.release()
                    try:
                        mm.throw_exception_if_processing_interrupted()
                    finally:
                        cond.acquire()
            if -1 in done:
                raise done[-1][1]
            out, ready = done.pop(i)
            calls[0] = i + 1   # the tile is taken: the workers may go one further
            cond.notify_all()
        if ready is not None:
            ready.synchronize()
        return out

    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(*lane, k == 0), name=f"ltx-vae-pipeline-{k}", daemon=True)
           for k, lane in enumerate(lanes)]
    for th in ths:
        th.start()
    try:
        out = self.process_output(comfy.utils.tiled_scale_multidim(
            samples, feed, tile=tile, overlap=overlap, upscale_amount=self.upscale_ratio,
            out_channels=self.output_channels, index_formulas=self.upscale_index_formula,
            output_device=self.output_device))
        if calls[0] != len(grid):
            raise RuntimeError(f"ltx_vae_pipeline: {calls[0]} tiles taken, the grid has {len(grid)}")
    finally:
        stop.set()
        with cond:
            cond.notify_all()
        for th in ths:
            th.join()
        _release_lanes(lanes[1:])
    logging.info("ltx_vae_pipeline: %d tiles of %s in %.1f s on %s", len(grid), tuple(samples.shape),
                 time.perf_counter() - t0, ", ".join(str(d) for d, _ in lanes))
    return out


def _upstream_ok():
    try:
        return (_src_sha(comfy.utils.tiled_scale_multidim) == _SHA["tiled_scale_multidim"]
                and _src_sha(comfy.sd.VAE.decode_tiled_3d) == _SHA["decode_tiled_3d"])
    except (OSError, TypeError):
        return False


if os.environ.get("LTX_VAE_PIPELINE", "1") == "1":
    if _upstream_ok():
        _PIPELINE = True
        logging.info("ltx_vae_pipeline: LTX tiled VAE decode overlaps the decode with the blending")
    else:
        logging.warning("ltx_vae_pipeline: ComfyUI's tiled decode changed; not enabled")
if _ALLOC and _set_alloc is not None:
    bad = [item for item in _ALLOC.split(",") if item.partition(":")[0].strip() not in _DEFAULTS]
    if bad:
        logging.warning("ltx_vae_pipeline: LTX_VAE_ALLOC keys %s not supported; allocator left alone", bad)
        _ALLOC = ""
if _PIPELINE or (_ALLOC and _set_alloc is not None):
    comfy.sd.VAE.decode_tiled_3d = decode_tiled_3d
    if _ALLOC and _set_alloc is not None:
        logging.info("ltx_vae_pipeline: LTX video decode runs with allocator settings %s (restored to %s after)",
                     _ALLOC, _restore_conf())
