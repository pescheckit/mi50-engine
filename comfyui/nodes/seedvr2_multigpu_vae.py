"""SeedVR2 VAE tiled encode/decode with the spatial tiles spread over several GPUs.

The output is that of ComfyUI's single-GPU tiled path (VAEEncodeTiled / VAEDecodeTiled): ComfyUI's own
comfy.ldm.seedvr.vae.tiled_vae still runs, on the main thread, and still cuts the tiles, ramps the overlaps
and accumulates them in fp32 in tile order. Only the per-tile model call is replaced: it hands back the
output a worker thread computed for that tile, on whichever card took it. Each tile is a whole clip through
the model's own temporally sliced pass (causal caches intact), so no frame is split anywhere.

A worker per device takes the next tile from a shared queue. The main device runs the VAE's own model; every
other device a deep clone made once from the VAELoader factory (ModelPatcher.deepclone_multigpu) and kept
loaded through model management. The temporal slice length of a pass is planned from the card's free memory;
with plan_memory=match_main a clone plans with the main card's free memory (when it has at least that much),
so every tile gets the slicing it would get on the main card. Each plan is logged.

If ComfyUI's tiled_vae is not the version this was written against, the nodes fall back to the single-GPU path.
"""
import hashlib
import inspect
import logging
import os
import queue
import threading
import time

import torch

import comfy.model_management as mm
import comfy.ldm.seedvr.vae as svae

# sha256 of inspect.getsource(comfy.ldm.seedvr.vae.tiled_vae).strip() at ComfyUI v0.49.0: the tile grid below
# repeats its first lines, and the feed relies on it calling the model once per tile, in grid order.
_UPSTREAM_SHA256 = "28d8e6228bf91edffddab88d5c71c00935e8f819ca3d7359fe701b3e854a781e"
_UPSTREAM = svae.tiled_vae
_UPSTREAM_PLAN = svae._plan_pass
_UPSTREAM_OFFLOAD = svae._offload_caches_for

_LOCK = threading.Lock()        # one multi-GPU pass at a time: module globals are swapped for its duration
_HOST_LOCK = threading.RLock()  # host-memory budgeting (ensure_pin_budget) is global, so one pass plans at a time
_CLONES = {}                    # (clone_base_uuid, device) -> ModelPatcher on that device
_ACTIVE = None                  # the _Pass of the node call in progress


def _upstream_ok():
    try:
        src = inspect.getsource(_UPSTREAM)
    except (OSError, TypeError):
        return False
    return hashlib.sha256(src.strip().encode()).hexdigest() == _UPSTREAM_SHA256


def _norm_device(d):
    d = torch.device(d)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def _parse_devices(spec):
    out = []
    for part in str(spec).replace(";", ",").split(","):
        p = part.strip()
        if not p:
            continue
        d = torch.device(f"cuda:{p}" if p.isdigit() else p)
        if d.type != "cuda" or d.index is None:
            raise ValueError(f"seedvr2-mg: device {p!r}: give CUDA devices as cuda:N")
        if d.index >= torch.cuda.device_count():
            raise ValueError(f"seedvr2-mg: device {p!r}: this process sees {torch.cuda.device_count()} GPU(s)")
        if d not in out:
            out.append(d)
    if not out:
        raise ValueError("seedvr2-mg: no devices given")
    return out


def _tile_grid(shape, vae_model, tile_size, tile_overlap, encode):
    """The tiles tiled_vae visits, in its order: these lines repeat its own."""
    _, _, d, h, w = shape
    sf_s = vae_model.spatial_downsample_factor
    if encode:
        ti_h, ti_w = tile_size
        ov_h = svae._seedvr2_clamped_spatial_overlap(tile_overlap[0], ti_h)
        ov_w = svae._seedvr2_clamped_spatial_overlap(tile_overlap[1], ti_w)
    else:
        ti_h, ti_w = max(1, tile_size[0] // sf_s), max(1, tile_size[1] // sf_s)
        ov_h = svae._seedvr2_clamped_spatial_overlap(tile_overlap[0] // sf_s, ti_h)
        ov_w = svae._seedvr2_clamped_spatial_overlap(tile_overlap[1] // sf_s, ti_w)
    stride_h, stride_w = max(1, ti_h - ov_h), max(1, ti_w - ov_w)
    tiles = []
    for y_idx in range(0, h, stride_h):
        y_end = min(y_idx + ti_h, h)
        if y_idx > 0 and (y_end - y_idx) <= ov_h:
            continue
        for x_idx in range(0, w, stride_w):
            x_end = min(x_idx + ti_w, w)
            if x_idx > 0 and (x_end - x_idx) <= ov_w:
                continue
            tiles.append((y_idx, y_end, x_idx, x_end))
    return tiles, (ti_h, ti_w), (h <= ti_h and w <= ti_w)


def _clones_for(vae, devices):
    """A patcher of the VAE per device, made once from the loader's factory and reused across prompts."""
    base = vae.patcher
    uid = base.clone_base_uuid
    for k in [k for k in _CLONES if k[0] != uid]:   # a different VAE was loaded since: drop the old clones
        del _CLONES[k]
    want_dtype = next(vae.first_stage_model.parameters()).dtype
    for d in devices:
        if (uid, str(d)) in _CLONES:
            continue
        p = base.deepclone_multigpu(new_load_device=d)   # unloads the original; vae.*_tiled loads it again
        if not isinstance(p.model, svae.VideoAutoencoderKLWrapper):
            raise RuntimeError(f"seedvr2-mg: clone for {d} is a {p.model.__class__.__name__}")
        got = next(p.model.parameters()).dtype
        if got != want_dtype:
            raise RuntimeError(f"seedvr2-mg: clone for {d} holds {got} weights, the VAE {want_dtype}")
        _CLONES[(uid, str(d))] = p
    return [_CLONES[(uid, str(d))] for d in devices]


class _Pass:
    def __init__(self, main_model, devices, clones, match_main):
        self.main_model = main_model
        self.devices = devices
        self.clones = clones          # device -> ModelPatcher, for every device but the main one
        self.match_main = match_main


class _State:
    def __init__(self, n):
        self.results = [None] * n
        self.events = [threading.Event() for _ in range(n)]
        self.error = None
        self.stop = False
        self.done = {}

    def fail(self, e):
        if self.error is None:
            self.error = e
        self.stop = True
        for ev in self.events:
            ev.set()


class _Feed:
    """Stands in for the model inside ComfyUI's tiled_vae: each call returns the next tile's output."""

    def __init__(self, real, tiles, state):
        self.spatial_downsample_factor = real.spatial_downsample_factor
        self.temporal_downsample_factor = real.temporal_downsample_factor
        self._real, self._tiles, self._state, self.calls = real, tiles, state, 0

    def decode_output_shape(self, input_shape):
        return self._real.decode_output_shape(input_shape)

    def encode(self, tile, device=None):
        return self._take(tile)

    def slicing_decode(self, tile, output_buffer=None):
        return self._take(tile)

    def _take(self, tile):
        i = self.calls
        self.calls += 1
        if i >= len(self._tiles):
            raise RuntimeError("seedvr2-mg: tiled_vae asked for more tiles than the grid has")
        y0, y1, x0, x1 = self._tiles[i]
        if tuple(tile.shape[-2:]) != (y1 - y0, x1 - x0):
            raise RuntimeError(f"seedvr2-mg: tile {i} is {tuple(tile.shape[-2:])}, the grid says {(y1 - y0, x1 - x0)}")
        st = self._state
        while not st.events[i].wait(0.25):
            mm.throw_exception_if_processing_interrupted()
        if st.error is not None:
            raise st.error
        out, st.results[i] = st.results[i], None
        return out


def _worker(dev, model, src, is_main, encode, tiles, work, state, storage):
    try:
        with torch.inference_mode(), torch.cuda.device(dev):   # both are per thread: ComfyUI set them on its own
            while not state.stop:
                try:
                    i = work.get_nowait()
                except queue.Empty:
                    return
                y0, y1, x0, x1 = tiles[i]
                # as tiled_vae's run(): the slice made contiguous; other cards get it from a host copy of x
                tile = src[:, :, :, y0:y1, x0:x1].contiguous()
                if not is_main:
                    tile = tile.to(dev)
                if encode:
                    out = model.encode(tile)
                else:
                    model.device = dev
                    out = model.slicing_decode(tile, torch.empty(model.decode_output_shape(tile.shape), device=storage, dtype=tile.dtype))
                state.results[i] = out.to(storage)
                state.done[str(dev)] = state.done.get(str(dev), 0) + 1
                del tile, out
                state.events[i].set()
    except BaseException as e:
        state.fail(e)


def _mg_tiled_vae(x, vae_model, tile_size=(512, 512), tile_overlap=(64, 64), encode=True):
    p = _ACTIVE
    if p is None or vae_model is not p.main_model:
        return _UPSTREAM(x, vae_model, tile_size=tile_size, tile_overlap=tile_overlap, encode=encode)
    tiles, (ti_h, ti_w), whole = _tile_grid(x.shape, vae_model, tile_size, tile_overlap, encode)
    if whole or len(tiles) < 2:
        return _UPSTREAM(x, vae_model, tile_size=tile_size, tile_overlap=tile_overlap, encode=encode)

    main = _norm_device(x.device)
    workers = [(d, vae_model if d == main else p.clones[d].model) for d in p.devices]
    clones = [p.clones[d] for d in p.devices if d != main]
    # load the clones as vae.*_tiled loaded the original: fully, with the same working-set reservation
    b, c, _, h, w = x.shape
    if encode:
        mem = vae_model.comfy_memory_used_encode(x.shape, x.dtype)
    else:
        mem = vae_model.comfy_memory_used_decode((b, c, x.shape[2], min(h, ti_h), min(w, ti_w)), x.dtype)
    mm.load_models_gpu(clones, memory_required=mem, force_full_load=True)
    for cp in clones:
        cp.model.current_patcher = cp
    for d, _ in workers:
        try:
            mm.get_data_stream(d)   # created lazily into a shared dict: make them here, not in the threads
        except Exception:
            pass
    main_free = None
    if p.match_main and main in p.devices:
        main_free = vae_model.current_patcher.get_free_memory(main)

    warned = []

    def plan(device, free_memory, *args, **kwargs):
        use = free_memory
        device = _norm_device(device)
        if main_free is not None and device != main:
            if free_memory >= main_free:
                use = main_free
            elif not warned:
                warned.append(1)
                logging.warning("seedvr2-mg: %s has %.2f GiB free, %s %.2f GiB: its tiles may slice differently",
                                device, free_memory / 2**30, main, main_free / 2**30)
        with _HOST_LOCK:
            out = _UPSTREAM_PLAN(device, use, *args, **kwargs)
        logging.info("seedvr2-mg: %s plans with %.2f GiB (sees %.2f): %d latent(s)/slice, offload=%s",
                     device, use / 2**30, free_memory / 2**30, out[0], out[1].offload)
        return out

    def offload(*args, **kwargs):
        with _HOST_LOCK:
            return _UPSTREAM_OFFLOAD(*args, **kwargs)

    storage = mm.intermediate_device()
    x_host = x.to("cpu")   # the source for the other cards, and what tiled_vae slices (its slices are not used)
    state = _State(len(tiles))
    work = queue.Queue()
    for i in range(len(tiles)):
        work.put(i)
    feed = _Feed(vae_model, tiles, state)
    svae._plan_pass, svae._offload_caches_for = plan, offload
    threads = [threading.Thread(target=_worker, name=f"seedvr2-mg-{d}", daemon=True,
                                args=(d, m, x if d == main else x_host, d == main, encode, tiles, work, state, storage))
               for d, m in workers]
    t0 = time.perf_counter()
    try:
        for t in threads:
            t.start()
        result = _UPSTREAM(x_host, feed, tile_size=tile_size, tile_overlap=tile_overlap, encode=encode)
        if feed.calls != len(tiles):
            raise RuntimeError(f"seedvr2-mg: tiled_vae took {feed.calls} tiles, the grid has {len(tiles)}")
    except BaseException as e:
        state.fail(e)
        raise
    finally:
        state.stop = True
        for t in threads:
            t.join()
        svae._plan_pass, svae._offload_caches_for = _UPSTREAM_PLAN, _UPSTREAM_OFFLOAD
    logging.info("seedvr2-mg: %s of %s: %d tiles in %.1f s (%s)", "encode" if encode else "decode",
                 tuple(x.shape), len(tiles), time.perf_counter() - t0,
                 ", ".join(f"{k}: {v}" for k, v in sorted(state.done.items())))
    return result


def _run(vae, devices, plan_memory, call):
    global _ACTIVE
    if not isinstance(getattr(vae, "first_stage_model", None), svae.VideoAutoencoderKLWrapper):
        raise ValueError("seedvr2-mg: these nodes take the SeedVR2 VAE")
    devices = _parse_devices(devices)
    main = _norm_device(vae.device)
    extra = [d for d in devices if d != main]
    if not extra:
        return call()
    if not _upstream_ok():
        logging.warning("seedvr2-mg: ComfyUI's SeedVR2 tiled_vae changed; running on %s only", main)
        return call()
    with _LOCK:
        clones = _clones_for(vae, extra)
        _ACTIVE = _Pass(vae.first_stage_model, devices, dict(zip(extra, clones)), plan_memory == "match_main")
        svae.tiled_vae = _mg_tiled_vae
        try:
            return call()
        finally:
            svae.tiled_vae = _UPSTREAM
            _ACTIVE = None


_DEVICES = ("STRING", {"default": "cuda:0,cuda:1", "tooltip": "Cards to spread the tiles over, e.g. cuda:0,cuda:1. "
                                                                 "The VAE's own card is the main one."})
_PLAN = (["match_main", "per_device"], {"default": "match_main", "advanced": True,
          "tooltip": "match_main: the other cards slice a tile's frames as the main card would (identical output). "
                     "per_device: each card plans from its own free memory."})


class SeedVR2MultiGPUVAEEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pixels": ("IMAGE",), "vae": ("VAE",), "devices": _DEVICES,
                             "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 64}),
                             "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
                             "plan_memory": _PLAN}}
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    CATEGORY = "model/latent"

    def encode(self, pixels, vae, devices, tile_size, overlap, plan_memory="match_main"):
        # VAEEncodeTiled's call, with its temporal defaults (SeedVR2 ignores them)
        t = _run(vae, devices, plan_memory, lambda: vae.encode_tiled(pixels, tile_x=tile_size, tile_y=tile_size, overlap=overlap,
                                                                      tile_t=64, overlap_t=8))
        return ({"samples": t},)


class SeedVR2MultiGPUVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",), "devices": _DEVICES,
                             "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 32}),
                             "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
                             "plan_memory": _PLAN}}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "model/latent"

    def decode(self, samples, vae, devices, tile_size, overlap, plan_memory="match_main"):
        # VAEDecodeTiled's argument handling, with its temporal defaults
        if tile_size < overlap * 4:
            overlap = tile_size // 4
        temporal_size, temporal_overlap = 64, 8
        tc = vae.temporal_compression_decode()
        if tc is not None:
            temporal_size = max(2, temporal_size // tc)
            temporal_overlap = max(1, min(temporal_size // 2, temporal_overlap // tc))
        else:
            temporal_size = temporal_overlap = None
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        compression = vae.spacial_compression_decode()
        images = _run(vae, devices, plan_memory, lambda: vae.decode_tiled(
            latent, tile_x=tile_size // compression, tile_y=tile_size // compression, overlap=overlap // compression,
            tile_t=temporal_size, overlap_t=temporal_overlap))
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


class SeedVR2MultiGPUSaveTensor:
    """Writes an IMAGE and/or LATENT unrounded to <output>/<prefix>.safetensors, for bitwise comparisons."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename_prefix": ("STRING", {"default": "tensors/out"})},
                "optional": {"image": ("IMAGE",), "latent": ("LATENT",)}}
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "_for_testing"

    def save(self, filename_prefix, image=None, latent=None):
        import folder_paths
        import safetensors.torch
        out = {}
        if image is not None:
            out["image"] = image.detach().contiguous().cpu()
        if latent is not None:
            out["latent"] = latent["samples"].detach().contiguous().cpu()
        root = os.path.realpath(folder_paths.get_output_directory())
        path = os.path.realpath(os.path.join(root, f"{filename_prefix}.safetensors"))
        if os.path.commonpath([root, path]) != root:
            raise ValueError("seedvr2-mg: filename_prefix leaves the output directory")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        safetensors.torch.save_file(out, path)
        return {}


NODE_CLASS_MAPPINGS = {
    "SeedVR2MultiGPUVAEEncode": SeedVR2MultiGPUVAEEncode,
    "SeedVR2MultiGPUVAEDecode": SeedVR2MultiGPUVAEDecode,
    "SeedVR2MultiGPUSaveTensor": SeedVR2MultiGPUSaveTensor,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SeedVR2MultiGPUVAEEncode": "VAE Encode (SeedVR2, multi-GPU tiles)",
    "SeedVR2MultiGPUVAEDecode": "VAE Decode (SeedVR2, multi-GPU tiles)",
    "SeedVR2MultiGPUSaveTensor": "Save Tensor (safetensors, debug)",
}
