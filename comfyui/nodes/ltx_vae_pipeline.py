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


def decode_tiled_3d(self, samples, tile_t=999, tile_x=32, tile_y=32, overlap=(1, 8, 8)):
    tile = (tile_t, tile_x, tile_y)
    ov = list(overlap) if isinstance(overlap, (tuple, list)) else [overlap] * 3
    grid = _tile_grid(samples.shape, tile, ov)
    if (not isinstance(getattr(self, "first_stage_model", None), ltxvae.VideoVAE) or grid is None or len(grid) < 2
            or samples.shape[0] != 1):
        return _orig_decode_tiled_3d(self, samples, tile_t=tile_t, tile_x=tile_x, tile_y=tile_y, overlap=overlap)

    dev, model = self.device, self.first_stage_model
    decode = lambda a: model.decode(a.to(self.vae_dtype).to(dev)).to(dtype=self.vae_output_dtype())
    storage = self.output_device
    done = queue.Queue()
    slots = threading.Semaphore(_AHEAD)
    stop = threading.Event()

    def worker():
        try:
            with torch.inference_mode(), torch.cuda.device(dev):
                for i, sl in enumerate(grid):
                    while not slots.acquire(timeout=0.25):
                        if stop.is_set():
                            return
                    if stop.is_set():
                        return
                    done.put((i, decode(_cut(samples, sl)).to(storage), None))
        except BaseException as e:
            done.put((None, None, e))

    calls = [0]

    def feed(s_in):
        i = calls[0]
        calls[0] += 1
        want = tuple(l for _, l in grid[i]) if i < len(grid) else None
        if want is None or tuple(s_in.shape[2:]) != want:
            raise RuntimeError(f"ltx_vae_pipeline: tile {i} is {tuple(s_in.shape[2:])}, the grid says {want}")
        while True:
            try:
                j, out, err = done.get(timeout=0.25)
                break
            except queue.Empty:
                mm.throw_exception_if_processing_interrupted()
        if err is not None:
            raise err
        if j != i:
            raise RuntimeError(f"ltx_vae_pipeline: got tile {j}, expected {i}")
        slots.release()
        return out

    t0 = time.perf_counter()
    th = threading.Thread(target=worker, name="ltx-vae-pipeline", daemon=True)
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
        th.join()
    logging.info("ltx_vae_pipeline: %d tiles of %s in %.1f s", len(grid), tuple(samples.shape), time.perf_counter() - t0)
    return out


def _upstream_ok():
    try:
        return (_src_sha(comfy.utils.tiled_scale_multidim) == _SHA["tiled_scale_multidim"]
                and _src_sha(comfy.sd.VAE.decode_tiled_3d) == _SHA["decode_tiled_3d"])
    except (OSError, TypeError):
        return False


if os.environ.get("LTX_VAE_PIPELINE", "1") == "1":
    if _upstream_ok():
        comfy.sd.VAE.decode_tiled_3d = decode_tiled_3d
        logging.info("ltx_vae_pipeline: LTX tiled VAE decode overlaps the decode with the blending")
    else:
        logging.warning("ltx_vae_pipeline: ComfyUI's tiled decode changed; not enabled")
