"""lanczos_threads: ComfyUI's lanczos resize (ImageScale / upscale_method "lanczos", used by the SeedVR2 workflow to
bring a clip to its target size) resizes frame by frame with PIL on one CPU thread: 1.0-1.4 s for 21 frames
1024x768 -> 1536x1152, ~6 s for a 121-frame clip. PIL releases the GIL in resize, so the frames go through a thread
pool here; each frame is the same PIL call on the same uint8 image, so the result is bitwise identical.
LANCZOS_THREADS=0 keeps the original; LANCZOS_THREADS=N sets the pool size (default: CPU count, at most 16)."""
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

NODE_CLASS_MAPPINGS = {}
_N = int(os.environ.get("LANCZOS_THREADS", str(min(16, os.cpu_count() or 1))))
_POOL = None


def _one(image, width, height):
    img = Image.fromarray(np.clip(255. * image.numpy(), 0, 255).astype(np.uint8))
    img = img.resize((width, height), resample=Image.Resampling.LANCZOS)
    t = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(t).movedim(-1, 0) if t.ndim == 3 else torch.from_numpy(t)


def lanczos(samples, width, height):
    global _POOL
    if samples.ndim == 4:
        samples = samples.squeeze(1) if samples.shape[1] == 1 else samples.movedim(1, -1)
    frames = samples.cpu()
    if len(frames) < 2:
        images = [_one(f, width, height) for f in frames]
    else:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(_N, thread_name_prefix="lanczos")
        images = list(_POOL.map(lambda f: _one(f, width, height), frames))
    return torch.stack(images).to(samples.device, samples.dtype)


if _N > 1:
    import comfy.utils
    comfy.utils.lanczos = lanczos
    logging.info("lanczos_threads: lanczos resize over %d threads", _N)
