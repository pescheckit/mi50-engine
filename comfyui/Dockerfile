# ComfyUI for the MI50 (gfx906), with the GPU-Tuning node's gfx906 kernels.
# AMD's PyTorch dropped gfx906. The base is our vLLM image (vllm/Dockerfile): ttdxq's PyTorch 2.15 for gfx906 with
# triton 3.9 on ROCm 10.1 libraries. That is the stack LaoBro/ComfyUI-GPU-Tuning was measured on, and its int8 and
# fp16 paths need triton, which mixa3607's gfx906 PyTorch does not ship (that build: Dockerfile.mixa).
# On top, all pinned: ComfyUI, city96's GGUF loader, and LaoBro's GPU-Tuning node with its HIP kernels rebuilt
# here for this image's HIP.
#   docker build -t mi50/comfyui comfyui/            (--build-arg BASE=<local vLLM image> to skip the pull)
ARG BASE=ghcr.io/pescheckit/mi50-vllm:ttdxq-1211
FROM ${BASE}
ARG COMFY_REF=81ede5430d11d1b4020e8bf0d84fbf990896696e
ARG GGUF_REF=6ea2651e7df66d7585f6ffee804b20e92fb38b8a
ARG TUNE_REF=dc5dc24121335e1929230d93241031c93de7c161
# Puts each loader (text encoder, model, VAE) on a card of its choice. Archived upstream 2026-09-30; last commit.
ARG MULTIGPU_REF=37a73feda5804045e4f39d8c640905d62a2169d1
# Viggle's Qwen-Image 2.1 turbo nodes (sigmas with its resolution shift, unmerged LoRA): one file, Qwen research license.
ARG VIGGLE_REF=009a44a895ef85f7e643c80fdca9543795248867
RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*
WORKDIR /comfyui
# torch, torchvision, torchaudio and triton stay the gfx906 builds: ComfyUI's requirements leave them unpinned.
RUN git clone -q https://github.com/Comfy-Org/ComfyUI . && git checkout -q "$COMFY_REF" \
    && python -c "import importlib.metadata as m; [print(f'{p}=={m.version(p)}') for p in ('torch', 'torchvision', 'torchaudio', 'triton')]" > /tmp/keep.txt \
    && uv pip install --no-cache --python /opt/venv/bin/python -c /tmp/keep.txt -r requirements.txt \
    && git clone -q https://github.com/city96/ComfyUI-GGUF custom_nodes/ComfyUI-GGUF \
    && git -C custom_nodes/ComfyUI-GGUF checkout -q "$GGUF_REF" \
    && uv pip install --no-cache --python /opt/venv/bin/python -c /tmp/keep.txt -r custom_nodes/ComfyUI-GGUF/requirements.txt \
    && git clone -q https://github.com/LaoBro/ComfyUI-GPU-Tuning custom_nodes/ComfyUI-GPU-Tuning \
    && git -C custom_nodes/ComfyUI-GPU-Tuning checkout -q "$TUNE_REF" \
    && git clone -q https://github.com/pollockjj/ComfyUI-MultiGPU custom_nodes/ComfyUI-MultiGPU \
    && git -C custom_nodes/ComfyUI-MultiGPU checkout -q "$MULTIGPU_REF" \
    && curl -sfL -o custom_nodes/viggle_turbo.py \
       "https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo/resolve/$VIGGLE_REF/comfyui/viggle_turbo.py" \
    && cd custom_nodes/ComfyUI-GPU-Tuning && python tools/build_hip_attn.py --force --arch gfx906 \
    && python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
# hip_attn: launch heads fastest (blockIdx.x = b*H+h, blockIdx.y = query tile). Resident blocks then share the same
# key rows across heads instead of all walking one head whose rows are H*D*2 bytes apart. Only block order changes:
# output is bitwise identical (torch.equal, dense + sparse). S=14080/H=32: 1.45x, S=32640: 2.08x, images +0.6-1.2%.
RUN cd /comfyui/custom_nodes/ComfyUI-GPU-Tuning && python - <<'PATCH' && python tools/build_hip_attn.py --force --arch gfx906
p = "arch/gfx906/kernels/hip_attn.cu"
s = open(p).read()
edits = [
    ("    const int bh = blockIdx.y;\n    const int b = bh / H, h = bh - b * H;\n    const int sq0 = blockIdx.x * NQ;\n",
     "    const int bh = blockIdx.x;\n    const int qb = blockIdx.y;\n    const int b = bh / H, h = bh - b * H;\n    const int sq0 = qb * NQ;\n"),
    ("    const int row_base = bh * NQB + blockIdx.x;\n", "    const int row_base = bh * NQB + qb;\n"),
    ("    const dim3 grid((SQ + NQ - 1) / NQ, B * H);\n",
     "    if ((SQ + NQ - 1) / NQ > 65535) return -2;\n    const dim3 grid(B * H, (SQ + NQ - 1) / NQ);\n"),
    ("    const dim3 grid(NQB, B * H);\n", "    if (NQB > 65535) return -2;\n    const dim3 grid(B * H, NQB);\n"),
]
for old, new in edits:
    assert s.count(old) == 1, ("hip_attn.cu grid/block mapping changed upstream", old)
    s = s.replace(old, new)
assert "blockIdx.x" in s and s.count("blockIdx.") == 2, "unexpected blockIdx use in hip_attn.cu"
open(p, "w").write(s)
print("patched hip_attn.cu: heads-fastest grid")
PATCH
# GPU-Tuning's attention wrapper takes no positional mask, but Lumina-class models (Z-Image, Ming-Image) pass one:
# "gfx906_attention_containers() takes 4 positional arguments but 5 were given". Forward it; for text-to-image the
# mask is None, so these models stay on the hip kernel. Fails the build if upstream changes the line.
RUN python - <<'PATCH'
p = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/gpu_tuning.py"
s = open(p).read()
old = """    def gfx906_attention_containers(q, k, v, heads, **kwargs):
        return gfx906_attention(q.take(), k.take(), v.take(), heads, **kwargs)"""
new = """    def gfx906_attention_containers(q, k, v, heads, mask=None, *args, **kwargs):
        return gfx906_attention(q.take(), k.take(), v.take(), heads, mask, *args, **kwargs)"""
assert s.count(old) == 1, "gfx906_attention_containers changed upstream"
open(p, "w").write(s.replace(old, new))
print("patched gfx906_attention_containers")
PATCH
# ComfyUI-MultiGPU (archived at its last commit) replaces ComfyUI's global load_models_gpu and imports
# lowvram_available, which ComfyUI v0.49 removed (partial loading is always available there). Without this, any
# model larger than its card fails to load in every workflow, with or without a MultiGPU node.
RUN python - <<'PATCH'
p = "/comfyui/custom_nodes/ComfyUI-MultiGPU/distorch_2.py"
s = open(p).read()
old = "            from comfy.model_management import VRAMState, vram_state, lowvram_available, MIN_WEIGHT_MEMORY_RATIO\n"
new = ("            from comfy.model_management import VRAMState, vram_state, MIN_WEIGHT_MEMORY_RATIO\n"
       "            lowvram_available = getattr(mm, \"lowvram_available\", True)\n")
assert s.count(old) == 1, "ComfyUI-MultiGPU load_models_gpu import changed"
open(p, "w").write(s.replace(old, new))
print("patched ComfyUI-MultiGPU lowvram_available")
PATCH
# GPU-Tuning wraps comfy.model_prefetch.prefetch_queue_pop, which only runs when a model is streamed because it is
# larger than its card (video). ComfyUI v0.49 added a malloc_close_scope argument the wrapper rejects: pass it on.
RUN python - <<'PATCH'
p = "/comfyui/custom_nodes/ComfyUI-GPU-Tuning/patches/textgen/resident_graph.py"
s = open(p).read()
pairs = [
    ("                           enable_graph=False, generator=None, malloc_scope=None):\n",
     "                           enable_graph=False, generator=None, malloc_scope=None, **kwargs):\n"),
    ("            return original(queue, device, module, dtype, core, enable_graph,\n                            generator, malloc_scope)\n",
     "            return original(queue, device, module, dtype, core, enable_graph,\n                            generator, malloc_scope, **kwargs)\n"),
    ("        return original(queue, device, module, dtype, graphed_core, False,\n                        generator, malloc_scope)\n",
     "        return original(queue, device, module, dtype, graphed_core, False,\n                        generator, malloc_scope, **kwargs)\n"),
]
n = {0: 1, 1: 2, 2: 1}
for i, (a, b) in enumerate(pairs):
    assert s.count(a) == n[i], ("prefetch_queue_pop wrapper changed upstream", i, s.count(a))
    s = s.replace(a, b)
open(p, "w").write(s)
print("patched GPU-Tuning prefetch_queue_pop")
PATCH
# Video VAE next to a big text encoder (LTX-2.5: Gemma 24 GiB and the fp32 VAE on one card): ComfyUI frees only what the
# VAE's estimate asks for and unloads the encoder partially. The LTX estimate is ~2 GiB short of the real fp32 peak
# (6.6 GiB per 512/64 tile, estimate 4.7) and the partial unload leaves the card fragmented, so the decode runs out of
# memory. When a video VAE does not fit next to the other models on its card, unload those completely first. Output
# is unchanged (bit-identical to a decode on an emptied card); if it fits, nothing is unloaded, as before.
RUN python - <<'PATCH'
p = "/comfyui/comfy/sd.py"
s = open(p).read()
a = "    def decode_tiled_(self, samples, tile_x=64, tile_y=64, overlap = 16):\n"
b = "model_management.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)"
assert s.count(a) == 1 and s.count(b) == 5, ("VAE load calls changed upstream", s.count(a), s.count(b))
s = s.replace(a, '''    def _video_vae_make_room(self, memory_required):
        """pescheck: a video VAE that does not fit next to the other models on its card unloads them completely."""
        if self.latent_dim != 3 or self.not_video:
            return
        need = memory_required + max(0, self.patcher.model_size() - self.patcher.loaded_size()) + model_management.extra_reserved_memory()
        if model_management.get_free_memory(self.device) >= need:
            return
        keep = [m for m in model_management.current_loaded_models if m.model is self.patcher]
        logging.info("Video VAE: unloading the other models on %s before it runs", self.device)
        model_management.free_memory(1e32, self.device, keep_loaded=keep)

''' + a)
s = s.replace(b, "self._video_vae_make_room(memory_used); " + b)
open(p, "w").write(s)
print("patched video VAE to unload the other models on its card when it does not fit")
PATCH
# SeedVR2 VAE: ComfyUI takes a channels_last_3d path for fp16 that only pays off with comfy_kitchen's kernels
# (CUDA, RDNA3/4). On gfx906 kitchen has no HIP backend, so every conv3d ran in that layout on MIOpen and the memory
# planner assumed the kitchen footprint, ran out of memory and fell back to slow tiles. Take ByteDance's NCDHW path
# and ComfyUI's own plain-path memory factors there: 21 frames at 1536x1152 encode+decode 200 s instead of 15+ min.
RUN python - <<'PATCH'
p = "/comfyui/comfy/ldm/seedvr/vae.py"
s = open(p).read()
a = "    return x.is_cuda and x.dtype == torch.float16 and x.dim() == 5\n"
b = "    return 1 if dtype == torch.float16 else factor * dtype.itemsize / 2\n"
c = "_CL = torch.channels_last_3d\n"
assert s.count(a) == 1 and s.count(b) == 1 and s.count(c) == 1, "seedvr vae layout code changed upstream"
s = s.replace(c, c + "from comfy_kitchen.registry import registry as _ck_registry\n"
                      "_CK_LAYOUT_OK = torch.version.hip is None or _ck_registry.is_available(\"hip\")\n")
s = s.replace(a, "    return _CK_LAYOUT_OK and x.is_cuda and x.dtype == torch.float16 and x.dim() == 5\n")
s = s.replace(b, "    return 1 if (dtype == torch.float16 and _CK_LAYOUT_OK) else factor * dtype.itemsize / 2\n")
open(p, "w").write(s)
print("patched SeedVR2 VAE layout for gfx906")
PATCH
# SeedVR2 7B in fp16: the text tokens' residual stream reaches 1.1e5 (fp16 tops out at 65504), goes inf at block 4
# and every frame comes out black. Keep the residual stream (and norms, modulation, gates) in fp32 and run only the
# matmuls and attention in fp16. bf16/fp32 compute is untouched. 9 frames 512x384 and 21 frames 1536x1152 match
# fp32 compute at the fp32-vs-fp32 noise floor (64 dB); 21 frames 1536x1152 DiT 23 s instead of 38 s.
RUN python - <<'PATCH'
p = "/comfyui/comfy/ldm/seedvr/model.py"
s = open(p).read()
a = ("        vid_attn, txt_attn = self._norm_ada_in(self.attn_norm, vid, txt, \"attn\", ada_kwargs)\n"
     "        vid_attn, txt_attn = self.attn(vid_attn, txt_attn, vid_shape, txt_shape, cache)\n")
b = ("        emb = self.emb_in(timestep, device=vid.device, dtype=vid.dtype)\n"
     "\n"
     "        for i, block in enumerate(self.blocks):\n")
c = "        if self.vid_out_norm:\n            vid = self.vid_out_norm(vid)\n"
d = "    def _chunked_mlp(\n"
assert s.count(a) == 1 and s.count(b) == 1 and s.count(c) == 1 and s.count(d) == 1, "SeedVR2 block code changed upstream"
s = s.replace(d, '''    def _forward_fp16_compute(self, vid, txt, vid_shape, txt_shape, cache, ada_kwargs):
        """vid/txt/emb arrive in fp32; only the matmuls and attention run in fp16."""
        h = torch.float16
        vid_attn, txt_attn = self.attn_norm(vid, txt)
        vid_attn, txt_attn = self.ada(vid_attn, txt_attn, layer="attn", mode="in", **ada_kwargs)
        vid_attn, txt_attn = self.attn(vid_attn.to(h), txt_attn.to(h), vid_shape, txt_shape, cache)
        vid_attn, txt_attn = self.ada(vid_attn.float(), txt_attn.float(), layer="attn", mode="out", **ada_kwargs)
        vid_attn, txt_attn = (vid_attn + vid), (txt_attn + txt)

        vid_mlp, txt_mlp = self.mlp_norm(vid_attn, txt_attn)
        vid_mlp, txt_mlp = self.ada(vid_mlp, txt_mlp, layer="mlp", mode="in", **ada_kwargs)
        if not self.mlp.vid_only:
            txt_mlp = txt_mlp.to(h)
        vid_mlp, txt_mlp = self._chunked_mlp(vid_mlp.to(h), txt_mlp)
        vid_mlp, txt_mlp = self.ada(vid_mlp.float(), txt_mlp.float(), layer="mlp", mode="out", **ada_kwargs)
        return (vid_mlp + vid_attn), (txt_mlp + txt_attn), vid_shape, txt_shape

''' + d, 1)
s = s.replace(a, '''        if getattr(self, "fp16_compute", False):
            return self._forward_fp16_compute(vid, txt, vid_shape, txt_shape, cache, ada_kwargs)
''' + a, 1)
s = s.replace(b, b.replace("        for i, block", '''        # fp16 compute: the residual stream stays fp32 (see _forward_fp16_compute)
        fp16_compute = vid.dtype == torch.float16
        for block in self.blocks:
            block.fp16_compute = fp16_compute
        if fp16_compute:
            vid, txt, emb = vid.float(), txt.float(), emb.float()

        for i, block'''), 1)
s = s.replace(c, '''        if fp16_compute:
            vid = vid.half()
''' + c, 1)
open(p, "w").write(s)
print("patched SeedVR2 fp16 compute with an fp32 residual stream")
PATCH
# SeedVR2 VAE over several cards: the spatial tiles of ComfyUI's tiled encode/decode go to a worker per card, and
# ComfyUI's own tiled_vae blends them in its order, so the output is that of the single-card tiled path.
COPY <<'PY' /comfyui/custom_nodes/seedvr2_multigpu_vae.py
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
PY
# SeedVR2 chunks over several cards: each temporal chunk is an independent sampler call, so the chunks run in
# parallel on the listed cards (cached model copy per extra card). Bit-identical to one card; 41 frames at
# 1536x1152 sample in 23 s instead of 42 s on two MI50s.
COPY <<'PY' /comfyui/custom_nodes/seedvr2_multigpu_chunks.py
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
PY
# Z-Image / Lumina 2 blocks: QK-norm + RoPE, norm + adaLN scale, clamp + norm + tanh gate + residual, and the
# SiLU gate as one Triton kernel each instead of ~16 launches a block. fp32 inside, one rounding.
# Off by default (output differs slightly); COMFY_FUSED_LUMINA=1 turns it on.
COPY <<'PY' /comfyui/custom_nodes/fused_lumina.py
"""Fused kernels for Lumina-class DiTs (Z-Image, Lumina 2), in Triton.

ComfyUI's JointTransformerBlock runs each half of a block as separate launches over the whole [tokens, dim]
activation: RMSNorm, then x * (1 + scale); after attention or the MLP: nan_to_num (fp16 clamp), RMSNorm,
tanh(gate) * y, x + y. The MLP gate is silu(w1 x) * (w3 x) followed by the clamp again. QK-norm + RoPE goes to
comfy-kitchen's rms_rope, whose Triton kernel is slower on gfx906 than the eager ops (~3.4 ms a call at 1024 px).
This node replaces them with four kernels, one pass each:

  qk_rms_rope:   rmsnorm(q) * wq and rmsnorm(k) * wk, then the RoPE rotation, all heads of a token per program
  rms_mod:       rmsnorm(x) * w * (1 + scale)
  gate_residual: x + tanh(gate) * rmsnorm(clamp(a)) * w
  silu_mul:      clamp(silu(a) * b)

Arithmetic is fp32 inside each kernel with one rounding to the activation dtype at the end, so results differ
from the unfused path only by fp16 rounding of the intermediates. Applies only to fp16/bf16 GPU tensors outside
training and without timestep_zero_index (edit models); rms_rope is replaced only for calls from Lumina's
JointAttention. Everything else takes the original code. Off by default (output differs slightly); COMFY_FUSED_LUMINA=1 turns it on.
"""

import logging
import os
import threading

import torch

NODE_CLASS_MAPPINGS = {}

try:
    import triton
    import triton.language as tl
except ImportError:  # no triton: leave ComfyUI as it is
    triton = None

if triton is not None:

    @triton.jit
    def _rms_mod_kernel(X, W, S, Y, n_cols, rows_per_batch, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        b = row // rows_per_batch
        cols = tl.arange(0, BLOCK)
        m = cols < n_cols
        x = tl.load(X + row * n_cols + cols, mask=m, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)
        w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
        s = tl.load(S + b * n_cols + cols, mask=m, other=0.0).to(tl.float32)
        y = x * r * w * (1.0 + s)
        tl.store(Y + row * n_cols + cols, y.to(Y.dtype.element_ty), mask=m)

    @triton.jit
    def _gate_residual_kernel(A, W, G, R, Y, n_cols, rows_per_batch, eps,
                              CLAMP: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        b = row // rows_per_batch
        cols = tl.arange(0, BLOCK)
        m = cols < n_cols
        a = tl.load(A + row * n_cols + cols, mask=m, other=0.0).to(tl.float32)
        if CLAMP:  # clamp_fp16: nan -> 0, +-inf -> +-65504
            a = tl.where(a != a, 0.0, a)
            a = tl.minimum(tl.maximum(a, -65504.0), 65504.0)
        r = tl.rsqrt(tl.sum(a * a, axis=0) / n_cols + eps)
        w = tl.load(W + cols, mask=m, other=0.0).to(tl.float32)
        g = tl.load(G + b * n_cols + cols, mask=m, other=0.0).to(tl.float32)
        # tanh(g) = 1 - 2 / (exp(2g) + 1), exact at the limits
        t = 1.0 - 2.0 / (tl.exp(2.0 * g) + 1.0)
        res = tl.load(R + row * n_cols + cols, mask=m, other=0.0).to(tl.float32)
        y = res + t * (a * r * w)
        tl.store(Y + row * n_cols + cols, y.to(Y.dtype.element_ty), mask=m)

    @triton.jit
    def _silu_mul_kernel(A, B, Y, n, CLAMP: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        a = tl.load(A + offs, mask=m, other=0.0).to(tl.float32)
        b = tl.load(B + offs, mask=m, other=0.0).to(tl.float32)
        y = a / (1.0 + tl.exp(-a)) * b
        if CLAMP:
            y = tl.where(y != y, 0.0, y)
            y = tl.minimum(tl.maximum(y, -65504.0), 65504.0)
        tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=m)

    @triton.jit
    def _rms_rope_head(X, W, O, src, dst, m, i, f00, f01, f10, f11, eps, D: tl.constexpr):
        xe = tl.load(X + src, mask=m, other=0.0).to(tl.float32)
        xo = tl.load(X + src + 1, mask=m, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(xe * xe + xo * xo, axis=1) / D + eps)[:, None]
        ye = xe * r * tl.load(W + 2 * i).to(tl.float32)
        yo = xo * r * tl.load(W + 2 * i + 1).to(tl.float32)
        tl.store(O + dst, (f00 * ye + f01 * yo).to(O.dtype.element_ty), mask=m)
        tl.store(O + dst + 1, (f10 * ye + f11 * yo).to(O.dtype.element_ty), mask=m)

    @triton.jit
    def _qk_rms_rope_kernel(Q, K, WQ, WK, F, OQ, OK, L, H, sb, sl, sh, fb, fl, fh, fi, fr, fc, eps,
                            HP: tl.constexpr, HALF: tl.constexpr):
        # one program per token: all heads of q and k, rmsnorm over the head dim, then the 2x2 rotation per pair
        pid = tl.program_id(0)
        b = pid // L
        l = pid - b * L
        h = tl.arange(0, HP)[:, None]
        i = tl.arange(0, HALF)[None, :]
        m = (h < H) & (i < HALF)
        fbase = F + b * fb + l * fl + h * fh + i * fi
        f00 = tl.load(fbase, mask=m, other=0.0).to(tl.float32)
        f01 = tl.load(fbase + fc, mask=m, other=0.0).to(tl.float32)
        f10 = tl.load(fbase + fr, mask=m, other=0.0).to(tl.float32)
        f11 = tl.load(fbase + fr + fc, mask=m, other=0.0).to(tl.float32)
        src = b * sb + l * sl + h * sh + 2 * i
        dst = ((b * L + l) * H + h) * (2 * HALF) + 2 * i
        _rms_rope_head(Q, WQ, OQ, src, dst, m, i, f00, f01, f10, f11, eps, 2 * HALF)
        _rms_rope_head(K, WK, OK, src, dst, m, i, f00, f01, f10, f11, eps, 2 * HALF)


def _block(n_cols):
    return triton.next_power_of_2(n_cols)


def rms_mod(x, weight, scale, eps):
    """rmsnorm(x) * weight * (1 + scale[:, None]); x [B, L, D], scale [B, D]."""
    B, L, D = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)
    _rms_mod_kernel[(B * L,)](x, weight.contiguous(), scale.contiguous(), y, D, L, eps,
                              BLOCK=_block(D), num_warps=8)
    return y


def gate_residual(a, weight, gate, residual, eps):
    """residual + tanh(gate[:, None]) * rmsnorm(clamp_fp16(a)) * weight."""
    B, L, D = a.shape
    a = a.contiguous()
    residual = residual.contiguous()
    y = torch.empty_like(residual)
    _gate_residual_kernel[(B * L,)](a, weight.contiguous(), gate.contiguous(), residual, y, D, L, eps,
                                    CLAMP=a.dtype == torch.float16, BLOCK=_block(D), num_warps=8)
    return y


def silu_mul(a, b):
    """clamp_fp16(silu(a) * b)."""
    a = a.contiguous()
    b = b.contiguous()
    y = torch.empty_like(a)
    n = a.numel()
    BLOCK = 2048
    _silu_mul_kernel[(triton.cdiv(n, BLOCK),)](a, b, y, n, CLAMP=a.dtype == torch.float16, BLOCK=BLOCK,
                                               num_warps=8)
    return y


def qk_rms_rope(q, k, freqs_cis, q_scale, k_scale, eps):
    """comfy-kitchen rms_rope for [B, L, H, D] q/k (any row strides) and freqs_cis broadcast to [B, L, H, D/2, 2, 2].
    Returns None when the shapes do not fit, so the caller can use the original."""
    if (q.dim() != 4 or q.shape != k.shape or q.stride() != k.stride() or q.stride(-1) != 1 or q.dtype != k.dtype
            or q.dtype not in (torch.float16, torch.bfloat16) or not q.is_cuda):
        return None
    B, L, H, D = q.shape
    if D % 2 or D > 256 or D != triton.next_power_of_2(D) or H > 64:
        return None
    try:
        f = freqs_cis.expand(B, L, H, D // 2, 2, 2)
    except RuntimeError:
        return None
    oq = torch.empty(B, L, H, D, dtype=q.dtype, device=q.device)
    ok = torch.empty_like(oq)
    _qk_rms_rope_kernel[(B * L,)](q, k, q_scale.contiguous(), (q_scale if k_scale is None else k_scale).contiguous(),
                                  f, oq, ok, L, H, q.stride(0), q.stride(1), q.stride(2), *f.stride(),
                                  eps, HP=triton.next_power_of_2(H), HALF=D // 2, num_warps=8)
    return oq, ok


def _usable(x):
    return x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) and x.dim() == 3


def _eps(norm, x):
    return norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps


def _install():
    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops
    from comfy.ldm.lumina import model as lumina

    if getattr(lumina.JointTransformerBlock, "_fused_lumina", False):
        return
    block_forward = lumina.JointTransformerBlock.forward
    silu_gating = lumina.FeedForward._forward_silu_gating

    def norm_weight(norm, x):
        w, _, stream = comfy.ops.cast_bias_weight(norm, x, offloadable=True)
        return w, stream

    def fused_rms_mod(norm, x, scale):
        w, stream = norm_weight(norm, x)
        y = rms_mod(x, w, scale.to(x.dtype), _eps(norm, x))
        comfy.ops.uncast_bias_weight(norm, w, None, stream)
        return y

    def fused_gate_residual(norm, a, gate, x):
        w, stream = norm_weight(norm, a)
        y = gate_residual(a, w, gate.to(a.dtype), x, _eps(norm, a))
        comfy.ops.uncast_bias_weight(norm, w, None, stream)
        return y

    def forward(self, x, x_mask, freqs_cis, adaln_input=None, timestep_zero_index=None, transformer_options={}):
        if (not self.modulation or timestep_zero_index is not None or comfy.model_management.in_training
                or not _usable(x) or x.shape[-1] != self.dim):
            return block_forward(self, x, x_mask, freqs_cis, adaln_input=adaln_input,
                                 timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)
        comfy.ops.run_every_op()
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln_input).chunk(4, dim=1)
        a = self.attention(fused_rms_mod(self.attention_norm1, x, scale_msa), x_mask, freqs_cis,
                           transformer_options=transformer_options)
        x = fused_gate_residual(self.attention_norm2, a, gate_msa, x)
        f = self.feed_forward(fused_rms_mod(self.ffn_norm1, x, scale_mlp))
        return fused_gate_residual(self.ffn_norm2, f, gate_mlp, x)

    def forward_silu_gating(self, x1, x3):
        if x1.is_cuda and x1.dtype in (torch.float16, torch.bfloat16) and x1.shape == x3.shape:
            return silu_mul(x1, x3)
        return silu_gating(self, x1, x3)

    # QK-norm + RoPE: JointAttention calls comfy.quant_ops.ck.rms_rope; serve those calls (and only those) here.
    ck = comfy.quant_ops.ck
    ck_rms_rope = ck.rms_rope
    attention_forward = lumina.JointAttention.forward
    in_lumina = threading.local()

    def rms_rope(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6):
        if getattr(in_lumina, "on", False):
            out = qk_rms_rope(q, k, freqs_cis, q_scale, k_scale, epsilon)
            if out is not None:
                return out
        return ck_rms_rope(q, k, freqs_cis, q_scale, k_scale, epsilon)

    def joint_attention_forward(self, *args, **kwargs):
        in_lumina.on = True
        try:
            return attention_forward(self, *args, **kwargs)
        finally:
            in_lumina.on = False

    ck.rms_rope = rms_rope
    lumina.JointAttention.forward = joint_attention_forward
    lumina.JointTransformerBlock.forward = forward
    lumina.JointTransformerBlock._fused_lumina = True
    lumina.FeedForward._forward_silu_gating = forward_silu_gating
    logging.info("fused-lumina: QK-norm+RoPE, norm+adaLN, gated residual and SiLU gate kernels active (Triton)")


if triton is None:
    logging.info("fused-lumina: triton not available, left off")
elif os.getenv("COMFY_FUSED_LUMINA", "0").strip() != "1":
    logging.info("fused-lumina: off (set COMFY_FUSED_LUMINA=1 to enable; output differs slightly)")
else:
    try:
        _install()
    except Exception as exc:  # never take ComfyUI down over a speed patch
        logging.warning("fused-lumina: not installed: %s", exc)
PY
# Caches under /data (the volume), so a new container neither recompiles triton and MIOpen kernels nor loses a
# TunableOp session. ComfyUI ignores SIGTERM and TunableOp writes its results only on a clean exit: hence SIGINT.
ENV TRITON_CACHE_DIR=/data/cache/triton MIOPEN_USER_DB_PATH=/data/cache/miopen MIOPEN_CUSTOM_CACHE_DIR=/data/cache/miopen \
    PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0 \
    PYTORCH_TUNABLEOP_FILENAME=/data/cache/tunableop.csv COMFY_GPU_TUNE_MANIFEST_DIR=/data/cache/gpu-tune \
    COMFY_GPU_TUNE_DIT_FP16=all \
    HF_HUB_OFFLINE=0
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "/comfyui/main.py"]
# --disable-dynamic-vram: ComfyUI 0.34+ fails on gfx906 under ROCm 7.14+ without it (mixa3607's notes).
# --use-split-cross-attention: ComfyUI picks sub_quad on gfx906, ~3x slower at Qwen-Image's shape; the GPU-Tuning
#   node replaces attention with its own kernel where it applies, and split is the fallback.
# No --fp16-unet: with fp16 weights ComfyUI still computes in fp32 (manual cast), and GPU-Tuning's fp16
#   forward (COMFY_GPU_TUNE_DIT_FP16, ~2x per step by its author) only takes bf16 weights, which ComfyUI picks
#   on gfx906 by itself.
# Arguments given to docker run replace these, so keep the first one when adding others.
# Output, input and user settings under /data; models in /comfyui/models (mount them there). Not
# --base-directory /data: it would also look for custom nodes there and skip the ones in this image.
CMD ["--disable-dynamic-vram", "--use-split-cross-attention", "--output-directory", "/data/output", \
     "--input-directory", "/data/input", "--user-directory", "/data/user", "--listen", "0.0.0.0", "--port", "8188"]
