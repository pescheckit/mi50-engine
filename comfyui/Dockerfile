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
