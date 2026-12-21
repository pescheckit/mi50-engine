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
