# ComfyUI for the MI50 (gfx906). AMD's PyTorch dropped gfx906, so the base is mixa3607's daily ComfyUI image
# (github.com/mixa3607/ML-gfx906: PyTorch 2.14.1 on a ROCm 10.1 built with gfx906 kernels), pinned by digest.
# On top: the GGUF loader, so 20B image models such as Qwen-Image fit in 32 GB as Q8_0.
#   docker build --build-arg GGUF_REF=<commit> -t mi50/comfyui comfyui/
ARG BASE=mixa3607/comfyui-gfx906:v0.49.0-torch-2.14.1-rocm-10.1@sha256:b9bbb9bdf2bf0bb5470237e062b2d831a8db7fc77605376e3351e817b540f1f4
FROM ${BASE}
ARG GGUF_REPO=https://github.com/city96/ComfyUI-GGUF
ARG GGUF_REF=6ea2651e7df66d7585f6ffee804b20e92fb38b8a
RUN git clone "$GGUF_REPO" custom_nodes/ComfyUI-GGUF && git -C custom_nodes/ComfyUI-GGUF checkout -q "$GGUF_REF" \
    && pip install --no-cache-dir --break-system-packages -r custom_nodes/ComfyUI-GGUF/requirements.txt
# Kernel and tuning caches under /data (the PERSISTENCE_PATH volume), so a new container does not recompile the
# VAE's MIOpen kernels on its first image. TunableOp writes its CSV only on a clean exit, and ComfyUI ignores
# SIGTERM, so docker stop sends SIGINT instead (give it --stop-timeout 30).
ENV MIOPEN_USER_DB_PATH=/data/miopen MIOPEN_CUSTOM_CACHE_DIR=/data/miopen-cache
STOPSIGNAL SIGINT
# --disable-dynamic-vram: ComfyUI 0.34+ fails on gfx906 under ROCm 7.14+ without it (mixa3607's notes).
# --use-split-cross-attention: ComfyUI picks sub_quad on gfx906; split (full scores) is ~3x faster at the
#   Qwen-Image shape on an MI50 (121 -> 41 ms, LaoBro/ComfyUI-GPU-Tuning docs/GFX906_EXPERIMENTS.md), same image.
# --fp16-unet: ComfyUI sees no bf16 on gfx906 and computes Qwen-Image in fp32; fp16 GEMMs are ~1.8x faster.
#   Qwen-Image 2.1 clamps its activations for fp16; v1 does not and may give black images (drop the flag then).
# Arguments given to docker run replace these, so keep the first one when adding others.
CMD ["--disable-dynamic-vram", "--use-split-cross-attention", "--fp16-unet", "--listen", "0.0.0.0", "--port", "8188"]
