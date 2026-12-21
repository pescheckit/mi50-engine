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
# --disable-dynamic-vram: ComfyUI 0.34+ fails on gfx906 under ROCm 7.14+ without it (mixa3607's notes).
# Arguments given to docker run replace these, so keep the first one when adding others.
CMD ["--disable-dynamic-vram", "--listen", "0.0.0.0", "--port", "8188"]
