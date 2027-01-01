# ComfyUI for the MI50 (gfx906) on our vLLM image's PyTorch 2.15 + triton; why and what was measured: docs/.
# Build: docker build -t mi50/comfyui comfyui/   (--build-arg BASE=<local vLLM image> to skip the pull)
ARG BASE=ghcr.io/pescheckit/mi50-vllm:ttdxq-1211
FROM ${BASE}
ARG COMFY_REF=81ede5430d11d1b4020e8bf0d84fbf990896696e
ARG GGUF_REF=6ea2651e7df66d7585f6ffee804b20e92fb38b8a
ARG TUNE_REF=dc5dc24121335e1929230d93241031c93de7c161
# ComfyUI-MultiGPU: each loader on a card of its choice (archived upstream, pinned at its last commit).
ARG MULTIGPU_REF=37a73feda5804045e4f39d8c640905d62a2169d1
# Viggle's Qwen-Image 2.1 turbo nodes: one file, Qwen research license.
ARG VIGGLE_REF=009a44a895ef85f7e643c80fdca9543795248867
RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*
WORKDIR /comfyui
# torch, torchvision, torchaudio and triton stay the base's gfx906 builds.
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
    && python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
# Our patches, in order, each asserting the code it changes; the HIP kernels are built after them (01 edits one).
COPY patches/ /tmp/patches/
COPY lib/mi50_fast_load.py lib/mi50_fast_png.py /comfyui/comfy/
RUN cd /tmp/patches \
    && python 01_hip_attn_heads_fastest.py \
    && python 02_gpu_tuning_attention_mask.py \
    && python 03_multigpu_lowvram_available.py \
    && python 04_gpu_tuning_prefetch_kwargs.py \
    && python 05_video_vae_make_room.py \
    && python 06_seedvr2_vae_layout.py \
    && python 07_seedvr2_fp16_compute.py \
    && python 09_ltx_frame_ada.py \
    && python 10_ltx_fp16_file_stays_fp16.py \
    && python 11_video_save_batched_u8.py \
    && python 12_ops_cast_buffer_retry.py \
    && python 13_fp16_gemm_sgpr.py \
    && git -C /comfyui apply /tmp/patches/14_rocm_read_weights_pinned.diff \
    && python 15_fast_load_from_file.py \
    && python 16_attention_sgpr.py \
    && python 17_reload_without_pinning.py \
    && python 18_packed_gemm.py \
    && python 19_fast_png.py \
    && python 20_ltx_block.py \
    && python 21_video_save_thread.py \
    && python 22_ltx_vae_kernels.py \
    && python 23_ltx_wino32_kernels.py \
    && python 24_big_weights_through_ring.py \
    && python 25_ltx_text_projection_kernel.py \
    && python 26_lora_keeps_file_link.py \
    && cd /comfyui/custom_nodes/ComfyUI-GPU-Tuning && python tools/build_hip_attn.py --force --arch gfx906 \
    && rm -rf /tmp/patches
# Our custom nodes: SeedVR2 VAE and sampling over several cards, fused Z-Image kernels (COMFY_FUSED_LUMINA=1).
COPY nodes/seedvr2_multigpu_vae.py nodes/seedvr2_multigpu_chunks.py nodes/fused_lumina.py nodes/distorch_pin.py nodes/ltx_text_projection_threads.py nodes/text_encoder_deterministic.py nodes/resident_small_params.py nodes/ltx_vae_pipeline.py nodes/ltx_vae_fast.py nodes/ltx_te_real_rows.py nodes/sampler_setup.py nodes/rms_rope_rows.py nodes/memory_estimates.py nodes/conv2d_split_large.py nodes/split_t_conv3d_fast.py nodes/lanczos_threads.py nodes/fast_weight_cast.py nodes/fused_silu_gate.py nodes/ltx_text_projection_gpu.py nodes/ltx_audio_decode_async.py nodes/ltx_split2.py nodes/pinned_offload.py nodes/image_split2.py nodes/qwen_edit_encode.py nodes/packed_weights.py nodes/fused_block.py nodes/ltx_fused_block.py nodes/qwen_te_stay.py /comfyui/custom_nodes/
# Compile caches on the /data volume; SIGINT because TunableOp saves only on a clean exit and ComfyUI ignores SIGTERM.
ENV TRITON_CACHE_DIR=/data/cache/triton MIOPEN_USER_DB_PATH=/data/cache/miopen MIOPEN_CUSTOM_CACHE_DIR=/data/cache/miopen \
    PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=0 \
    PYTORCH_TUNABLEOP_FILENAME=/data/cache/tunableop.csv COMFY_GPU_TUNE_MANIFEST_DIR=/data/cache/gpu-tune \
    COMFY_GPU_TUNE_DIT_FP16=all \
    HF_HUB_OFFLINE=0
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "/comfyui/main.py"]
# Flags and why: docs/defaults.md. Arguments to docker run replace these, so repeat them when adding.
CMD ["--disable-dynamic-vram", "--use-split-cross-attention", "--output-directory", "/data/output", \
     "--input-directory", "/data/input", "--user-directory", "/data/user", "--listen", "0.0.0.0", "--port", "8188"]
