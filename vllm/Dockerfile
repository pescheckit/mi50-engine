# vLLM for the MI50 (gfx906): ttdxq's prebuilt wheels, with a ROCm that still has gfx906 kernels.
# Build context: a folder with wheels/ (the five wheels and the RCCL archive from the releases
# rocm10.2-beta1-wheel and rocm10.2-12/11 of github.com/ttdxq/gfx906-vllm).
FROM mixa3607/rocm-gfx906:10.1-complete@sha256:b1d72163863a56b6b2bf498d159c1dc17627f8751aed6c8b8de2ebe9882972b4 AS rocm

# The wheels need glibc 2.43, so Ubuntu 26.04; the ROCm image is 24.04 and only lends its /opt/rocm.
FROM ubuntu:26.04
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gcc g++ libgomp1 libnuma1 \
      libelf1t64 libdrm2 libdrm-amdgpu1 libatomic1 zlib1g libzstd1 && rm -rf /var/lib/apt/lists/*
# /opt/rocm is made of links into /etc/alternatives there, so copy the real folder and link it again.
COPY --from=rocm /opt/rocm/core-10.1/ /opt/rocm/core-10.1/
RUN cd /opt/rocm && for d in core-10.1/*; do ln -sfn "$d" .; done && ln -sfn core-10.1 core
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python UV_HTTP_TIMEOUT=300
RUN uv venv --python 3.11 /opt/venv
COPY wheels /wheels
RUN mkdir /opt/rccl && tar -xzf /wheels/rccl-*.tar.gz --strip-components=1 -C /opt/rccl \
    && uv pip install --no-cache --python /opt/venv/bin/python /wheels/*.whl amdsmi==27.2.0 && rm -rf /wheels
ENV ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm VLLM_NCCL_SO_PATH=/opt/rccl/lib/librccl.so \
    TRITON_LIBHIP_PATH=/opt/rocm/lib/libamdhip64.so ROCBLAS_TENSILE_LIBPATH=/opt/rocm/lib/rocblas/library \
    LD_LIBRARY_PATH=/opt/rccl/lib:/opt/rocm/lib PATH=/opt/venv/bin:/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin \
    TRITON_CACHE_DIR=/cache/triton HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
ENTRYPOINT ["vllm", "serve"]
