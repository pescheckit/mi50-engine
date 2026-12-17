# llama.cpp for the MI50 (gfx906).
# Stock builds abort on this card because ROCm 7's rocBLAS has no kernels for it;
# this fork does without rocBLAS. Build steps follow its QWEN4.md.
#   docker build --build-arg REF=<commit> -t mi50/llamacpp:<short> llamacpp/
FROM ubuntu:26.04
ARG REPO=https://github.com/sixvolts/llamacpp-gfx906-furnace
ARG REF=59faad181052c9b0fa0375fe7333a9e056b5167f
# Retried: a mirror caught mid-sync fails the update with a size mismatch
RUN for i in 1 2 3 4 5; do apt-get update -o APT::Update::Error-Mode=any && break; sleep 60; done \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      rocm rocm-smi rocm-device-libs-21 cmake git build-essential ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /src && cd /src \
    && git fetch -q --depth 1 $REPO $REF \
    && git checkout -q FETCH_HEAD
WORKDIR /src
ENV ROCM_PATH=/usr HIP_PATH=/usr
# NO_PEER_COPY: copies between gfx906 cards crash inside the HIP runtime
RUN LLVM=/usr/lib/llvm-21 && CC=$LLVM/bin/clang CXX=$LLVM/bin/clang++ cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 \
      -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_NO_PEER_COPY=ON \
      -DCMAKE_HIP_COMPILER=$LLVM/bin/clang++ \
      -DCMAKE_HIP_FLAGS="--rocm-path=/usr --rocm-device-lib-path=$(ls -d $LLVM/lib/clang/*/amdgcn/bitcode | head -1)" \
      -DCMAKE_HIP_COMPILER_ROCM_LIB=/usr/lib/x86_64-linux-gnu \
      -DCMAKE_HIP_LIBRARY_ARCHITECTURE=x86_64-linux-gnu \
      -DCMAKE_PREFIX_PATH=/usr/lib/x86_64-linux-gnu/cmake \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
    && cmake --build build -j"$(nproc)" --target llama-server llama-cli llama-bench
ENV PATH=/src/build/bin:$PATH
ENTRYPOINT ["llama-server"]
