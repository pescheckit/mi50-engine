# Mistral 5 Nano (NemoChonk Nano 95B-A7B) on two MI50 32 GB: github.com/mi50-lab/mistral-5-nano-mi50 (MIT, kernel patch
# GPL-2.0) at a fixed commit, plus the patches in patches/. Its scripts pin and check everything they download: AMD's
# ROCm 10.2 build for gfx906 (sha256), quartz and llama.cpp (commits). The build needs no graphics card.
#   docker build --build-arg REF=<commit> -t mi50/mistral:<short> mistral/
FROM ubuntu:24.04 AS build
ARG REPO=https://github.com/mi50-lab/mistral-5-nano-mi50
ARG REF=29f7d5d
ARG JOBS=8
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git cmake g++ make binutils wget ca-certificates gawk util-linux python3 python3-jinja2 libnuma1 libdrm2 libdrm-amdgpu1 libelf1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/mistral
RUN git clone -q "$REPO" . && git checkout -q "$REF"
COPY patches /patches
RUN for p in /patches/*.patch; do [ -e "$p" ] || continue; echo "== $p" && git apply --whitespace=nowarn "$p" || exit 1; done
RUN scripts/get-rocm.sh
# PICTURES=0: text only for now; the picture reader on two cards has not been checked
RUN CARDS=2 PICTURES=0 JOBS=$JOBS scripts/build.sh && rm -rf build/quartz-src build/obj .git

FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates curl gawk python3 python3-jinja2 libnuma1 libdrm2 libdrm-amdgpu1 libelf1 \
    && rm -rf /var/lib/apt/lists/*
# the same path as in the build: start.sh checks the ROCm libraries it was built with, by their full path
COPY --from=build /opt/mistral /opt/mistral
WORKDIR /opt/mistral
# safe: the cards exchange through system RAM, never through each other's memory.
# POWER_LIMIT only relaxes a check in start.sh (made for 150 W); it does not change a card.
ENV MODELS=/models LISTEN=0.0.0.0 PORT=8080 POWER_LIMIT=190
EXPOSE 8080
ENTRYPOINT ["scripts/start.sh", "--cards", "2", "safe"]
