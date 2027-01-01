# Ruby (github.com/G0ldd1/ruby-gfx906, MIT) plus the patches in patches/. Build with build.sh: it builds the unpatched
# release once (BASE: its build stage with the build tree, RUNTIME: its image without a compiler; ~12 minutes, nearly all
# GPU kernels); a patch that leaves the kernels alone then rebuilds in about a minute.
ARG BASE=mi50/ruby-base:2.2.5
ARG RUNTIME=mi50/ruby-runtime:2.2.5
FROM ${BASE} AS patched
COPY patches /patches
RUN cd /opt/ruby && for p in /patches/*.patch; do echo "== $p" && git apply --whitespace=nowarn "$p"; done \
    && ninja -C build g9-server g9-gen g9-info && cp build/bin/g9-server build/bin/g9-gen build/bin/g9-info /usr/local/bin/
FROM ${RUNTIME}
COPY --from=patched /usr/local/bin/g9-server /usr/local/bin/g9-gen /usr/local/bin/g9-info /usr/local/bin/
# Ruby's faster Qwen4 kernels (G9_FAST) turn on by themselves only for a file whose general.name is
# "Qwen4-35B-A3B"; ours is the uncensored one, so the same switches are set here. No G9_TUNE: G9_FAST runs
# without a kernel table (with one, prompts are 5-6 % slower). Any of them can still be overridden with -e.
ENV G9_R3_MOE=3 G9_R8_FUSE=1 G9_R9_VER=1 G9_R11_PACK=1 G9_R12_DOWN=1 G9_R13_ATTN=1 G9_R13_GDN=1 \
    G9_R17_COMMIT=1 G9_R17_KV=1 G9_R17_ATTN=1 G9_R19_CAP=1 G9_R19_IC=1 G9_R19_HEAD=1 G9_R20_ATTN=1 G9_R20_GDN=1 \
    G9_R22_SEG=1 G9_R23_QGRID=1 G9_R23_TAIL4=1 \
    G9_R25_ASM=1 G9_R23_CODE=1 \
    G9_MMQ_SWZ=0 G9_R23_KARG=1 G9_QSA_QG=512 G9_PLE_LOCK=2
# G9_PLE_LOCK=2: the n-gram table is mlocked from a host thread (patch 19): first cold read ~100 ms faster, load not delayed.
# G9_QSA_QG=512: prompt groups pick their sparse-attention blocks 512 queries a launch instead of 64 (patch 08): pp2048
# at 98K 1.047 -> 1.010 s, +56 MB VRAM, same bits. 1024 is ~1.8 % faster still but takes 1.1 GB more.
# G9_R23_KARG=1: launch arguments in VRAM: replies +5-6 %, same bits.
# G9_MMQ_SWZ=0: prefill GEMM blocks in plain (row tile, token tile) order. The default (token tiles fastest) has the
# resident blocks write the same 128 columns at one row stride, which camps on a few HBM channels: the hc up projection
# (N 8192, K 256) took 1010 us, 401 us without. Prompts +8 % (pp8192 2121 -> 2295 tok/s), same bits (block order only).
# CI appends this ENV to Ruby's own Dockerfile, which is what it publishes.
# Opt in with -e G9_R6_HC=1 G9_R27_HC=1: chat +11 % together. A stuck wait ends with an error after 30 s (G9_WAIT_LIMIT).
