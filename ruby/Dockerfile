# Ruby (github.com/G0ldd1/ruby-gfx906, MIT) plus the patches in patches/. Build with build.sh: the base is
# built once from the unpatched release (~12 minutes, nearly all of it GPU kernels); a patch that leaves the
# kernels alone then rebuilds in about a minute.
ARG BASE=mi50/ruby-base:2.1.2
FROM ${BASE}
COPY patches /patches
RUN cd /opt/ruby && for p in /patches/*.patch; do echo "== $p" && git apply --whitespace=nowarn "$p"; done \
    && ninja -C build g9-server g9-gen g9-info && cp build/bin/g9-server build/bin/g9-gen build/bin/g9-info /usr/local/bin/
# Ruby picks its kernel table by file name; a Q4_K_M file not named like Unsloth's UD-Q4_K_M gets none.
ENV G9_TUNE=/usr/local/tune/Qwen4-35B-A3B-UD-Q4_K_M.tune
