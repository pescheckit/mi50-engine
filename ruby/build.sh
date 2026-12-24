#!/bin/bash
# Builds $IMAGE (default mi50/ruby:<tag>): Ruby at REF plus patches/. Usage: ruby/build.sh [tag]
set -euo pipefail
cd "$(dirname "$0")"
TAG=${1:-dev} REF=${REF:-v2.2.2} IMAGE=${IMAGE:-${IMAGE_PREFIX:-mi50}/ruby}
BASE=${IMAGE}-base:${REF#v}
if docker image inspect $IMAGE:$TAG >/dev/null 2>&1 && [ "$TAG" != dev ]; then echo "$IMAGE:$TAG already there"; exit 0; fi
if ! docker image inspect $BASE >/dev/null 2>&1; then
  T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
  git clone -q --depth 1 --branch $REF https://github.com/G0ldd1/ruby-gfx906 "$T/ruby"
  # keep the build tree, so that patches rebuild quickly; the ROCm package server is often down, the image has it all
  sed -i -e '/^FROM mixa3607/a RUN grep -rl arkprojects /etc/apt/sources.list.d | xargs -r rm -f' \
         -e '/&& rm -rf build$/d' -e 's#/usr/local/bin/ \\$#/usr/local/bin/#' \
         -e 's/--no-install-recommends ffmpeg/--no-install-recommends ffmpeg git/' -e 's#^COPY tools tools$#COPY tools tools\nCOPY tests tests#' "$T/ruby/Dockerfile"
  echo '!tests' >> "$T/ruby/.dockerignore"   # v2.2.2: CMakeLists.txt needs tests/fast-test.cpp, the release Dockerfile leaves it out
  docker build --build-arg BUILD_JOBS=${BUILD_JOBS:-16} -t $BASE "$T/ruby"
fi
docker build -f Dockerfile --build-arg BASE=$BASE -t $IMAGE:$TAG .
