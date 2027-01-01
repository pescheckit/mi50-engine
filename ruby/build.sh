#!/bin/bash
# Builds $IMAGE (default mi50/ruby:<tag>): Ruby at REF plus patches/. Usage: ruby/build.sh [tag]
set -euo pipefail
cd "$(dirname "$0")"
TAG=${1:-dev} REF=${REF:-v2.2.5} IMAGE=${IMAGE:-${IMAGE_PREFIX:-mi50}/ruby}
BASE=${IMAGE}-base:${REF#v} RUNTIME=${IMAGE}-runtime:${REF#v}
if docker image inspect $IMAGE:$TAG >/dev/null 2>&1 && [ "$TAG" != dev ]; then echo "$IMAGE:$TAG already there"; exit 0; fi
if ! docker image inspect $BASE $RUNTIME >/dev/null 2>&1; then
  T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
  git clone -q --depth 1 --branch $REF https://github.com/G0ldd1/ruby-gfx906 "$T/ruby"
  # keep the build tree, so that patches rebuild quickly; the ROCm package server is often down, the image has it all
  sed -i -e '/^FROM mixa3607/a RUN grep -rl arkprojects /etc/apt/sources.list.d | xargs -r rm -f' \
         -e 's/build-essential cmake/build-essential git cmake/' \
         -e '/&& rm -rf build$/d' -e 's#g9-info /usr/local/bin/ \\$#g9-info /usr/local/bin/#' "$T/ruby/Dockerfile"
  docker build --target build --build-arg BUILD_JOBS=${BUILD_JOBS:-16} -t $BASE "$T/ruby"
  docker build --build-arg BUILD_JOBS=${BUILD_JOBS:-16} --build-arg RUBY_VERSION=${REF#v} -t $RUNTIME "$T/ruby"
fi
docker build -f Dockerfile --build-arg BASE=$BASE --build-arg RUNTIME=$RUNTIME -t $IMAGE:$TAG .
