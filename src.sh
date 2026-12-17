#!/bin/bash
# Clone an engine's upstream source at the pinned commit (sources.env) into <engine>/src and apply our patches.
#   ./src.sh ruby|llamacpp|vllm|all       (src/ is not in git; run again any time, it starts clean)
set -euo pipefail
cd "$(dirname "$0")"; . ./sources.env
for e in $([ "${1:-all}" = all ] && echo ruby llamacpp vllm || echo "$1"); do
  E=${e^^}; repo=${E}_REPO; ref=${E}_REF
  rm -rf "$e/src"; git init -q "$e/src"
  git -C "$e/src" fetch -q --depth 1 "${!repo}" "${!ref}"; git -C "$e/src" checkout -q FETCH_HEAD
  for p in "$e"/patches/*.patch; do [ -e "$p" ] || continue
    git -C "$e/src" apply --whitespace=nowarn "$PWD/$p"; echo "$e: applied $(basename "$p")"; done
  echo "$e: $(git -C "$e/src" rev-parse --short HEAD) in $e/src"
done
