#!/bin/bash
# Real text for agent.py and depth.py: Ruby's own source at v2.2.2, as published upstream (MIT). Pinned to the
# commit, so every machine reads the same files and the reply hashes compare. bench/chat/corpus.sh [dir]
# (default $CORPUS, else bench/chat/corpus).
set -e
B=$(cd "$(dirname "$0")" && pwd); D=${1:-${CORPUS:-$B/corpus}}
REPO=https://github.com/G0ldd1/ruby-gfx906 TAG=v2.2.2 COMMIT=d8234c0b39a4cf871dabd0c644ade1aa8e15d08d
[ -d "$D/.git" ] || git -c advice.detachedHead=false clone -q --depth 1 --branch $TAG $REPO "$D"
got=$(git -C "$D" rev-parse HEAD)
[ "$got" = $COMMIT ] || { echo "corpus at $D is $got, not $TAG ($COMMIT)" >&2; exit 1; }
[ -z "$(git -C "$D" status --porcelain)" ] || { echo "corpus at $D has local changes" >&2; exit 1; }
echo "$D"
