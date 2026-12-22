#!/bin/bash
# A/B of ComfyUI images or settings, all arms at the same time, each in its own test container on its own card(s):
#   bench/comfyui/ab.sh WORKFLOW.json "name|image|cards|-e VAR=x --extra-arg ..." ...
# e.g. bench/comfyui/ab.sh workflows/zimage.json "base|mi50/comfyui:a|6|" "new|mi50/comfyui:b|7|"
#      bench/comfyui/ab.sh workflows/ltx-i2v.json "a|mi50/comfyui:a|0,1|" "b|mi50/comfyui:b|2,3|"
# The test containers copy the mounts, the GPU environment and the arguments of a running ComfyUI container (FROM,
# default comfyui), so models, inputs and caches are the same; they listen on 8196, 8197, ... and are removed
# afterwards. Each arm gets WARM unmeasured runs (model load, kernel compiles), then RUNS measured ones with the
# workflow's own seed, so the outputs can be compared: compare.py prints whether they are identical.
# Check first that the cards are idle and nothing else of yours is running on them.
set -u
WF=$(realpath "$1"); shift
cd "$(dirname "$0")"
FROM=${FROM:-comfyui}; WARM=${WARM:-1}; RUNS=${RUNS:-3}; PORT=${PORT:-8196}
OUT=${OUT:-$HOME/mi50-results/comfyui-ab-$(date +%Y%m%d-%H%M)}; mkdir -p "$OUT"

MOUNTS=$(docker inspect -f '{{range .Mounts}}-v {{.Source}}:{{.Destination}} {{end}}' "$FROM")
ENVS=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$FROM" | grep -E '^(HSA|HIP|PYTORCH|COMFY|MIOPEN|TORCH)' | grep -v VISIBLE_DEVICES | sed 's/^/-e /' | tr '\n' ' ')
CMD=$(docker inspect -f '{{range .Config.Cmd}}{{.}} {{end}}' "$FROM" | sed -E 's/--port [0-9]+//')

names=(); p=$PORT
for arm in "$@"; do
  IFS='|' read -r name image cards extra <<< "$arm"
  docker rm -f "ab-$name" >/dev/null 2>&1
  # shellcheck disable=SC2086
  docker run -d --name "ab-$name" --network host --device /dev/kfd --device /dev/dri --group-add video --ipc host \
    $MOUNTS $ENVS -e ROCR_VISIBLE_DEVICES="$cards" $extra "$image" $CMD --port $p >/dev/null || exit 1
  names+=("$name|$p|$cards"); p=$((p + 1))
done
for n in "${names[@]}"; do
  IFS='|' read -r name port cards <<< "$n"
  until [ "$(curl -s -o /dev/null -w %{http_code} 127.0.0.1:$port/system_stats)" = 200 ]; do
    docker inspect -f '{{.State.Running}}' "ab-$name" | grep -q true || { docker logs --tail 20 "ab-$name"; exit 1; }
    sleep 2
  done
done
echo "$(date +%T) arms up: ${names[*]}"

for n in "${names[@]}"; do
  IFS='|' read -r name port cards <<< "$n"
  python3 run.py "$WF" --url "http://127.0.0.1:$port" --warm "$WARM" --runs "$RUNS" --cards "$cards" \
    --prefix "ab/$name" --json "$OUT/$name.json" > "$OUT/$name.txt" 2>&1 &
done
wait
for n in "${names[@]}"; do
  IFS='|' read -r name port cards <<< "$n"
  echo "== $name ($(docker inspect -f '{{.Config.Image}}' "ab-$name"), cards $cards)"; cat "$OUT/$name.txt"
  docker logs "ab-$name" > "$OUT/$name.log" 2>&1
  docker rm -f "ab-$name" >/dev/null
done
echo "results and logs in $OUT; outputs under ab/<name>_* in ComfyUI's output folder"
