#!/bin/bash
# A/B on a free card (no serving container to copy): bench/chat/ab-free.sh "name|image|-e VAR=x ..." ...
# Runs BENCH (default seeds.py) against each arm in turn, on CARD (default 7). Server logs: $RESULTS/ab-<name>.log
B=$(cd "$(dirname "$0")" && pwd); . "$B/config.sh"; . "$B/card.sh"; CARD=${CARD:-7}
take_card $CARD || exit 1
trap 'docker rm -f mi50-ab >/dev/null 2>&1; give_card $CARD' EXIT
for arm in "$@"; do
  IFS='|' read -r name img env <<<"$arm"; echo "=== $name"; docker rm -f mi50-ab >/dev/null 2>&1; sleep 3
  docker run -d --name mi50-ab $GPU_ARGS -e ROCR_VISIBLE_DEVICES=$CARD -p 127.0.0.1:8080:8080 \
    -v "$MODEL_DIR":/models:ro -v "$MTP_DIR":/mtp:ro -e MODEL="$MODEL" -e CTX="$CTX" \
    -e ARGS="--mtp-file /mtp/$RUBY_MTP $ARGS" $env $img >/dev/null
  for i in $(seq 90); do curl -sf -m 3 http://127.0.0.1:8080/v1/models >/dev/null && break; sleep 2; done
  python3 "$B/${BENCH:-seeds.py}" $BENCHARGS || docker logs --tail 20 mi50-ab
  docker logs mi50-ab > "$RESULTS/ab-$name.log" 2>&1
done
