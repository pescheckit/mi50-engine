#!/bin/bash
# Where Ruby's MTP decode cycle spends its time, on CARD (default 7): bench/chat/profile-cycle.sh [ruby tag]
# 1. g9-gen with G9_MTP_PROF: GPU ms a cycle by phase (draft / verify body, lm_head, top-k, commit + host) and wall.
#    g9-gen drafts only greedy (--mtp), so this is the cycle's shape, not the served speed.
# 2. the same run under rocprofv3 --kernel-trace --stats: launches and the kernels with the most GPU time.
# Output: $RESULTS/profile-cycle.txt
B=$(cd "$(dirname "$0")" && pwd); . "$B/config.sh"; . "$B/card.sh"
CARD=${CARD:-7}; IMG=$IMAGE_PREFIX/ruby:${1:-2.1.3-p3}; O=$RESULTS/profile-cycle; out=$RESULTS/profile-cycle.txt
take_card $CARD || exit 1; trap 'give_card '$CARD EXIT
rm -rf "$O"; mkdir -p "$O"; chmod 777 "$O"
run() { docker run --rm $GPU_ARGS -e ROCR_VISIBLE_DEVICES=$CARD -v "$MODEL_DIR":/models:ro -v "$MTP_DIR":/mtp:ro -v "$O":/out \
  -e G9_MTP_JOINT=0 "$@"; }
A="/models/$MODEL --chat --no-think -n 600 --seed 1 --ctx 8192 --mtp-file /mtp/$RUBY_MTP --mtp 4"
CHAT="Explain in detail how a refrigerator works."
CODE="Write a Python module with a thread-safe token-bucket rate limiter class, type hints and docstrings."
{
for p in "$CHAT" "$CODE"; do
  echo "=== g9-gen: $p"
  run -e G9_MTP_PROF=1 --entrypoint g9-gen $IMG $A -p "$p" 2>&1 >/dev/null | grep -E "^decode|^prefill|mtp |adaptive"
done
echo "=== rocprofv3, chat"
run --entrypoint rocprofv3 $IMG --kernel-trace --stats --output-format csv -d /out/kt -o run -- g9-gen $A -p "$CHAT" >/dev/null 2>&1
python3 - "$(find "$O/kt" -name '*kernel_stats.csv' | head -1)" <<'EOF'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
tot = sum(float(x["TotalDurationNs"]) for x in r); n = sum(int(x["Calls"]) for x in r)
print(f"{n} launches, {tot/1e6:.0f} ms GPU, {len(r)} kernels")
for x in sorted(r, key=lambda x: -float(x["TotalDurationNs"]))[:25]:
    print(f'{float(x["TotalDurationNs"])/tot*100:5.1f} % {int(x["Calls"]):7d} calls {float(x["AverageNs"])/1e3:8.1f} us  {x["Name"][:100]}')
EOF
} | tee "$out"
