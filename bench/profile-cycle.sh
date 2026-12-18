#!/bin/bash
# Where a decode cycle's time goes, on card 7 (on the GPU box): bench/profile-cycle.sh [image] > ~/q4/profile.txt (per-kernel tables: profile.sh)
# 1. g9-gen with G9_MTP_PROF: GPU ms a cycle by phase (draft / verify body, lm_head, top-k, commit + host) and wall.
# 2. the same run under rocprofv3 --kernel-trace --stats: kernels a cycle and the busiest ones.
# 3. the server with G9_SRV_PROF on seeds.py: decode / pick / emit ms a step in its log.
# Takes llama-7 out only while nobody uses it, and always puts it back.
IMG=${1:-pescheck/mi50-engine:2.1.3-p3}; B=$(cd "$(dirname "$0")" && pwd)
M=/srv/llm/models/qwen4-35b-a3b-uncensored; F=Qwen4-35B-A3B-Uncensored-UD-Q4_K_XL.gguf
python3 "$B/free7.py" || exit 1; docker stop llama-7 >/dev/null
trap 'docker rm -f q4p >/dev/null 2>&1; docker start llama-7 >/dev/null; echo "llama-7 back"' EXIT
O=/tmp/q4prof; rm -rf $O; mkdir -p $O; chmod 777 $O
E="-e G9_PCHUNK=2048 -e G9_MTP_JOINT=0 -e G9_TUNE=/usr/local/tune/Qwen4-35B-A3B-UD-Q4_K_XL.tune"
run() { docker run --rm --name q4p --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=7 --group-add 44 --group-add 992 \
  --security-opt seccomp=unconfined --ulimit memlock=-1 -v $M:/models:ro -v $O:/out $E "$@"; }
S="--chat --no-think -n 1000 --temp 1.0 --top-k 20 --top-p 0.95 --seed 1 --ctx 8192 --mtp-file /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf"
CHAT="Explain in detail how a refrigerator works, from the compressor to the thermostat, for a curious teenager."
CODE="Write a Python module with a thread-safe token-bucket rate limiter class, type hints, docstrings and a small CLI demo."
for p in chat code; do
  [ $p = chat ] && P=$CHAT || P=$CODE
  echo "=== g9-gen $p (G9_MTP_PROF)"
  run -e G9_MTP_PROF=1 --entrypoint g9-gen $IMG /models/$F -p "$P" $S 2>&1 >/dev/null | grep -E "tok/s|t/s|mtp prof|accept|cycle|adaptive|spec:" | tail -8
done
echo "=== rocprofv3 kernel stats, chat"
run --entrypoint rocprofv3 $IMG --kernel-trace --stats -d /out/kt -o run -- g9-gen /models/$F -p "$CHAT" $S >/dev/null 2>&1
f=$(find $O/kt -name "*kernel_stats.csv" | head -1)
[ -n "$f" ] && python3 - "$f" <<'EOF'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
tot = sum(float(x["TotalDurationNs"]) for x in r); n = sum(int(x["Calls"]) for x in r)
print(f"kernels: {n} launches, {tot/1e6:.0f} ms GPU in all, {len(r)} kinds")
for x in sorted(r, key=lambda x: -float(x["TotalDurationNs"]))[:15]:
    print(f'{float(x["TotalDurationNs"])/tot*100:5.1f} %  {int(x["Calls"]):7d} calls  {float(x["AverageNs"])/1e3:7.1f} us  {x["Name"][:90]}')
EOF
echo "=== server step profile (G9_SRV_PROF), seeds.py"
docker run -d --name q4p --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=7 --group-add 44 --group-add 992 \
  --security-opt seccomp=unconfined --ulimit memlock=-1 -p 127.0.0.1:8080:8080 -v $M:/models:ro $E -e G9_SRV_PROF=1 \
  -e MODEL=$F -e CTX=131072 -e G9_SYS_CHECKPOINT=1 -e G9_CHAT_RESUME_MB=8192 -e ARGS="--mtp-file /models/mtp-Qwen4-35B-A3B-1207-Q8_0.gguf" $IMG >/dev/null
for i in $(seq 90); do curl -sf -m 3 http://127.0.0.1:8080/v1/models >/dev/null && break; sleep 2; done
python3 "$B/seeds.py"
docker logs q4p 2>&1 | grep -E "engine since last" | tail -6 | cut -c1-400
