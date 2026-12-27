#!/bin/bash
# Upstream Ruby's (github.com/G0ldd1/ruby-gfx906) CONTRIBUTING.md gates for Qwen4-35B-A3B, for one Ruby build on one card.
#
#   bench/chat/upstream-gate.sh RUBY_BIN LLAMA_BIN MODEL.gguf TEXT.txt REF_DIR CARD [OUT_DIR]
#
# RUBY_BIN   a Ruby build/bin with g9-kld and g9-gen (upstream's scripts/build.sh g9-kld g9-gen)
# LLAMA_BIN  upstream llama.cpp's bin (llama-perplexity, llama-bench), ROCm, gfx906. Upstream measures against 15dd330.
# MODEL      Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf (both parts in one folder; upstream measures unsloth's
#            upload at revision 85a51187)
# TEXT       the KLD text, e.g. wikitext-2-raw/wiki.test.raw
# REF_DIR    where the llama.cpp reference lives: MODEL.kldbase (about 8 GB at 64 chunks) and noise.txt. Made on the
#            first run (llama-perplexity, about 15 min) and reused after that: every later run compares with the same one.
# CARD       ROCR index of the GPU (as ROCR_VISIBLE_DEVICES=N)
#
# Checks:
#   1. KLD (upstream's models/kld.sh with --chunks 64): g9-kld one token at a time (decode) and whole chunks (--prefill)
#      against llama.cpp's one-token (-ub 1) reference. Qwen4's gate is relative: mean KLD at most llama.cpp's own noise
#      (its default batch against the same reference) + 2 standard errors, and same top within 1.5 points of it.
#   2. g9-gen --check-n --mtp 1, a short prompt and a long one: 0 columns differ from one-token decode
#   3. greedy text, 128 tokens, with --mtp 0 / 1 / 2: the same md5
#   4. a fresh process fed a prompt longer than one prefill chunk (tests/longprompt.txt, about 5.5K tokens):
#      the same greedy text with --mtp 1 and --mtp 0
#   5. speed: upstream's models/qwen4-35b-a3b/bench.sh (decode MTP 0 / 1, pp512, llama.cpp pp512 / tg128), plus pp8192
#      for both, each run after the same rest (GPU idle, 60 s, junction at or below COOL C)
#
# Env:
#   IMG=mixa3607/rocm-gfx906:7.14-complete@sha256:2dfc76...  the image the binaries run in (upstream's Ruby base; any
#                    image with the ROCm the binaries were built against). Docker is required.
#   SRC=RUBY_BIN/../..   the Ruby tree that holds models/qwen4-35b-a3b/bench.sh and tests/longprompt.txt
#   SKIP="kld checkn md5 cold bench pp8192"   any of these   COOL=40 (0: no rest)   LLAMA_BENCH=0: no llama.cpp speed runs
#   MTPFILE=none     passed as g9-gen --mtp-file: none uses the head built into the file (upstream's published gates);
#                    give a path for a separate head (docs/mtp-head.md)
# Several runs at once on different cards work (own OUT_DIR, ROCR_VISIBLE_DEVICES and card lock each); the speed runs
# then share the host CPU and RAM bandwidth, so judge speed from runs that had the machine to themselves.
set -u
[ $# -ge 6 ] || { sed -n '2,4p' "$0"; exit 1; }
RB=$(realpath "$1"); LB=$(realpath "$2"); M=$(realpath "$3"); T=$(realpath "$4"); REF=$(realpath -m "$5"); CARD=$6
OUT=$(realpath -m "${7:-./upstream-gate-$(date +%m%d-%H%M%S)-card$CARD}")
IMG=${IMG:-mixa3607/rocm-gfx906:7.14-complete@sha256:2dfc7673bc16a68ad1b3b72d4e9ec9304f335f8a41c037143e58f1541538b3ae}
SRC=$(realpath "${SRC:-$RB/../..}")
COOL=${COOL:-40}; SKIP=" ${SKIP:-} "; LLAMA_BENCH=${LLAMA_BENCH:-1}; MTPF=${MTPFILE:-none}
KB=$REF/$(basename "$M" .gguf).kldbase; NOISE=$REF/noise.txt
P="The history of the Roman Empire, from the founding of the city to the fall of Constantinople, is long"
LONG=$SRC/tests/longprompt.txt
[ -x "$RB/g9-gen" ] && [ -x "$RB/g9-kld" ] || { echo "no g9-gen / g9-kld in $RB"; exit 1; }
[ -f "$SRC/models/qwen4-35b-a3b/bench.sh" ] && [ -f "$LONG" ] || { echo "no bench.sh / tests/longprompt.txt under $SRC (set SRC)"; exit 1; }
mkdir -p "$OUT" "$REF"; exec > >(tee "$OUT/log.txt") 2>&1
sk() { [[ "$SKIP" == *" $1 "* ]]; }

# ROCR index N = the N-th amdgpu card in sysfs, in PCI order (check once against rocminfo on a new machine)
D=$(for c in /sys/class/drm/card[0-9]*/device; do [ -f $c/gpu_busy_percent ] && echo $c; done | sed -n "$((CARD + 1))p")
[ -n "$D" ] || { echo "no GPU with ROCR index $CARD"; exit 1; }
UUID=GPU-$(cat $D/unique_id)
H=$(ls -d $D/hwmon/hwmon* | head -1)
exec 9> "/tmp/upstream-gate-card$CARD.lock"; flock -n 9 || { echo "card $CARD is in use by another upstream-gate.sh"; exit 1; }
tl() { for t in $H/temp*_label; do [ "$(cat $t)" = $1 ] && cat ${t%_label}_input && return; done; echo 0; }
st() { echo "cap $(($(cat $H/power1_cap) / 1000000)) W, junction $(($(tl junction) / 1000)) C"; }
[ "$(cat $D/gpu_busy_percent)" -lt 10 ] || echo "WARNING: card $CARD is $(cat $D/gpu_busy_percent) % busy: stop what runs on it first"

# run CMD...: in IMG on this card only, with every input dir mounted at its own path
RENDER=$(getent group render | cut -d: -f3)
VOLS=; for d in "$(dirname "$RB")" "$LB" "$(dirname "$M")" "$(dirname "$T")" "$REF" "$OUT" "$SRC"; do
  case " $VOLS " in *" -v $d:$d "*) ;; *) VOLS="$VOLS -v $d:$d" ;; esac; done
cat > "$OUT/run.sh" <<EOF
#!/bin/bash
exec docker run --rm --user "$(id -u):$(id -g)" --device=/dev/kfd --device=/dev/dri --group-add video ${RENDER:+--group-add $RENDER} \\
  --ipc=host --security-opt seccomp=unconfined --ulimit core=0 --ulimit memlock=-1:-1 -e HOME=/tmp -e ROCR_VISIBLE_DEVICES=$UUID \\
  $VOLS -w "$OUT" "$IMG" "\$@" < /dev/null
EOF
chmod +x "$OUT/run.sh"; run() { "$OUT/run.sh" "$@"; }
GEN="$RB/g9-gen $M --mtp-file $MTPF"
ver() { git -C "$1" log -1 --format=%h 2>/dev/null || echo ?; }
echo "== upstream gate $(date '+%F %T') ruby $RB ($(ver "$RB/../..")) llama.cpp $LB ($(ver "$LB/../..")) card $CARD $UUID [$(st)]"

# the reference, once per model file and text: kld.sh's line with --chunks 64, then llama.cpp's noise floor
if ! sk kld && [ ! -s "$KB" ]; then
  echo "reference: llama-perplexity -ub 1 -> $KB"
  run $LB/llama-perplexity -m "$M" -ngl 99 -fa 1 -f "$T" -c 512 --chunks 64 -b 512 -ub 1 --kl-divergence-base "$KB" > "$KB.ref.log" 2>&1
  grep -aE "Final estimate" "$KB.ref.log" || { echo "reference failed: see $KB.ref.log"; rm -f "$KB"; exit 1; }
  rm -f "$NOISE"
fi
if ! sk kld && [ ! -s "$NOISE" ]; then
  run $LB/llama-perplexity -m "$M" -ngl 99 -fa 1 -f "$T" -c 512 --chunks 64 --kl-divergence-base "$KB" --kl-divergence > "$REF/noise.log" 2>&1
  k=$(grep -aE 'Mean +KLD:' "$REF/noise.log" | grep -oE '[0-9.]+' | head -2 | tr '\n' ' ')
  s=$(grep -aE 'Same top p:' "$REF/noise.log" | grep -oE '[0-9.]+' | head -1)
  [ -n "$s" ] || { echo "noise run failed: see $REF/noise.log"; exit 1; }
  echo "$k$s" > "$NOISE"
fi
R_KD=-; R_KP=-; R_CN=-; R_CNL=-; R_MD5=-; R_COLD=-
if ! sk kld; then
  read -r nk nse ns < "$NOISE"
  for mode in decode prefill; do x=; [ $mode = prefill ] && x=--prefill
    run $RB/g9-kld "$M" "$KB" --chunks 64 $x > "$OUT/kld-$mode.txt" 2>&1
    k=$(grep -aoE 'Mean KLD: [0-9.]+ \+- [0-9.]+' "$OUT/kld-$mode.txt" | head -1 | sed 's/Mean KLD: //')
    s=$(grep -aoE 'Same top p: [0-9.]+' "$OUT/kld-$mode.txt" | head -1 | grep -oE '[0-9.]+$')
    v=$(awk -v k="${k%% *}" -v s="${s:-0}" -v nk=$nk -v nse=$nse -v ns=$ns 'BEGIN { l = nk + 2 * nse; m = ns - 1.5
      printf "%s (limit %.6f / %.3f %%)", (k != "" && k <= l && s >= m) ? "PASS" : "FAIL", l, m }')
    r="${k:-none} same top ${s:-?} % $v"; [ $mode = decode ] && R_KD=$r || R_KP=$r
    echo "kld $mode: $r"
  done
fi
if ! sk checkn; then
  run $GEN -p "$P" --check-n --mtp 1 > "$OUT/checkn.txt" 2>&1
  R_CN=$(grep -aoE 'check-n:.*' "$OUT/checkn.txt" | head -1); echo "check-n short: ${R_CN:=no result}"
  run $GEN -f "$LONG" --ctx 8192 --check-n --mtp 1 > "$OUT/checkn-long.txt" 2>&1
  R_CNL=$(grep -aoE 'check-n:.*' "$OUT/checkn-long.txt" | head -1); echo "check-n long: ${R_CNL:=no result}"
fi
if ! sk md5; then
  for d in 0 1 2; do run $GEN -p "$P" --temp 0 -n 128 --mtp $d > "$OUT/mtp$d.txt" 2> "$OUT/mtp$d.err"; done
  R_MD5=$(cd "$OUT" && md5sum mtp0.txt mtp1.txt mtp2.txt | awk '{print $1}' | tr '\n' ' ')
  [ -s "$OUT/mtp0.txt" ] && [ "$(echo $R_MD5 | tr ' ' '\n' | sort -u | wc -l)" = 1 ] && R_MD5="${R_MD5}PASS" || R_MD5="${R_MD5}FAIL"
  echo "md5 mtp 0/1/2: $R_MD5"
fi
if ! sk cold; then   # the longer prompt needs more than g9-gen's default 4096 context
  for d in 0 1; do run $GEN -f "$LONG" --ctx 8192 --temp 0 -n 128 --mtp $d > "$OUT/cold-mtp$d.txt" 2> "$OUT/cold-mtp$d.err"; done
  pt=$(grep -aoE 'prefill [0-9]+ tokens' "$OUT/cold-mtp0.err" | head -1)
  [ -s "$OUT/cold-mtp0.txt" ] && cmp -s "$OUT/cold-mtp0.txt" "$OUT/cold-mtp1.txt" && R_COLD="same PASS" || R_COLD="different FAIL"
  R_COLD="$R_COLD (${pt:-no prefill line}, md5 $(md5sum < "$OUT/cold-mtp0.txt" | cut -c1-8))"
  echo "cold prompt mtp 1 vs 0: $R_COLD"
fi
rest() { [ "$COOL" = 0 ] && return
  while [ "$(cat $D/gpu_busy_percent)" -ge 10 ]; do sleep 5; done; sleep 60
  for i in $(seq 120); do [ $(tl junction) -le $((COOL * 1000)) ] && break; sleep 5; done; }
if ! sk bench; then   # bench.sh finds the card from ROCR_VISIBLE_DEVICES=GPU-<uuid>
  LBB=$LB; [ "$LLAMA_BENCH" = 1 ] || LBB=/nonexistent
  ROCR_VISIBLE_DEVICES=$UUID COOL=$COOL RUN="$OUT/run.sh" bash "$SRC/models/qwen4-35b-a3b/bench.sh" "$RB" "$LBB" "$M" > "$OUT/bench.txt" 2>&1
  cat "$OUT/bench.txt"
fi
if ! sk pp8192; then   # g9-gen --pp N on Qwen keeps --ctx 4096 unless told otherwise
  for r in 1 2 3; do rest; s=$(st)
    echo "ruby pp8192 r$r: $(run $RB/g9-gen "$M" --pp 8192 --ctx 9216 2>&1 | grep -oE 'run 2: [0-9.]+ s \([0-9.]+ tok/s\)') [$s]"; done | tee "$OUT/pp8192.txt"
  if [ "$LLAMA_BENCH" = 1 ]; then rest; s=$(st)
    echo "llama.cpp pp8192: $(run $LB/llama-bench -m "$M" -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 8192 -n 0 -r 3 2>/dev/null |
      grep -E 'pp8192' | awk -F'|' '{print $(NF-1)}' | tr -s ' ') [$s]" | tee -a "$OUT/pp8192.txt"
  fi
fi

med() { grep -aE "$1" "$2" 2>/dev/null | grep -oE '\([0-9.]+ tok/s\)' | grep -oE '[0-9.]+' | sort -n | awk '{a[NR]=$1} END {if (NR) print a[int((NR+1)/2)]; else print "-"}'; }
B=$OUT/bench.txt
echo
echo "=================== SUMMARY $(date '+%F %T') card $CARD [$(st)]"
echo "ruby:            $RB ($(ver "$RB/../.."))"
echo "KLD decode:      $R_KD"
echo "KLD prefill:     $R_KP"
[ -s "$NOISE" ] && echo "noise floor:     $(cat "$NOISE")  (llama.cpp default batch vs its -ub 1 reference: mean KLD, SE, same top %)"
echo "check-n short:   $R_CN"
echo "check-n long:    $R_CNL"
echo "md5 mtp 0/1/2:   $R_MD5"
echo "cold prompt:     $R_COLD"
if [ -s "$B" ]; then
  echo "speed (Ruby: median of 3 runs; every run with its cap and junction in $B and pp8192.txt):"
  echo "  ruby decode mtp0 $(med 'decode mtp 0' $B)  mtp1 $(med 'decode mtp 1' $B)  pp512 $(med 'prefill 512' $B)  pp8192 $(med 'ruby pp8192' $OUT/pp8192.txt)"
  echo "  llama.cpp pp512 tg128: $(grep -a 'llama.cpp pp512' $B | sed 's/llama.cpp pp512 tg128: //')"
  echo "  $(grep -a 'llama.cpp pp8192' $OUT/pp8192.txt 2>/dev/null)"
fi
echo "out: $OUT"
