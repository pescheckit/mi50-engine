# Sourced by ab.sh and compare.sh: take a card from its serving container and give it back.
take_card() {  # card: wait until idle, stop its server, wait until its VRAM is free
  python3 "$B/free.py" "$1" || return 1
  [ -n "$SERVING" ] && docker stop "${SERVING//\{n\}/$1}" >/dev/null
  for _ in $(seq 60); do
    u=$(rocm-smi -d "$1" --showmeminfo vram --json 2>/dev/null | python3 -c "import json,sys;print(int(list(json.load(sys.stdin).values())[0]['VRAM Total Used Memory (B)'])//2**30)")
    [ "${u:-99}" -lt 2 ] && return 0; sleep 2; done
  echo "card $1: VRAM still in use" >&2; return 1
}
give_card() { [ -n "$SERVING" ] && docker start "${SERVING//\{n\}/$1}" >/dev/null; return 0; }
# docker run arguments every engine needs on gfx906
GPU_ARGS="--device /dev/kfd --device /dev/dri --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined --ulimit memlock=-1"
