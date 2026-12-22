#!/bin/bash
# Ruby, llama.cpp and vLLM side by side, each on its own card with all of its improvements (the README in each
# engine's folder), measured with the same prefill.py, seeds.py and code.py (programming tasks). bench/chat/compare.sh [engines]
# (default "ruby llamacpp vllm", on RUBY_CARD 5, LLAMACPP_CARD 6, VLLM_CARD 7). Each card is given back as soon as
# its engine is done. Results: $RESULTS/cmp-<engine>.txt, server logs $RESULTS/cmp-<engine>.log
B=$(cd "$(dirname "$0")" && pwd); . "$B/config.sh"; . "$B/card.sh"
run() {  # engine card port start-timeout-s docker-args...
  local e=$1 n=$2 p=$3 t=$4; shift 4; local out="$RESULTS/cmp-$e.txt" c=mi50-cmp-$e
  take_card $n || { echo "card $n busy" > "$out"; return; }
  trap "docker rm -f $c >/dev/null 2>&1; give_card $n" RETURN
  docker run -d --name $c $GPU_ARGS -e ROCR_VISIBLE_DEVICES=$n --shm-size 8g -p 127.0.0.1:$p:8080 \
    -v "$MODEL_DIR":/models:ro -v "$MTP_DIR":/mtp:ro "$@" >/dev/null
  local s=$(date +%s)
  until curl -sf -m 3 http://127.0.0.1:$p/v1/models >/dev/null; do
    if [ "$(docker inspect -f '{{.State.Running}}' $c 2>/dev/null)" != true ] || [ $(( $(date +%s) - s )) -gt $t ]; then
      echo "=== $e did not start" > "$out"; docker logs --tail 40 $c >> "$out" 2>&1; docker logs $c > "$RESULTS/cmp-$e.log" 2>&1; return; fi
    sleep 5; done
  { echo "=== $e on card $n, ready after $(( $(date +%s) - s ))s"
    python3 "$B/prefill.py" --url http://127.0.0.1:$p/v1
    python3 "$B/seeds.py" --url http://127.0.0.1:$p/v1
    echo "--- programming (code.py)"; python3 "$B/code.py" --url http://127.0.0.1:$p/v1; } > "$out" 2>&1
  docker logs $c > "$RESULTS/cmp-$e.log" 2>&1
}
ruby() { run ruby ${RUBY_CARD:-5} 8085 600 -e MODEL="$MODEL" -e CTX="$CTX" -e G9_CHAT_RESUME_MB=8192 -e G9_MTP_JOINT=0 -e G9_MOE_DEV=1 \
  -e G9_SYS_CHECKPOINT=1 -e G9_PCHUNK=2048 -e ARGS="--mtp-file /mtp/$RUBY_MTP" $IMAGE_PREFIX/ruby:${RUBY_TAG:-2.1.3-p3}; }
llamacpp() { run llamacpp ${LLAMACPP_CARD:-6} 8086 900 -e GGML_CUDA_MMVQ_MULTI_DEPS=1 $IMAGE_PREFIX/llamacpp:${LLAMACPP_TAG:-6546e4a} --model /models/$MODEL \
  --model-draft /mtp/$GGML_MTP --spec-type draft-mtp --spec-draft-n-max 2 -bs \
  --n-gpu-layers 99 --flash-attn on --ctx-size $CTX --parallel 1 --jinja --override-tensor per_layer_token_embd=CPU \
  --threads 3 --cache-ram 12288 -b 2048 -ub 2048 --host 0.0.0.0 --port 8080; }
vllm() { mkdir -p "$VLLM_CACHE"; run vllm ${VLLM_CARD:-7} 8087 2700 -v "$VLLM_CACHE":/cache $IMAGE_PREFIX/vllm:${VLLM_TAG:-ttdxq-1211} /models/$MODEL \
  --served-model-name q --port 8080 --max-model-len $CTX --max-num-seqs 1 --reasoning-parser qwen3_5 \
  --language-model-only --enable-prefix-caching --max-num-batched-tokens 2048 --no-enable-extensible-kv-cache \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config "{\"method\":\"mtp\",\"model\":\"/mtp/$GGML_MTP\",\"quantization\":\"gguf\",\"num_speculative_tokens\":2}"; }
for e in ${@:-ruby llamacpp vllm}; do $e & done; wait; echo all done
