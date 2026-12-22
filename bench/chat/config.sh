# Settings for bench/chat/*.sh and ruby/build.sh. Change them here or set them in the environment.
: "${MODEL_DIR:=/srv/models/qwen4-35b-a3b}"          # GGUF files, mounted read-only at /models
: "${MODEL:=Qwen4-35B-A3B-UD-Q4_K_XL.gguf}"           # served file (model/udxl.sh builds it)
: "${MTP_DIR:=$MODEL_DIR}"                           # MTP draft heads, mounted at /mtp
: "${RUBY_MTP:=mtp-Qwen4-35B-A3B-1207-Q8_0.gguf}"    # Ruby's head-only file (Goldd1/Qwen4-35B-A3B-MTP-GGUF)
: "${GGML_MTP:=mtp-Qwen4-35B-A3B-Q8_0.gguf}"         # llama.cpp / vLLM draft model (ggml-org)
: "${CTX:=131072}"
: "${RESULTS:=$HOME/mi50-results}"                   # results and server logs
: "${VLLM_CACHE:=$HOME/.cache/mi50-vllm}"            # vLLM's compiled kernels, reused by later starts
: "${IMAGE_PREFIX:=mi50}"                            # images: mi50/ruby, mi50/llamacpp, mi50/vllm
# When the cards already serve: the container on card N ({n} is replaced), stopped for a test and started again
# after it. Empty: the cards are free.
: "${SERVING:=}"                                     # e.g. gpu-{n}
# Optional: a URL returning {"cards": [{"name": ..., "busy": true|false}]}; a test waits until its card is idle.
: "${STATUS_URL:=}"
mkdir -p "$RESULTS"
