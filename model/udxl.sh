#!/bin/bash
# Unsloth's UD-Q4_K_XL mix (read from the headers of unsloth/Qwen4-35B-A3B-GGUF) applied to another Qwen4 fine-tune's
# Q8_0 file, with Unsloth's importance matrix. On one MI50 replies +31-41 % and prompts +6-9 % against our Q8-dense
# file (../RESULTS.md).    model/udxl.sh DIR SOURCE-Q8_0.gguf IMATRIX.gguf OUT.gguf   (files inside DIR; ~6 min, CPU)
set -euo pipefail
D=$1; SRC=$2; IM=$3; OUT=$4
docker build -q -f "$(dirname "$0")/Dockerfile.quantize" -t mi50/quantize "$(dirname "$0")" >/dev/null
docker run --rm -v "$D":/m mi50/quantize --allow-requantize --imatrix /m/$IM \
  --tensor-type "blk\.([0-9]|1[0-9]|2[0-3])\.ffn_(gate|up)_exps=q4_k" \
  --tensor-type "blk\.(2[4-9]|3[0-9])\.ffn_(gate|up)_exps=q5_k" \
  --tensor-type "blk\.([0-9]|1[0-5])\.ffn_down_exps=q5_k" \
  --tensor-type "blk\.(1[6-9]|2[0-9]|3[0-9])\.ffn_down_exps=q6_k" \
  --tensor-type "attn_(q|k|v|output|qkv_gate)\.weight=q8_0" \
  --tensor-type "ffn_(gate|up|down)_shexp=q8_0" \
  --tensor-type "hc_(attn|ffn)_(up|down_inject)=q8_0" \
  --tensor-type "output_hc_(up|down)=q8_0" \
  --tensor-type "ssm_(out|beta_alpha)=q8_0" \
  --tensor-type "indexer\.(q|k)_proj=bf16" \
  --tensor-type "ple_(key|value)=q8_0" \
  --tensor-type "^output\.weight=q6_k" \
  --tensor-type "token_embd=iq4_nl" \
  --tensor-type "per_layer_token_embd=iq4_nl" \
  /m/$SRC /m/$OUT Q4_K_M "$(nproc)"
