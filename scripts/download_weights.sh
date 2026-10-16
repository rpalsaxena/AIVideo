#!/usr/bin/env bash
set -e

# Target directory for weights (relative to LongCat-Video or specified path)
WEIGHTS_DIR="${1:-./weights}"
mkdir -p "${WEIGHTS_DIR}"

echo "=========================================================="
echo "Downloading LongCat-Video foundational components (excluding DiT)"
echo "Target: ${WEIGHTS_DIR}/LongCat-Video"
echo "=========================================================="

# Only tokenizer, text_encoder, and vae are needed from base LongCat-Video
huggingface-cli download meituan-longcat/LongCat-Video \
    --local-dir "${WEIGHTS_DIR}/LongCat-Video" \
    --include "tokenizer/*" "text_encoder/*" "vae/*" "config.json" \
    --exclude "dit/*" "lora/*"

echo "=========================================================="
echo "Downloading LongCat-Video-Avatar-1.5 components (Distill + INT8)"
echo "Target: ${WEIGHTS_DIR}/LongCat-Video-Avatar-1.5"
echo "=========================================================="

# For distilled INT8 single-card inference, we need:
# - base_model_int8
# - lora/dmd_lora.safetensors
# - scheduler
# - whisper-large-v3 (excluding flax / duplicate weights)
# - vocal_separator
huggingface-cli download meituan-longcat/LongCat-Video-Avatar-1.5 \
    --local-dir "${WEIGHTS_DIR}/LongCat-Video-Avatar-1.5" \
    --include "scheduler/*" "base_model_int8/*" "lora/dmd_lora.safetensors" "vocal_separator/*" "whisper-large-v3/*" "config.json" \
    --exclude "base_model/*" "chinese-wav2vec2-base/*" "assets/*" "*.msgpack" "*fp32*"

echo "=========================================================="
echo "Weights download completed successfully!"
echo "=========================================================="
