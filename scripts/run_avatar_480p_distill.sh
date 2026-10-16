#!/usr/bin/env bash
set -e

# ==============================================================================
# LongCat 1.5 - 480p Distilled Single-Card Avatar Video Generation
# ==============================================================================

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="${WORKSPACE_DIR}/LongCat-Video"
INPUT_JSON="${WORKSPACE_DIR}/inputs/input_avatar_single.json"
OUTPUT_DIR="${WORKSPACE_DIR}/outputs"
CHECKPOINT_DIR="${WORKSPACE_DIR}/weights/LongCat-Video-Avatar-1.5"

# 1 segment = 93 frames (~3.72s @ 25fps)
# Each additional segment = +80 frames (~3.2s)
# 7 segments = 573 frames (~22.9s), perfectly covering the 20.088s audio
NUM_SEGMENTS="${1:-7}"

if [ ! -d "${REPO_DIR}" ]; then
    echo "Error: LongCat-Video repository not found at ${REPO_DIR}."
    exit 1
fi

if [ ! -d "${CHECKPOINT_DIR}" ]; then
    echo "Error: Model weights not found at ${CHECKPOINT_DIR}."
    exit 1
fi

# Activate virtual environment
if [ -f "${WORKSPACE_DIR}/.venv/bin/activate" ]; then
    source "${WORKSPACE_DIR}/.venv/bin/activate"
fi

mkdir -p "${OUTPUT_DIR}"

# Prevent CUDA memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

echo "=================================================================="
echo " Starting LongCat-Video-Avatar 1.5 (Distilled INT8, Single A100)  "
echo "=================================================================="
echo "Input JSON:     ${INPUT_JSON}"
echo "Output Dir:     ${OUTPUT_DIR}"
echo "Segments:       ${NUM_SEGMENTS} (~20-23s @ 25 FPS)"
echo "Resolution:     480p"
echo "Distillation:   Enabled (8 steps via DMD LoRA)"
echo "Quantization:   INT8 DiT"
echo "GPU Device:     NVIDIA A100-SXM4-40GB (Device 0)"
echo "VRAM Opts:      Dynamic Offload (Text/Audio Encoders -> CPU)"
echo "CUDA Alloc:     expandable_segments:True"
echo "=================================================================="

cd "${REPO_DIR}"

torchrun --nproc_per_node=1 run_demo_avatar_single_audio_to_video.py \
    --context_parallel_size 1 \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --stage_1 ai2v \
    --input_json "${INPUT_JSON}" \
    --resolution 480p \
    --num_segments "${NUM_SEGMENTS}" \
    --ref_img_index 10 \
    --mask_frame_range 3 \
    --use_distill \
    --model_type avatar-v1.5 \
    --use_int8 \
    --output_dir "${OUTPUT_DIR}"

echo "=================================================================="
echo " Video generation finished successfully! Output saved in: "
echo " ${OUTPUT_DIR}"
echo "=================================================================="
