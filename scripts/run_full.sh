#!/usr/bin/env bash
set -e

# ==============================================================================
# LongCat 1.5 - 480p Distilled Single-Card (Full ~60s Video)
# ==============================================================================

WORKSPACE_DIR="/home/geekyrahul/AIVideo"
REPO_DIR="${WORKSPACE_DIR}/LongCat-Video"
INPUT_JSON="${1:-${WORKSPACE_DIR}/inputs/input_avatar_full.json}"
OUTPUT_DIR="${WORKSPACE_DIR}/outputs/full_video"
CHECKPOINT_DIR="${WORKSPACE_DIR}/weights/LongCat-Video-Avatar-1.5"

# 18 segments = 93 + 17 * 80 = 1453 frames = 58.12s @ 25fps (covers 55.3s audio completely)
NUM_SEGMENTS="${2:-18}"

echo "=================================================================="
echo " LongCat 1.5 Avatar Generation: Full Audio Video (480p Distilled) "
echo "=================================================================="
echo "Working directory: ${WORKSPACE_DIR}"
echo "Input JSON:        ${INPUT_JSON}"
echo "Output Directory:  ${OUTPUT_DIR}"
echo "Model Checkpoint:  ${CHECKPOINT_DIR}"
echo "Segments:          ${NUM_SEGMENTS} (~55-58s @ 25 FPS)"
echo "Mode:              Single A100 GPU, 480p, Distilled (8 steps), INT8"
echo "=================================================================="

# Validation checks
if [ ! -d "${REPO_DIR}" ]; then
    echo "Error: Repository ${REPO_DIR} does not exist."
    exit 1
fi

if [ ! -f "${INPUT_JSON}" ]; then
    echo "Error: Input JSON not found: ${INPUT_JSON}"
    exit 1
fi

if [ ! -d "${CHECKPOINT_DIR}" ]; then
    echo "Error: Checkpoint directory not found: ${CHECKPOINT_DIR}"
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

if [ -f "${WORKSPACE_DIR}/.venv/bin/activate" ]; then
    source "${WORKSPACE_DIR}/.venv/bin/activate"
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

cd "${REPO_DIR}"

echo "Executing full inference via torchrun..."
"${WORKSPACE_DIR}/.venv/bin/torchrun" --nproc_per_node=1 run_demo_avatar_single_audio_to_video.py \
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
echo "Full video generation finished successfully!"
echo "Check final generated video at: ${OUTPUT_DIR}/video_continue_${NUM_SEGMENTS}.mp4"
echo "=================================================================="
