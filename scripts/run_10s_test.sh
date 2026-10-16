#!/usr/bin/env bash
set -e

# ==============================================================================
# LongCat 1.5 - 480p Distilled Single-Card (10-Second Test)
# ==============================================================================

WORKSPACE_DIR="/home/geekyrahul/AIVideo"
REPO_DIR="${WORKSPACE_DIR}/LongCat-Video"
INPUT_JSON="${1:-${WORKSPACE_DIR}/inputs/config_10s_landscape.json}"
OUTPUT_DIR="${WORKSPACE_DIR}/outputs/test_10s"
CHECKPOINT_DIR="${WORKSPACE_DIR}/weights/LongCat-Video-Avatar-1.5"
BASE_WEIGHTS_DIR="${WORKSPACE_DIR}/weights/LongCat-Video"

echo "=================================================================="
echo " LongCat 1.5 Avatar Generation: 10-Second Distilled Test (480p)   "
echo "=================================================================="
echo "Working directory: ${WORKSPACE_DIR}"
echo "Input JSON:        ${INPUT_JSON}"
echo "Output Directory:  ${OUTPUT_DIR}"
echo "Model Checkpoint:  ${CHECKPOINT_DIR}"
echo "Segments:          3 (~10.12s @ 25 FPS)"
echo "Mode:              Single GPU (Card 0), 480p, Distilled (8 steps), INT8"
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
    echo "Please ensure weights are downloaded to ${CHECKPOINT_DIR}"
    exit 1
fi

if [ ! -d "${BASE_WEIGHTS_DIR}" ]; then
    echo "Warning: Base weights directory (${BASE_WEIGHTS_DIR}) not found."
    echo "Note: LongCat-Video-Avatar requires tokenizer, text_encoder, and vae from base LongCat-Video."
fi

mkdir -p "${OUTPUT_DIR}"

if [ -f "${WORKSPACE_DIR}/.venv/bin/activate" ]; then
    source "${WORKSPACE_DIR}/.venv/bin/activate"
fi

cd "${REPO_DIR}"

export CUDA_VISIBLE_DEVICES=0

echo "Executing inference via torchrun..."
"${WORKSPACE_DIR}/.venv/bin/torchrun" --nproc_per_node=1 run_demo_avatar_single_audio_to_video.py \
    --context_parallel_size 1 \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --stage_1 ai2v \
    --input_json "${INPUT_JSON}" \
    --resolution 480p \
    --num_segments 3 \
    --ref_img_index 10 \
    --mask_frame_range 3 \
    --use_distill \
    --model_type avatar-v1.5 \
    --use_int8 \
    --output_dir "${OUTPUT_DIR}"

echo "=================================================================="
echo "Inference finished successfully!"
echo "Check generated video at: ${OUTPUT_DIR}/video_continue_3.mp4"
echo "=================================================================="
