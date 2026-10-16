#!/usr/bin/env bash
# ==============================================================================
# bootstrap.sh — Fresh Instance Setup for LongCat-Video-Avatar 1.5
# ==============================================================================
# Usage:
#   bash scripts/bootstrap.sh [--skip-weights] [--skip-repo] [--skip-env]
#
# What this does (in order):
#   1. Installs system packages (ffmpeg, git, git-lfs, uv)
#   2. Clones the LongCat-Video repo (if not present)
#   3. Creates a Python venv via uv and installs all dependencies
#   4. Downloads model weights from Hugging Face
#   5. Smoke-tests the environment (torch + CUDA)
# ==============================================================================

set -euo pipefail

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="${WORKSPACE_DIR}/LongCat-Video"
VENV_DIR="${WORKSPACE_DIR}/.venv"
WEIGHTS_DIR="${WORKSPACE_DIR}/weights"
SCRIPTS_DIR="${WORKSPACE_DIR}/scripts"

# Flags
SKIP_WEIGHTS=false
SKIP_REPO=false
SKIP_ENV=false

for arg in "$@"; do
    case "$arg" in
        --skip-weights) SKIP_WEIGHTS=true ;;
        --skip-repo)    SKIP_REPO=true ;;
        --skip-env)     SKIP_ENV=true ;;
    esac
done

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
log()  { echo -e "\n\033[1;34m[BOOTSTRAP]\033[0m $*"; }
ok()   { echo -e "\033[1;32m  ✔ $*\033[0m"; }
warn() { echo -e "\033[1;33m  ⚠ $*\033[0m"; }
fail() { echo -e "\033[1;31m  ✘ $*\033[0m"; exit 1; }

log "============================================================"
log " LongCat-Video-Avatar 1.5 — Fresh Instance Bootstrap"
log " Workspace: ${WORKSPACE_DIR}"
log "============================================================"

# --------------------------------------------------------------------------
# Step 1: System packages
# --------------------------------------------------------------------------
log "Step 1/5 — Installing system packages..."

if command -v apt-get &>/dev/null; then
    sudo apt-get update -qq
    sudo apt-get install -y --no-install-recommends \
        git git-lfs ffmpeg curl wget build-essential libsndfile1 \
        2>/dev/null || warn "Some apt packages may have failed (non-fatal)"
    git lfs install --skip-repo 2>/dev/null || true
    ok "System packages installed"
else
    warn "apt-get not found — skipping (ensure ffmpeg & git-lfs are available)"
fi

# Install uv if not present
if ! command -v uv &>/dev/null; then
    log "Installing uv (fast Python package manager)..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
    ok "uv installed"
else
    ok "uv already present: $(uv --version)"
fi

# --------------------------------------------------------------------------
# Step 2: Clone LongCat-Video repo
# --------------------------------------------------------------------------
if [ "$SKIP_REPO" = false ]; then
    log "Step 2/5 — Setting up LongCat-Video repository..."
    if [ -d "${REPO_DIR}/.git" ]; then
        ok "Repo already cloned — pulling latest..."
        git -C "${REPO_DIR}" pull --ff-only 2>/dev/null || warn "git pull failed (using existing code)"
    else
        git clone https://github.com/meituan-longcat/LongCat-Video.git "${REPO_DIR}"
        ok "Repo cloned to ${REPO_DIR}"
    fi
else
    ok "Step 2/5 — Skipping repo clone (--skip-repo)"
fi

if [ ! -f "${REPO_DIR}/run_demo_avatar_single_audio_to_video.py" ]; then
    fail "Inference script not found in ${REPO_DIR}. Re-run without --skip-repo."
fi

# --------------------------------------------------------------------------
# Step 3: Python venv + dependencies
# --------------------------------------------------------------------------
if [ "$SKIP_ENV" = false ]; then
    log "Step 3/5 — Creating Python virtual environment and installing dependencies..."

    if [ ! -d "${VENV_DIR}" ]; then
        uv venv "${VENV_DIR}" --python 3.12
        ok "venv created at ${VENV_DIR}"
    else
        ok "venv already exists at ${VENV_DIR}"
    fi

    VENV_PYTHON="${VENV_DIR}/bin/python"
    UV_CMD="uv pip install --python ${VENV_PYTHON}"

    log "  Installing PyTorch 2.6.0 + CUDA 12.4..."
    ${UV_CMD} torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0 \
        --index-url https://download.pytorch.org/whl/cu124
    ok "PyTorch installed"

    log "  Installing FlashAttention 2..."
    ${UV_CMD} ninja psutil packaging wheel
    ${UV_CMD} flash_attn==2.7.4.post1 --no-build-isolation \
        || warn "FlashAttention install failed — will fall back to standard attention"

    log "  Installing LongCat-Video requirements..."
    ${UV_CMD} -r "${REPO_DIR}/requirements.txt"
    ${UV_CMD} -r "${REPO_DIR}/requirements_avatar.txt"

    log "  Installing Hugging Face CLI..."
    ${UV_CMD} "huggingface_hub[cli]"

    ok "All Python dependencies installed"
else
    ok "Step 3/5 — Skipping env setup (--skip-env)"
fi

if [ ! -f "${VENV_DIR}/bin/torchrun" ]; then
    fail "torchrun not found in venv. Re-run without --skip-env."
fi

# --------------------------------------------------------------------------
# Step 4: Download model weights
# --------------------------------------------------------------------------
if [ "$SKIP_WEIGHTS" = false ]; then
    log "Step 4/5 — Downloading model weights from Hugging Face..."
    log "  (This may take 30–60 min; ~30 GB total)"

    VENV_HF="${VENV_DIR}/bin/huggingface-cli"
    mkdir -p "${WEIGHTS_DIR}/LongCat-Video"
    mkdir -p "${WEIGHTS_DIR}/LongCat-Video-Avatar-1.5"

    log "  Downloading base LongCat-Video components (tokenizer, text_encoder, vae)..."
    "${VENV_HF}" download meituan-longcat/LongCat-Video \
        --local-dir "${WEIGHTS_DIR}/LongCat-Video" \
        --include "tokenizer/*" "text_encoder/*" "vae/*" "config.json" \
        --exclude "dit/*" "lora/*"
    ok "Base weights downloaded"

    log "  Downloading LongCat-Video-Avatar-1.5 (INT8 DiT, DMD LoRA, Whisper, vocal_separator)..."
    "${VENV_HF}" download meituan-longcat/LongCat-Video-Avatar-1.5 \
        --local-dir "${WEIGHTS_DIR}/LongCat-Video-Avatar-1.5" \
        --include "scheduler/*" "base_model_int8/*" "lora/dmd_lora.safetensors" \
                  "vocal_separator/*" "whisper-large-v3/*" "config.json" \
        --exclude "base_model/*" "chinese-wav2vec2-base/*" "assets/*" "*.msgpack" "*fp32*"
    ok "Avatar-1.5 weights downloaded"
else
    ok "Step 4/5 — Skipping weights download (--skip-weights)"
fi

if [ ! -d "${WEIGHTS_DIR}/LongCat-Video-Avatar-1.5" ]; then
    fail "Weights directory not found. Re-run without --skip-weights."
fi

# --------------------------------------------------------------------------
# Step 5: Smoke test
# --------------------------------------------------------------------------
log "Step 5/5 — Running environment smoke test..."

"${VENV_DIR}/bin/python" - <<'PYEOF'
import sys
print(f"  Python:  {sys.version.split()[0]}")

import torch
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  VRAM: {mem_gb:.1f} GB")
else:
    print("  WARNING: CUDA not available — inference will not work!")

import torchaudio, torchvision, librosa, soundfile, transformers, diffusers
print(f"  torchaudio:   {torchaudio.__version__}")
print(f"  transformers: {transformers.__version__}")
print(f"  diffusers:    {diffusers.__version__}")
print(f"  librosa:      {librosa.__version__}")

try:
    import flash_attn
    print(f"  flash_attn:   {flash_attn.__version__}")
except ImportError:
    print("  flash_attn:   NOT installed (will use standard attention)")
PYEOF

ok "Smoke test passed"

# --------------------------------------------------------------------------
# Done
# --------------------------------------------------------------------------
echo ""
echo -e "\033[1;32m============================================================\033[0m"
echo -e "\033[1;32m  Bootstrap complete! Instance is ready.\033[0m"
echo -e "\033[1;32m============================================================\033[0m"
echo ""
echo "  To generate the full 55s video, run:"
echo "    bash ${SCRIPTS_DIR}/run_full.sh"
echo ""
echo "  For a quick 10s test:"
echo "    bash ${SCRIPTS_DIR}/run_10s_test.sh"
echo ""
