#!/usr/bin/env bash
set -e

# ==============================================================================
# Environment Setup Script for LongCat-Video-Avatar
# ==============================================================================

echo "=================================================================="
echo " Setting up Python 3.10 & CUDA PyTorch Environment for LongCat    "
echo "=================================================================="

# Check if conda is installed
if ! command -v conda &> /dev/null; then
    if [ -f "$HOME/miniconda3/bin/conda" ]; then
        eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
    else
        echo "Conda not found. Installing Miniconda..."
        MINICONDA_INSTALLER="/tmp/miniconda.sh"
        wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "${MINICONDA_INSTALLER}"
        bash "${MINICONDA_INSTALLER}" -b -p "$HOME/miniconda3"
        eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
        conda init bash
    fi
fi

# Create environment if it doesn't exist
if ! conda info --envs | grep -q "longcat"; then
    echo "Creating conda environment 'longcat' (Python 3.10)..."
    conda create -y -n longcat python=3.10
fi

echo "Activating 'longcat' environment..."
eval "$(conda shell.bash hook)"
conda activate longcat

echo "Installing PyTorch 2.6.0 + CUDA 12.4..."
pip install --upgrade pip
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

echo "Installing build prerequisites for FlashAttention..."
pip install ninja psutil packaging wheel

echo "Installing FlashAttention 2..."
pip install flash_attn==2.7.4.post1 --no-build-isolation || echo "FlashAttention compile will fall back if CUDA toolkit missing at compile time"

echo "Installing system & audio utilities via conda..."
conda install -y -c conda-forge ffmpeg librosa

echo "Installing LongCat-Video dependencies..."
pip install -r /home/geekyrahul/AIVideo/LongCat-Video/requirements.txt
pip install -r /home/geekyrahul/AIVideo/LongCat-Video/requirements_avatar.txt
pip install "huggingface_hub[cli]"

echo "=================================================================="
echo "Environment setup complete! Activate with: conda activate longcat"
echo "=================================================================="
