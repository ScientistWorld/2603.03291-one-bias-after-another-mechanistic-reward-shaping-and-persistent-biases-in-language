#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: Install to /home/user/pypkgs which has ample space.
# The system Python at /usr/local has limited space.

set -e

PYPATH="/home/user/pypkgs"
mkdir -p "$PYPATH"

# Core ML dependencies (CUDA-enabled PyTorch)
pip install --target="$PYPATH" \
    torch \
    torchvision \
    torchaudio \
    --index-url https://download.pytorch.org/whl/cu121 \
    --ignore-installed

# HuggingFace ecosystem
pip install --target="$PYPATH" \
    transformers \
    datasets \
    huggingface_hub \
    accelerate \
    sentencepiece \
    protobuf \
    pandas \
    --ignore-installed

# For data processing
pip install --target="$PYPATH" \
    tqdm \
    numpy \
    scipy \
    --ignore-installed
