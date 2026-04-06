#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting jobs.

set -e

cd /home/user

# Add local packages to PYTHONPATH
export PYTHONPATH="/home/user/pypkgs:$PYTHONPATH"
export HF_HOME="/home/user/shared/models/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/models/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER="0"

# Install packages (if not already installed in overlay)
echo "=== Setting up environment ==="
if [ -f environment/setup.sh ]; then
    bash environment/setup.sh
fi

# Download reward model if not present
echo "=== Downloading reward model ==="
MODEL_NAME="Skywork/Skywork-Reward-V2-Qwen3-0.6B"
MODEL_DIR="/home/user/shared/models/hf_cache/models--${MODEL_NAME//\//--}"

if [ ! -d "$MODEL_DIR" ]; then
    echo "Downloading $MODEL_NAME..."
    # Use pre-installed huggingface tools
    python3 -c "
import sys
sys.path.insert(0, '/home/user/pypkgs')
from huggingface_hub import snapshot_download
snapshot_download('$MODEL_NAME', local_dir='$MODEL_DIR', local_dir_use_symlinks=False)
" 2>/dev/null || echo "Warning: Could not download model, will try from cache"
fi

# Also check HF cache
export HF_HOME="/home/user/shared/models/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/models/hf_cache"

echo "=== Running bias evaluation ==="
bash scripts/evaluate.sh "skywork-qwen0.6b" "length" "1.0" "500" "500"

echo "=== Evaluation complete ==="
echo "Results:"
cat scoring/scores.json 2>/dev/null || echo "No scores yet"
