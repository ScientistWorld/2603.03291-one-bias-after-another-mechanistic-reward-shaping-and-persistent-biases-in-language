#!/bin/bash
# Job script submitted to compute nodes.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# The container overlay persists across jobs, so packages installed
# by setup.sh are available in subsequent runs.

set -e

cd /home/user

# Use sys.path.insert in scripts instead of PYTHONPATH.
# PYTHONPATH on GPFS causes Python import machinery to hang.
export PYTHONPATH=""
export HF_HOME="/home/user/shared/models/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/models/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER="0"

echo "=== Setup ==="
echo "Python: $(which python3)"
echo "PYTHONPATH: $PYTHONPATH"
python3 -c "import sys; print('sys.path:', sys.path[:4])" 2>/dev/null || echo "Python check failed"

# Packages are already installed via setup.sh into /home/user/pypkgs.
# They are loaded via sys.path.insert at the top of Python scripts.

# Check torch
python3 -c "import torch; print(f'torch: {torch.__version__}, cuda: {torch.cuda.is_available()}')"

# Check transformers
python3 -c "import transformers; print(f'transformers: {transformers.__version__}')"

echo ""
echo "=== Downloading reward model ==="
MODEL_NAME="Skywork/Skywork-Reward-V2-Qwen3-0.6B"
MODEL_DIR="/home/user/shared/models/hf_cache/models--${MODEL_NAME//\//--}"

if [ ! -d "$MODEL_DIR" ]; then
    python3 -c "
import sys
sys.path.insert(0, '/home/user/pypkgs')
from huggingface_hub import snapshot_download
snapshot_download('$MODEL_NAME', local_dir='$MODEL_DIR', local_dir_use_symlinks=False)
print('Model downloaded')
"
else
    echo "Model already exists at $MODEL_DIR"
fi

echo ""
echo "=== Running length bias evaluation ==="
bash scripts/evaluate.sh "skywork-qwen0.6b" "length" "1.0" "200" "200"

echo ""
echo "=== Results ==="
cat scoring/scores.json 2>/dev/null || echo "No scores generated"
