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

cd /home/user

# IMPORTANT: Use sys.path.insert in Python, NOT PYTHONPATH env var.
# PYTHONPATH on GPFS causes torch._C to hang on import.
export PYTHONPATH=""
export HF_HOME="/home/user/shared/models/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/models/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER="0"

echo "=== Environment ==="
echo "Python: $(which python3)"
echo "Checking packages..."
python3 -c "import sys; sys.path.insert(0,'/home/user/pypkgs'); import torch; print('  torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" || echo "  torch import failed (this is OK if packages are in overlay)"

# Model is pre-downloaded at /home/user/shared_models/
echo ""
echo "Model: /home/user/shared_models/Skywork-Reward-V2-Qwen3-0.6B"
if [ -d "/home/user/shared_models/Skywork-Reward-V2-Qwen3-0.6B" ] && [ "$(ls -A /home/user/shared_models/Skywork-Reward-V2-Qwen3-0.6B 2>/dev/null)" ]; then
    echo "  Model found! ($(du -sh /home/user/shared_models/Skywork-Reward-V2-Qwen3-0.6B 2>/dev/null | cut -f1))"
else
    echo "  Model MISSING! Will try to download..."
    python3 -c "
import sys
sys.path.insert(0, '/home/user/pypkgs')
from huggingface_hub import snapshot_download
snapshot_download('Skywork/Skywork-Reward-V2-Qwen3-0.6B', local_dir='/home/user/shared_models/Skywork-Reward-V2-Qwen3-0.6B', local_dir_use_symlinks=False)
"
fi

# Datasets
echo ""
echo "Datasets:"
ls /home/user/shared/datasets/gsm8k/ >/dev/null 2>&1 && echo "  GSM8K: found" || echo "  GSM8K: MISSING"
ls /home/user/shared/datasets/mmlu/ >/dev/null 2>&1 && echo "  MMLU: found" || echo "  MMLU: MISSING"

echo ""
echo "=== Running length bias evaluation ==="
bash scripts/evaluate.sh "skywork-qwen0.6b" "length" "1.0" "200" "200"

echo ""
echo "=== Results ==="
if [ -f "scoring/scores.json" ]; then
    echo "SUCCESS:"
    cat scoring/scores.json
else
    echo "FAILURE: scores.json not generated"
    exit 1
fi
