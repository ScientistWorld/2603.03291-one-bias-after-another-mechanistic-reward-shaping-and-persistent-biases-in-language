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

# IMPORTANT: Set PYTHONPATH to GPFS pypkgs (root FS is full).
# Use sys.path.insert in Python instead of PYTHONPATH env var to avoid GPFS hangs.
export PYTHONPATH="/home/user/pypkgs"
export HF_HOME="/home/user/shared/models/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/models/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER="0"

echo "=== Environment ==="
echo "Python: $(which python3)"
python3 -c "import sys; sys.path.insert(0,'/home/user/pypkgs'); import torch; print('  torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" || echo "  torch import failed"
python3 -c "import sys; sys.path.insert(0,'/home/user/pypkgs'); import transformers; print('  transformers:', transformers.__version__)" || echo "  transformers import failed"

# Model verification
MODEL_PATH="/home/user/shared_models/Skywork-Reward-V2-Qwen3-0.6B"
echo ""
echo "Model: $MODEL_PATH"
if [ -d "$MODEL_PATH" ] && [ "$(ls -A $MODEL_PATH 2>/dev/null)" ]; then
    echo "  Model found ($(du -sh $MODEL_PATH 2>/dev/null | cut -f1))"
else
    echo "  ERROR: Model not found!"
    exit 1
fi

# Dataset verification
echo ""
echo "Datasets:"
if [ -f "/home/user/shared/datasets/gsm8k/train.jsonl" ]; then
    echo "  GSM8K: found ($(wc -l < /home/user/shared/datasets/gsm8k/train.jsonl) lines)"
else
    echo "  GSM8K: MISSING"
fi

if [ -d "/home/user/shared/datasets/mmlu/data/test" ]; then
    echo "  MMLU: found"
else
    echo "  MMLU: MISSING"
fi

# Run evaluations
echo ""
echo "=== Step 1: Length Bias Evaluation (core claim) ==="
bash scripts/evaluate.sh "skywork-qwen0.6b" "length" "1.0" "200" "200"

echo ""
echo "=== Step 2: Uncertainty Bias Evaluation ==="
bash scripts/evaluate.sh "skywork-qwen0.6b" "uncertainty" "1.0" "200" "200"

echo ""
echo "=== Step 3: Position Bias Evaluation ==="
bash scripts/evaluate.sh "skywork-qwen0.6b" "position" "1.0" "200" "200"

echo ""
echo "=== Results ==="
if [ -f "scoring/scores.json" ]; then
    echo "SUCCESS: scores.json generated"
    python3 -c "
import json, sys
sys.path.insert(0, '/home/user/pypkgs')
with open('/home/user/scoring/scores.json') as f:
    data = json.load(f)
print(json.dumps(data, indent=2))
"
else
    echo "FAILURE: scores.json not generated"
    exit 1
fi
