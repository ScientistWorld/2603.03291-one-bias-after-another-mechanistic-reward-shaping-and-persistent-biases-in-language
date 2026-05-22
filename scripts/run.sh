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

set -euo pipefail

cd /home/user

export HF_HOME="/home/user/shared/models/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/models/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER="0"

echo "=== Environment ==="
echo "Python: $(which python3)"
python3 -c "import torch; print('  torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import transformers; print('  transformers:', transformers.__version__)"

# Model verification
MODEL_PATH="/home/user/data/downloads/Skywork-Reward-V2-Qwen3-0.6B"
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
if [ -f "/home/user/data/downloads/gsm8k/train.jsonl" ]; then
    echo "  GSM8K: found ($(wc -l < /home/user/data/downloads/gsm8k/train.jsonl) lines)"
else
    echo "  GSM8K: MISSING"
fi

if [ -d "/home/user/data/downloads/mmlu/data/test" ]; then
    echo "  MMLU: found"
else
    echo "  MMLU: MISSING"
fi

# Generate the paper-data substitute, then run active evaluation from current code.
echo ""
echo "=== Generate GSM8K Wrong Answers ==="
GENERATED_WRONG="/home/user/data/generated/gsm8k_qwen25_wrong_test_200.jsonl"
python3 data/generate_gsm8k_negatives.py \
    --model_path "/home/user/data/downloads/Qwen2.5-1.5B-Instruct" \
    --gsm8k_path "/home/user/data/downloads/gsm8k/test.jsonl" \
    --output "$GENERATED_WRONG" \
    --count 200

echo ""
echo "=== Length + Position Bias Evaluation ==="
ARTIFACT="/home/user/outputs/method/raw_scores.json"
bash scripts/method.sh \
    "skywork-qwen0.6b" \
    "length_position" \
    "1.0" \
    "200" \
    "200" \
    "$ARTIFACT" \
    "0.05,0.1,0.2,0.35,0.5,0.75,1.0" \
    "generated_wrong" \
    "$GENERATED_WRONG"
bash scripts/evaluate.sh "skywork-qwen0.6b" "$ARTIFACT" "length_bias,position_bias"

echo ""
echo "=== Results ==="
if [ -f "scoring/scores.json" ]; then
    echo "SUCCESS: scores.json generated"
    python3 -c "
import json, sys
with open('/home/user/scoring/scores.json') as f:
    data = json.load(f)
print(json.dumps(data, indent=2))
"
else
    echo "FAILURE: scores.json not generated"
    exit 1
fi
