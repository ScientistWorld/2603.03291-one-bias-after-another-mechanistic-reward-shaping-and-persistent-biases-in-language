#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh [model] [bias_type] [alpha]

set -e

cd /home/user

MODEL=${1:-skywork-qwen0.6b}
BIAS=${2:-all}
ALPHA=${3:-1.0}
PROBE_SIZE=${4:-500}
EVAL_SIZE=${5:-500}
OUTPUT=${6:-/home/user/outputs/method/raw_scores.json}
ALPHA_VALUES=${7:-}
LENGTH_NEGATIVE_STYLE=${8:-generated_wrong}
GENERATED_WRONG_PATH=${9:-/home/user/data/generated/gsm8k_qwen25_wrong_test_200.jsonl}

echo "Running mechanistic reward shaping..."
echo "Model: $MODEL"
echo "Bias type: $BIAS"
echo "Alpha: $ALPHA"
mkdir -p "$(dirname "$OUTPUT")"

DEVICE="cuda"
if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    DEVICE="cpu"
    echo "Warning: CUDA not available, using CPU"
fi

CMD=(python3 -m method.run_bias_eval \
    --model "$MODEL" \
    --bias "$BIAS" \
    --alpha "$ALPHA" \
    --probe_size "$PROBE_SIZE" \
    --eval_size "$EVAL_SIZE" \
    --output "$OUTPUT" \
    --device "$DEVICE" \
    --seed 42 \
    --length_negative_style "$LENGTH_NEGATIVE_STYLE" \
    --generated_wrong_path "$GENERATED_WRONG_PATH")

if [ -n "$ALPHA_VALUES" ]; then
    CMD+=(--alpha_values "$ALPHA_VALUES")
fi

"${CMD[@]}"

echo "Method evaluation complete."
