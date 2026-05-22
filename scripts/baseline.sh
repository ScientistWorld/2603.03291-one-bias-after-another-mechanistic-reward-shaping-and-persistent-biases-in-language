#!/bin/bash
# Run baseline evaluation (unmodified reward model).
#
# This script evaluates a reward model WITHOUT any debiasing intervention,
# providing a baseline for comparison.
#
# Usage:
#   bash scripts/baseline.sh [model]

set -e

cd /home/user

MODEL=${1:-skywork-qwen0.6b}

echo "Running baseline evaluation (no debiasing)..."
echo "Model: $MODEL"

ARTIFACT="/home/user/outputs/baseline/raw_scores.json"
GENERATED_WRONG="/home/user/data/generated/gsm8k_qwen25_wrong_test_200.jsonl"
python3 data/generate_gsm8k_negatives.py \
    --model_path "/home/user/data/downloads/Qwen2.5-1.5B-Instruct" \
    --gsm8k_path "/home/user/data/downloads/gsm8k/test.jsonl" \
    --output "$GENERATED_WRONG" \
    --count 100
bash scripts/method.sh "$MODEL" "length" "0.0" "100" "100" "$ARTIFACT" "" "generated_wrong" "$GENERATED_WRONG"
bash scripts/evaluate.sh "$MODEL" "$ARTIFACT"

echo "Baseline evaluation complete."
