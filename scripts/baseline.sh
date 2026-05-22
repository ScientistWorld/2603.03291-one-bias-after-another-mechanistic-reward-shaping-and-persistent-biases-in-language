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
bash scripts/method.sh "$MODEL" "length" "0.0" "100" "100" "$ARTIFACT" "" "perturbed_solution"
bash scripts/evaluate.sh "$MODEL" "$ARTIFACT"

echo "Baseline evaluation complete."
