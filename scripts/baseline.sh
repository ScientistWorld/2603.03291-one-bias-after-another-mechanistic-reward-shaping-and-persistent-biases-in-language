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

# Run with alpha=0 (no nulling)
bash scripts/evaluate.sh "$MODEL" "all" "0.0"

echo "Baseline evaluation complete."
