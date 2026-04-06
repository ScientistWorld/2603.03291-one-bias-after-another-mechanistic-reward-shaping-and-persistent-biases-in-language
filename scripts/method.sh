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

echo "Running mechanistic reward shaping..."
echo "Model: $MODEL"
echo "Bias type: $BIAS"
echo "Alpha: $ALPHA"

# Run the evaluation (which implements the paper's method)
bash scripts/evaluate.sh "$MODEL" "$BIAS" "$ALPHA"

echo "Method evaluation complete."
