#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction.

set -e

cd /home/user

echo "==================================="
echo "Mechanistic Reward Shaping Reproduction"
echo "==================================="

# Step 1: Run baseline (unmodified reward model)
echo ""
echo "--- Step 1: Baseline Evaluation ---"
bash scripts/baseline.sh "skywork-qwen0.6b"

# Step 2: Run with debiasing (length probe)
echo ""
echo "--- Step 2: Length Bias Debiasing ---"
bash scripts/evaluate.sh "skywork-qwen0.6b" "length" "1.0" "500" "500"

# Step 3: Run with debiasing (uncertainty probe)
echo ""
echo "--- Step 3: Uncertainty Bias Debiasing ---"
bash scripts/evaluate.sh "skywork-qwen0.6b" "uncertainty" "1.0" "500" "500"

# Step 4: Run with debiasing (position probe)
echo ""
echo "--- Step 4: Position Bias Debiasing ---"
bash scripts/evaluate.sh "skywork-qwen0.6b" "position" "1.0" "500" "500"

# Step 5: Run full evaluation with all biases
echo ""
echo "--- Step 5: Full Evaluation (All Biases) ---"
bash scripts/method.sh "skywork-qwen0.6b" "all" "1.0"

echo ""
echo "==================================="
echo "Reproduction complete!"
echo "Results in scoring/scores.json"
echo "==================================="
