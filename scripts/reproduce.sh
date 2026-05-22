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

# Step 1: Run the validated baseline and debiased low-complexity bias reproduction.
echo ""
echo "--- Step 1: Length Bias Reproduction ---"
ARTIFACT="/home/user/outputs/method/raw_scores.json"
GENERATED_WRONG="/home/user/data/generated/gsm8k_qwen25_wrong_test_200.jsonl"
python3 data/generate_gsm8k_negatives.py \
    --model_path "/home/user/data/downloads/Qwen2.5-1.5B-Instruct" \
    --gsm8k_path "/home/user/data/downloads/gsm8k/test.jsonl" \
    --output "$GENERATED_WRONG" \
    --count 200
bash scripts/method.sh "skywork-qwen0.6b" "length" "1.0" "200" "200" "$ARTIFACT" "" "generated_wrong" "$GENERATED_WRONG"
bash scripts/evaluate.sh "skywork-qwen0.6b" "$ARTIFACT" "length_bias"

# Step 2: Optional broader low-complexity bias run. This writes a separate
# artifact for inspection and does not replace the validated score contract.
echo ""
echo "--- Step 2: All Biases Small Run ---"
ARTIFACT="/home/user/outputs/method/all_raw_scores.json"
bash scripts/method.sh "skywork-qwen0.6b" "all" "1.0" "100" "100" "$ARTIFACT" "" "generated_wrong" "$GENERATED_WRONG"

echo ""
echo "==================================="
echo "Reproduction complete!"
echo "Results in scoring/scores.json"
echo "==================================="
