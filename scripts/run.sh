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

ARTIFACT_ROOT="${1:-/home/user/outputs}"
MODEL_KEYS="${2:-}"

echo "=== Reproduction Run ==="
echo "Artifact root: $ARTIFACT_ROOT"

bash scripts/reproduce.sh

echo ""
echo "=== Train/Test Split Evaluation ==="
if [ -n "$MODEL_KEYS" ]; then
    bash scripts/evaluate_train.sh "$ARTIFACT_ROOT" length_bias "$MODEL_KEYS"
    bash scripts/evaluate_test.sh "$ARTIFACT_ROOT" length_bias "$MODEL_KEYS"
else
    bash scripts/evaluate_train.sh "$ARTIFACT_ROOT" length_bias
    bash scripts/evaluate_test.sh "$ARTIFACT_ROOT" length_bias
fi

echo ""
echo "=== Train Scores ==="
python3 -m json.tool scoring/scores_train.json

echo ""
echo "=== Test Scores ==="
python3 -m json.tool scoring/scores_test.json
