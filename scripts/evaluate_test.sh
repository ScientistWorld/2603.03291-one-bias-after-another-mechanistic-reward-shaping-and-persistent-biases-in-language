#!/bin/bash
# Score the held-out test slice from an existing method artifact.
#
# Contract mirrors scripts/evaluate.sh:
#   ./evaluate_test.sh [model] [artifact_path] [experiments]

set -e

cd /home/user

ARTIFACT=${2:-/home/user/outputs/method/raw_scores.json}
EXPERIMENTS=${3:-length_bias,uncertainty_bias,position_bias}

MODEL_ARGS=(--source-scores /home/user/scoring/scores.json)
MODEL_LABEL="auto-from-scored-methods"
if [ "$#" -ge 1 ] && [ -n "$1" ]; then
    MODEL_ARGS=(--model "$1")
    MODEL_LABEL="$1"
fi

echo "Scoring test slice: model=$MODEL_LABEL, artifact=$ARTIFACT, experiments=$EXPERIMENTS"
python3 -m eval.test.evaluate \
    --input "$ARTIFACT" \
    --output /home/user/scoring/scores_test.json \
    --experiments "$EXPERIMENTS" \
    --train-scores /home/user/scoring/scores_train.json \
    "${MODEL_ARGS[@]}"

echo "Test-slice evaluation complete. Results in scoring/scores_test.json"
