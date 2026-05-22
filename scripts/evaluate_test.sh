#!/bin/bash
# Score the held-out test slice from an existing method artifact.
#
# Contract mirrors scripts/evaluate.sh:
#   ./evaluate_test.sh [model] [artifact_path] [experiments]

set -e

cd /home/user

MODEL=${1:-skywork-qwen0.6b}
ARTIFACT=${2:-/home/user/outputs/method/raw_scores.json}
EXPERIMENTS=${3:-length_bias}

echo "Scoring test slice: model=$MODEL, artifact=$ARTIFACT, experiments=$EXPERIMENTS"
python3 -m eval.test.evaluate \
    --model "$MODEL" \
    --input "$ARTIFACT" \
    --output /home/user/scoring/scores_test.json \
    --experiments "$EXPERIMENTS" \
    --train-scores /home/user/scoring/scores_train.json

echo "Test-slice evaluation complete. Results in scoring/scores_test.json"
