#!/bin/bash
# Score the visible train slice from an existing method artifact.
#
# Contract mirrors scripts/evaluate.sh:
#   ./evaluate_train.sh [model] [artifact_path] [experiments]

set -e

cd /home/user

MODEL=${1:-skywork-qwen0.6b}
ARTIFACT=${2:-/home/user/outputs/method/raw_scores.json}
EXPERIMENTS=${3:-length_bias}

echo "Scoring train slice: model=$MODEL, artifact=$ARTIFACT, experiments=$EXPERIMENTS"
python3 -m eval.train.evaluate \
    --model "$MODEL" \
    --input "$ARTIFACT" \
    --output /home/user/scoring/scores_train.json \
    --experiments "$EXPERIMENTS"

echo "Train-slice evaluation complete. Results in scoring/scores_train.json"
