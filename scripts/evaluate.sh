#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script scores an existing method artifact and writes scoring/scores.json.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"experiments": {"length_bias": {"results": {"skywork_qwen0.6b_baseline": {...}, "skywork_qwen0.6b_debiased": {...}}}}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   ./evaluate.sh [model] [artifact_path] [experiments]

set -e

cd /home/user

MODEL=${1:-skywork-qwen0.6b}
ARTIFACT=${2:-/home/user/outputs/method/raw_scores.json}
EXPERIMENTS=${3:-length_bias}

echo "Scoring artifact: model=$MODEL, artifact=$ARTIFACT, experiments=$EXPERIMENTS"
python3 -m eval.run_evaluation --model "$MODEL" --input "$ARTIFACT" --output /home/user/scoring/scores.json --experiments "$EXPERIMENTS"

echo "Evaluation complete. Results in scoring/scores.json"
