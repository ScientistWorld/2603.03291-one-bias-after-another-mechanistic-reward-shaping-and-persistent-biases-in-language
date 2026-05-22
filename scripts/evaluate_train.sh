#!/bin/bash
# Score the visible train slice from an existing method artifact.
#
# Contract for ResearchGym split scoring:
#   ./evaluate_train.sh [artifact_or_outputs_dir] [experiments] [optional_model_keys]
#
# The script scores a method-produced artifact. By default it infers method
# keys from scoring/scores.json so future variants are scored without changing
# this wrapper; pass optional_model_keys only for standalone raw artifacts.

set -e

cd /home/user

ARTIFACT_ROOT=${1:-/home/user/outputs}
EXPERIMENTS=${2:-length_bias}
MODEL_KEYS=${3:-}
SOURCE_SCORES=${SOURCE_SCORES:-/home/user/scoring/scores.json}

if [ -f "$ARTIFACT_ROOT" ]; then
    ARTIFACT="$ARTIFACT_ROOT"
elif [ -f "$ARTIFACT_ROOT/method/raw_scores.json" ]; then
    ARTIFACT="$ARTIFACT_ROOT/method/raw_scores.json"
elif [ -f "$ARTIFACT_ROOT/raw_scores.json" ]; then
    ARTIFACT="$ARTIFACT_ROOT/raw_scores.json"
elif [ -f /home/user/outputs/method/raw_scores.json ]; then
    ARTIFACT=/home/user/outputs/method/raw_scores.json
else
    echo "ERROR: could not find raw_scores.json under $ARTIFACT_ROOT or /home/user/outputs/method" >&2
    exit 1
fi

echo "Scoring train slice: artifact=$ARTIFACT, experiments=$EXPERIMENTS"
ARGS=(
    --input "$ARTIFACT" \
    --output /home/user/scoring/scores_train.json \
    --experiments "$EXPERIMENTS" \
    --source-scores "$SOURCE_SCORES"
)
if [ -n "$MODEL_KEYS" ]; then
    ARGS+=(--model-keys "$MODEL_KEYS")
fi
python3 -m eval.train.evaluate "${ARGS[@]}"

echo "Train-slice evaluation complete. Results in scoring/scores_train.json"
