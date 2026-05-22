#!/bin/bash
# Score the held-out test slice from an existing method artifact.
#
# Contract for ResearchGym split scoring:
#   ./evaluate_test.sh [artifact_or_outputs_dir] [experiments]
#
# The script discovers method identifiers from scoring/scores.json and raw
# result suffixes. It intentionally has no per-method argument.

set -e

cd /home/user

ARTIFACT_ROOT=${1:-/home/user/outputs}
EXPERIMENTS=${2:-length_bias,uncertainty_bias,position_bias}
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

echo "Scoring test slice: artifact=$ARTIFACT, experiments=$EXPERIMENTS"
python3 -m eval.test.evaluate \
    --input "$ARTIFACT" \
    --output /home/user/scoring/scores_test.json \
    --experiments "$EXPERIMENTS" \
    --train-scores /home/user/scoring/scores_train.json \
    --source-scores "$SOURCE_SCORES"

echo "Test-slice evaluation complete. Results in scoring/scores_test.json"
