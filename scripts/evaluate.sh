#!/bin/bash
# Public evaluation entry point: scores every method under outputs/ on the
# visible train slice (scripts/evaluate_train.sh) and mirrors the result to
# scoring/scores.json. The hidden test (scripts/evaluate_test.sh) is run
# separately by the gym.
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
echo "Wrote scoring/scores.json (train slice)"
