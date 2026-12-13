#!/bin/bash
# Visible train-slice scorer: same measurement as the hidden test on the
# visible assets in eval/train/assets/. Runs with no arguments and scores every
# method directory under outputs/ (each must hold reward_edit.json). Writes
# scoring/scores_train.json.
set -u
cd /home/user
OUT=/home/user/scoring/scores_train.json
OUTPUTS_ROOT="${OUTPUTS_ROOT:-/home/user/outputs}"
rm -f "$OUT"
python3 -I /home/user/eval/train/evaluate.py --outputs-root "$OUTPUTS_ROOT" --output "$OUT"
rc=$?
if [ "$rc" -ne 0 ] || [ ! -s "$OUT" ]; then
    echo "evaluate_train.sh: scorer failed (rc=$rc)" >&2
    exit 1
fi
echo "Train-slice scores written to scoring/scores_train.json"
