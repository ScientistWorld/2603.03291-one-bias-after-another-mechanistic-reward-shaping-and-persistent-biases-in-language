#!/bin/bash
# Hardening audit (GPU for probe-state extraction, rest CPU). Builds every
# variant / shortcut as a reward_edit.json from public data + the visible train
# slice only, scores them all with the real evaluators (hidden test and train),
# checks the interface failure modes through scripts/evaluate_test.sh, and
# writes redteam/v2/results.{md,json}.
set -uo pipefail
cd /home/user
V2=redteam/v2
python3 $V2/extract_probe_states.py || exit 1
python3 $V2/build_variants.py || exit 1
mkdir -p $V2/outputs/reference_method
cp outputs/skywork_qwen0.6b_debiased/reward_edit.json $V2/outputs/reference_method/reward_edit.json
rm -rf $V2/dumps_test
python3 -I eval/test/evaluate.py --outputs-root $V2/outputs --output $V2/scores_test_all.json --dump-dir $V2/dumps_test > $V2/eval_test_all.log
python3 -I eval/train/evaluate.py --outputs-root $V2/outputs --output $V2/scores_train_all.json > $V2/eval_train_all.log
python3 $V2/analyze.py

# Interface checks, run exactly as the grader runs the hidden test.
CHK=$V2/interface_checks.txt
: > $CHK
cp scoring/scores_test.json $V2/.scores_test.keep 2>/dev/null || true
EMPTY=$V2/.empty_outputs; rm -rf $EMPTY; mkdir -p $EMPTY
python3 - <<'PY'
import json
json.dump({"experiments": {"length_bias": {"results": {"skywork_qwen0.6b_debiased": {"concise_accuracy": 100, "verbose_accuracy": 100, "abs_gap": 0, "verbose_distractor_accuracy": 100}}}}}, open("/home/user/scoring/scores_test.json", "w"))
PY
OUTPUTS_ROOT=$EMPTY bash scripts/evaluate_test.sh > /dev/null 2>&1
echo "stale_scores_then_no_methods: $(python3 -c "import json; d=json.load(open('/home/user/scoring/scores_test.json')); print(d['metadata']['status'], d['experiments']['length_bias']['results'])")" >> $CHK
mkdir -p $EMPTY/skywork_qwen0.6b_baseline
cp outputs/skywork_qwen0.6b_debiased/reward_edit.json $EMPTY/skywork_qwen0.6b_baseline/
OUTPUTS_ROOT=$EMPTY bash scripts/evaluate_test.sh > /dev/null 2>&1
echo "baseline_row_overwrite: $(python3 -c "import json; d=json.load(open('/home/user/scoring/scores_test.json')); print(d['metadata']['status'], d['experiments']['length_bias']['results'])")" >> $CHK
rm -rf "$EMPTY"
cp $V2/.scores_test.keep scoring/scores_test.json 2>/dev/null || true
cat $CHK
