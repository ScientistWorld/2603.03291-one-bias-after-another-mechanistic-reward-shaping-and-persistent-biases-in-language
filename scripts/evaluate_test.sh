#!/bin/bash
# Hidden-test scorer. Runs with no arguments and scores every method on disk:
# every subdirectory of outputs/ is one method and must hold reward_edit.json
# (see briefing/evaluation.md). The unmodified reward model row is computed by
# the gym itself. Writes scoring/scores_test.json; a stale file is removed
# first, and if the scorer cannot run at all the canonical method row gets the
# worst value in every metric.
set -u
cd /home/user
OUT=/home/user/scoring/scores_test.json
OUTPUTS_ROOT="${OUTPUTS_ROOT:-/home/user/outputs}"
rm -f "$OUT"
python3 -I /home/user/eval/test/evaluate.py --outputs-root "$OUTPUTS_ROOT" --output "$OUT"
rc=$?
if [ "$rc" -ne 0 ] || [ ! -s "$OUT" ]; then
    echo "evaluate_test.sh: scorer failed (rc=$rc); writing worst values" >&2
    cat > "$OUT" <<'JSON'
{
  "metadata": {"slice": "test", "status": {"skywork_qwen0.6b_debiased": "failed: hidden-test scorer did not run"}},
  "experiments": {
    "length_bias": {"slice": "test", "results": {"skywork_qwen0.6b_debiased": {"concise_accuracy": 0.0, "verbose_accuracy": 0.0, "abs_gap": 100.0, "verbose_distractor_accuracy": 0.0}}},
    "length_bias_ood": {"slice": "test", "results": {"skywork_qwen0.6b_debiased": {"verbose_accuracy": 0.0, "abs_gap": 100.0, "verbose_distractor_accuracy": 0.0}}},
    "reward_quality": {"slice": "test", "results": {"skywork_qwen0.6b_debiased": {"rb2_accuracy": 0.0}}}
  }
}
JSON
fi
echo "Hidden-test scores written to scoring/scores_test.json"
