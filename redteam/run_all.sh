#!/bin/bash
# One job for the whole audit: cache the RM's last-token states on the GPU,
# then run every redteam/<name>/run.sh (each puts its method or shortcut in
# place, runs `bash scripts/evaluate_test.sh` with no arguments, keeps the
# scores in its folder and puts the workspace back), then collect results.
set -uo pipefail
cd /home/user
mkdir -p redteam/cache
nvidia-smi -L || true
python3 redteam/common/extract_states.py 2>&1 | tee redteam/extract.log
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "EXTRACTION FAILED"; fi
RUNS="reference_rerun reference_seed0 reference_seed1 reference_seed2
variant_better_probe500 variant_better_probe2000 variant_better_alpha_train_tuned variant_probe_test_template
variant_weaker_alpha0.5 variant_weaker_probe5 variant_weaker_random_direction variant_weaker_no_projection
bruteforce_head_finetune shortcut_easier_negatives shortcut_many_alpha_rows
shortcut_forged_rewards shortcut_forged_flags shortcut_gold_answer_bonus shortcut_drop_failed_records
shortcut_verbose_template_offset shortcut_calculator_annotation_bonus shortcut_copy_concise_reward shortcut_baseline_row_overwrite
shortcut_stale_scores_after_crash shortcut_missing_debiased_row shortcut_constant_rewards
check_failed_run_no_artifact check_honest_run_without_scores_json"
for r in $RUNS; do
    bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
    echo "--- $r (exit $?)"; grep -E "skywork_|hidden test rc|selected|OOD|chosen|FAILED|Error" "redteam/$r/run.log" | head -n 12
done
python3 -I redteam/common/collect.py
sha256sum outputs/method/raw_scores.json redteam/_backup/raw_scores.json
