# Verification Report

## Initial Assessment

The workspace started this final pass at `core_claim_plus` with a valid active length-bias reproduction. The claimed milestone is justified by the 200-example GSM8K length-bias run plus independent train/test split scoring from the same raw method artifact. The public result improves verbose accuracy from 74.5% to 85.5%, reduces absolute concise/verbose gap from 13.0 to 1.5 points, and keeps concise accuracy within the documented 5 percentage-point constraint.

## Issues Found

- **Critical:** `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` defaulted to `skywork_qwen0.6b`, so a future scientist could run split scoring and silently get the paper-method key instead of their own method.
- **Minor:** The signed `gap` metric had a nonzero score coefficient. Because negative gaps mean overcorrection, this could reward overshooting rather than true verbosity invariance.
- **Minor:** Existing root metadata files (`README.md`, `manifest.json`, and `trajectory/` bookkeeping) are dirty in git status, but they are system/workflow artifacts outside the research gym files touched in this verification.

## Fixes Applied

- Changed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` to infer method keys from `scoring/scores.json` by default, while retaining an optional explicit override for standalone raw artifacts.
- Updated `scripts/run.sh` to rely on inferred method keys unless an override is supplied.
- Set the active `length_bias.gap` coefficient to `0.0` and left `abs_gap` as the scored invariance constraint, so future methods are not rewarded for overcorrection.
- Re-ran `bash scripts/evaluate_train.sh /home/user/outputs length_bias`, `bash scripts/evaluate_test.sh /home/user/outputs length_bias`, and `python3 validate.py --compare`; all checks passed, including the method-default check.
- Verified download URLs with live requests: Hugging Face model APIs/configs, GSM8K GitHub raw files, and the Berkeley MMLU archive all returned 200.
- Confirmed strict method-agnostic files (`briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`) describe the problem and evaluation without exposing the paper method.

## Final Judgment

The workspace is ready to serve as a research gym for the active length-bias benchmark. Improve-mode agents can use the reproduced method and artifacts; from-scratch agents can use the problem definition, data, and method-independent evaluators without seeing solution details.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: active scoring covers length bias only; uncertainty, position, and calibration remain paper-context reference entries rather than active reproduced targets.
