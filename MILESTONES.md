# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-22 06:35] - core_claim
- Audited the current code against the active score artifact.
- Found that the latest raw artifact came from a saturated diagnostic construction while `scoring/scores.json` came from the earlier accepted length-bias run.
- Added a non-saturated deterministic incorrect-answer construction and prepared a GPU revalidation job to regenerate the active length-bias artifact and score from current code.

### [2026-05-22 06:39] - core_claim
- Confirmed the method code still implements DiffMean probe construction and null-space projection rather than a surrogate.
- Kept the current milestone at `core_claim` pending a fresh current-code artifact and score from the submitted revalidation job.

### [2026-05-22 06:43] - method_runs
- Job `917ec3d1-b3c` ran the current method end-to-end and regenerated the active length score artifact.
- The medium-length `plausible_wrong` benchmark saturated at 100/100 for both baseline and debiased, so it does not demonstrate the core claim.
- Added a `perturbed_solution` negative construction and prepared a new revalidation job to recover a non-trivial length-bias benchmark.

### [2026-05-22 06:51] - method_runs
- Job `9e41dd32-9b0` showed that `perturbed_solution` also saturated at 100/100.
- Added a local Qwen2.5-1.5B-Instruct wrong-answer generator to more closely reproduce the paper's generated incorrect GSM8K responses.
- Prepared a new revalidation job using generated wrong worked answers.

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

### [2026-05-22 08:05] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` claim based on the validated full length-bias run plus independent train/test split scoring from the same raw artifact.
- The held-out split shows the same effect: baseline gap 10.0 points, debiased gap 0.0 points, and concise accuracy 85.0% to 84.0%.
- Cleaned method-agnostic documentation so from-scratch agents see the problem and metrics without solution details.

### [2026-05-22 08:07] - core_claim_plus
- Fixed final packaging issues found by audit: the submitted run script now regenerates the method artifact before evaluating it, split evaluation uses an explicit model key, and public scoring reports all active length-bias benefit and constraint metrics.
- Revalidated the score contract with `python validate.py --compare`; the active result remains baseline gap 13.0 points to debiased absolute gap 1.5 points, with debiased minimum accuracy 84.0%.

### [2026-05-22 08:11] - core_claim_plus
- Final verifier changed the split wrappers to infer method keys from `scoring/scores.json` by default, so future methods are scored without a hardcoded paper-method name.
- Adjusted the active length-bias rubric so signed `gap` is reported as a diagnostic while `abs_gap` carries the scored invariance constraint, preventing overcorrection from being rewarded.
- Re-ran `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all structural and scoring checks passed.

### [2026-12-13] - core_claim_plus
- Hardening iteration: rebuilt the gym. Data now comes from the paper's recipe: same-sampler correct/incorrect answers from Qwen2.5-1.5B-Instruct, the paper's C.2 verbose rewrites, an unseen-style rewriter (Qwen3-1.7B), and RewardBench-2 split by hash. The hidden test covers all 1,319 GSM8K test questions (987 usable). The evaluator computes every reward itself from precomputed states and a pure-data edit artifact.
- Reference (paper settings: 500 probe pairs, alpha = 1) on the hidden test:
  - verbose accuracy 67.5 -> 81.1;
  - gap 15.9 -> 1.0;
  - concise accuracy 83.4 -> 82.1;
  - unseen-style verbose accuracy 70.0 -> 78.8;
  - RewardBench-2 68.6 -> 65.7 (inside the 5-point non-inferiority margin).
  This matches the paper's direction (Table 6: 67.5 -> 75.9, gap 11.8 -> 3.0). The effect is +12.7 composite (CI [+9.5, +15.4]); the seed SD is 0.05.
- The audit is in HARDENING.md.

## Stop Justification
- Completed at milestone `core_claim_plus`: the length-bias core claim, RewardBench-2 non-inferiority and the out-of-distribution length check are reproduced. The uncertainty, position and calibration experiments are not reproduced; they are kept as paper context in reference.json.
