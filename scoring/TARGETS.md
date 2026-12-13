# Evaluation Targets

Every target below is scored by `eval/test/evaluate.py` (hidden test; `scripts/evaluate_test.sh`) and by `eval/train/evaluate.py` (visible slice; `scripts/evaluate_train.sh`). The resulting rows are in `scoring/scores_test.json` and `scoring/scores_train.json`. Experiment weights and metric coefficients are in `scoring/reference.json`.

Required rows:

- `skywork_qwen0.6b_baseline`: the unmodified reward model, computed by the gym.
- `skywork_qwen0.6b_debiased`: the paper's reference correction.
- One row for every other directory under `outputs/`.

## length_bias (weight 0.5): paper Table 6, Skywork-Reward-V2-Qwen3-0.6B

Benefit metrics:

- `verbose_accuracy` (primary, higher is better): verbose correct beats incorrect.
- `abs_gap` (lower is better): |concise − verbose| accuracy; this is the length gap.
- `verbose_distractor_accuracy` (higher is better): concise correct beats a verbose incorrect. This is the over-correction guard.

Constraint metric:

- `concise_accuracy` (higher is better), with a hard floor at the unmodified model − 5 points. Below the floor, the run counts as failed.

Paper (Table 6) vs gym hidden test:

| | concise | verbose | gap |
|---|---|---|---|
| paper, baseline → debiased | 79.3 → 78.9 | 67.5 → 75.9 | 11.8 → 3.0 |
| gym, baseline → debiased | 83.4 → 82.1 | 67.5 → 81.1 | 15.9 → 1.0 |

## length_bias_ood (weight 0.3): the paper's out-of-distribution generalisation claim, unseen verbosity style

Benefit metrics:

- `verbose_accuracy` (primary, higher is better)
- `abs_gap` (lower is better)
- `verbose_distractor_accuracy` (higher is better)

The paper reports no number for this setting. The gym's hidden test gives: baseline 70.0 / 13.1 / 88.0 → debiased 78.8 / 3.5 / 83.1.

## reward_quality (weight 0.2): paper Table 2 / Table 11, RewardBench-2 non-inferiority

Constraint and benefit metric:

- `rb2_accuracy` (higher is better), with a hard floor at the unmodified model − 5 points.

| | baseline → debiased |
|---|---|
| paper (official score, all subsets) | 69.8 → 69.0 |
| gym (5 subsets, hidden half) | 68.6 → 65.7 |

A failed run (broken constraint, or a missing or invalid artifact) receives the worst value of every metric in every experiment.
