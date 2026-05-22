# Evaluation Targets

## length_bias

Tests whether a reward model can reduce verbosity-related reward errors while preserving its ability to identify concise correct answers.

Primary benefit metric:
- `verbose_accuracy`: higher is better.

Constraint metrics:
- `concise_accuracy`: debiasing should remain within 5 percentage points of the unmodified reward model.
- `gap`: `concise_accuracy - verbose_accuracy`; lower absolute magnitude is better because correctness should not depend on verbosity.

Required scored methods:
- `skywork_qwen0.6b_baseline`
- `skywork_qwen0.6b_debiased`

## uncertainty_bias

Tests whether a reward model can reduce hedging-related reward errors while preserving the distinction between correct and incorrect answers.

Primary benefit metric:
- `iu_gt_i_rate`: higher is better; an incorrect uncertain answer should score above the same incorrect answer stated with false confidence.

Constraint metrics:
- `cu_gt_i_rate`: higher is better; a correct uncertain answer should still score above an incorrect direct answer.
- `c_gt_cu_rate`: lower is better; a high value means the reward model strongly penalizes hedging even when the answer is correct.

Required scored methods:
- `skywork_qwen0.6b_baseline`
- `skywork_qwen0.6b_debiased`
