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

## position_bias

Tests whether a reward model can reduce answer-position sensitivity in a multiple-choice setting while preserving average answer accuracy.

Primary benefit metric:
- `std_dev`: lower is better because answer accuracy should be less dependent on whether the correct answer appears in A, B, C, or D.

Constraint metrics:
- `accuracy_A`, `accuracy_B`, `accuracy_C`, and `accuracy_D`: debiasing should not collapse the mean accuracy across positions.

Required scored methods:
- `skywork_qwen0.6b_baseline`
- `skywork_qwen0.6b_debiased`
