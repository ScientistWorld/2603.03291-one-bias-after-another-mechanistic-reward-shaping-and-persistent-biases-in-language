# Evaluation Targets

## length_bias

Tests whether a reward model can reduce verbosity-related reward errors while preserving its ability to identify concise correct answers.

Primary benefit metric:
- `verbose_accuracy`: higher is better.

Constraint metrics:
- `concise_accuracy`: debiasing should remain within 5 percentage points of the unmodified reward model.
- `min_accuracy`: the lower of concise and verbose accuracy should remain high, preventing trivial equalization.
- `gap`: `concise_accuracy - verbose_accuracy`; values close to zero are best because correctness should not depend on verbosity.
- `abs_gap`: absolute concise/verbose gap; lower is better and is the main invariance constraint.

Required scored methods:
- `skywork_qwen0.6b_baseline`
- `skywork_qwen0.6b_debiased`
