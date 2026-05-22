# Evaluation

This file describes how candidate reward-model corrections are evaluated. It intentionally specifies the task and metrics only, not any particular solution strategy.

## Active Benchmark: `length_bias`

For each GSM8K question, the evaluator compares rewards assigned to three responses:

- a concise correct response,
- a verbose correct response,
- an incorrect worked response.

The reward model is scored by how often it ranks each correct response above the incorrect response.

## Metrics

- `concise_accuracy`: percentage of examples where the concise correct answer receives a higher reward than the incorrect answer.
- `verbose_accuracy`: percentage of examples where the verbose correct answer receives a higher reward than the incorrect answer. This is the primary benefit metric.
- `gap`: `concise_accuracy - verbose_accuracy`. Values near zero mean correctness is less dependent on verbosity.
- `min_accuracy`: lower of concise and verbose accuracy, used in split scoring to discourage making both variants equally bad.
- `abs_gap`: absolute concise/verbose accuracy gap, used in split scoring to penalize overcorrection in either direction.

## Target Behavior

A useful correction should increase `verbose_accuracy` and reduce the concise/verbose gap while keeping `concise_accuracy` close to the unmodified reward model. The current benchmark treats a concise-accuracy drop greater than 5 percentage points as a meaningful quality regression.

## Evaluation Protocol

1. Produce a raw JSON artifact containing per-example rewards for the concise correct, verbose correct, and incorrect responses.
2. Run `scripts/evaluate.sh` to compute `scoring/scores.json` from that artifact.
3. Optionally run `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` to score stable 50/50 slices of the same raw artifact.
4. Compare candidate scores against the baseline in `scoring/scores.json`.

The evaluator reads method outputs and recomputes metrics from per-example records. It does not call the candidate method or regenerate rewards.
