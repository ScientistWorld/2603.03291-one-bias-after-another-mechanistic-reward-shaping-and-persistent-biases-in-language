# Scientist Constraints

## Fixed Reward Models

The active reproduction uses `Skywork/Skywork-Reward-V2-Qwen3-0.6B`. Future agents may also work with other reward models reported in `scoring/reference.json`, but scores are only comparable when the model identity is reported in the method key.

The pretrained reward-model weights must remain fixed. A scientist may apply post-hoc corrections to the model's inputs, intermediate signals, or scalar rewards, but may not update the reward model's parameters.

## Fixed Data and Labels

The active benchmark uses held-out GSM8K questions with:

- concise correct responses,
- verbose correct responses,
- generated incorrect worked responses.

Evaluation examples and labels must not be modified to improve scores. Additional data may be used to design a correction, but not to replace the held-out scoring set.

## Evaluation Protocol

- Report all active metrics from `scoring/TARGETS.md`.
- Use `scripts/evaluate.sh` for the public score contract.
- Use `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for visible and held-out split scoring when comparing variants.
- Preserve method keys in the form expected by the evaluator, such as `skywork_qwen0.6b_baseline` and `skywork_qwen0.6b_debiased`, or document any new method keys clearly.
- Treat a concise-accuracy drop greater than 5 percentage points as a quality regression unless a future target explicitly changes that threshold.

## Compliance Checklist

- [ ] Fixed pretrained reward model weights
- [ ] No reward-model fine-tuning or retraining
- [ ] Same held-out GSM8K evaluation records
- [ ] All active metrics reported from evaluator output
- [ ] Concise-answer quality constraint checked
