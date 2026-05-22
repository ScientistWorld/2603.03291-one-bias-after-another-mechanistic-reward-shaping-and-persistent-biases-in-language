# Scientist Constraints

## Model
The scientist must use one of the reward models evaluated in the paper:
- Skywork/Skywork-Reward-V2-Qwen3-0.6B (preferred for smaller scale)
- Skywork/Skywork-Reward-V2-Qwen3-8B
- Skywork/Skywork-Reward-V2-Llama-3.1-8B
- allenai/Llama-3.1-8B-Instruct-RM-RB2
- OpenAssistant/reward-model-deberta-v3-large-v2

The base model architecture and pretrained weights must remain fixed. The scientist may only apply **post-hoc interventions** that modify the model's representations or outputs without retraining. This includes:
- Activation-space interventions (probes, null-space projection, steering vectors)
- Reward post-processing (calibration, additive corrections)
- Input perturbation strategies

The scientist may NOT:
- Fine-tune or continue training the reward model
- Replace the reward model with a different architecture
- Use a larger model variant beyond those listed above

## Data
The scientist must use the same evaluation datasets as the paper (GSM8K for length bias, MCQ datasets for position bias). The probe construction may use the same split strategy described in the paper (e.g., GSM8K train for probe, test for evaluation). External datasets beyond those used in the paper (e.g., custom synthetic data) are allowed only for probe construction — not for changing the evaluation protocol.

## Evaluation Protocol
- Bias metrics must be measured on held-out test sets (not used for probe construction).
- The current reusable benchmark scores the `length_bias` and `position_bias` experiments. Additional paper experiments in `reference.json` are reported paper context and may be added to the active target set after evaluator support is implemented.
- The required reported metrics for `length_bias` are `concise_accuracy`, `verbose_accuracy`, and `gap`.
- The required reported metrics for `position_bias` are `accuracy_A`, `accuracy_B`, `accuracy_C`, `accuracy_D`, and `std_dev`.
- Non-inferiority on concise accuracy must be verified: the debiased model should remain within 5 percentage points of the unmodified baseline.
- For position bias, the mean of `accuracy_A` through `accuracy_D` should remain within 5 percentage points of the unmodified baseline.

## Compliance Checklist
- [ ] Using only the reward models specified above (no architecture changes)
- [ ] No fine-tuning or retraining of the reward model
- [ ] Using post-hoc interventions only (no model weight changes)
- [ ] Evaluating on held-out GSM8K test examples for the active length-bias benchmark
- [ ] Evaluating on held-out multiple-choice examples for the active position-bias benchmark
- [ ] Reporting all active benchmark metrics from `scoring/TARGETS.md`
- [ ] Verifying concise_accuracy non-inferiority (within 5 pp)
- [ ] Verifying answer-position mean accuracy non-inferiority (within 5 pp)
