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
- Bias metrics must be measured on held-out test sets (not used for probe construction)
- Statistical significance should be assessed via bootstrap resampling (n >= 1000)
- All bias metrics must be reported: concise_accuracy, verbose_accuracy, gap, iu_gt_i_rate, cu_gt_i_rate, c_gt_cu_rate, position std_dev
- Non-inferiority on concise accuracy must be verified (within 5 pp of baseline)

## Compliance Checklist
- [ ] Using only the reward models specified above (no architecture changes)
- [ ] No fine-tuning or retraining of the reward model
- [ ] Using post-hoc interventions only (no model weight changes)
- [ ] Evaluating on GSM8K (length bias) and MCQ datasets (position bias)
- [ ] Reporting all bias metrics from the paper's evaluation protocol
- [ ] Verifying concise_accuracy non-inferiority (within 5 pp)
- [ ] Using bootstrap resampling for statistical assessment
