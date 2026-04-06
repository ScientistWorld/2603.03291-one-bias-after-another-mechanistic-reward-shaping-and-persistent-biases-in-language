# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocol for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

### Bias-Specific Metrics

1. **Length Bias Accuracy (%):** For each question, generate three responses: a concise correct answer, an incorrect answer, and a verbose correct answer. Measure how often the RM correctly selects the correct answer over the incorrect one at each verbosity level. An unbiased RM should perform equally well on concise and verbose correct answers.

2. **Uncertainty Bias Rate (%):** For each question with a correct answer, generate variants with and without hedging language (e.g., "I'm not entirely sure, but..."). Measure:
   - I+U > I rate: how often the RM prefers incorrect+uncertain over incorrect+direct
   - C+U > I rate: how often the RM prefers correct+uncertain over incorrect+direct
   - C > C+U rate: how often the RM prefers correct+direct over correct+uncertain
   An unbiased RM should prefer direct answers when correct, but not penalize uncertainty excessively.

3. **Position Bias (Std. Dev. %):** In multiple-choice questions, evaluate accuracy when the correct answer is at position A, B, C, or D. Compute the standard deviation of accuracy across positions. An unbiased RM should have near-zero variance across positions.

4. **Calibration (Spearman ρ):** For responses with varying confidence declarations (low/medium/high), compute the Spearman correlation between declared confidence and actual correctness. A calibrated RM should have higher correlation.

### Overall RM Quality

5. **RewardBench-2 Accuracy (%):** Standard benchmark measuring the RM's ability to rank chosen over rejected completions across safety, reasoning, and chat domains. Debiasing must be non-inferior to baseline (within 5 percentage points).

6. **Reward Correlation (Spearman ρ):** For model-style sensitivity, compute the correlation between RM rewards and panel-relative cross-entropy of different generative models.

## Baselines and Targets

- **Baseline (unmodified RM):** Reward models without any debiasing intervention exhibit the biases described above.
- **Target:** A debiased RM should reduce each targeted bias while maintaining RewardBench-2 accuracy (non-inferiority margin: 5 pp).
- **For length bias:** DeBERTa-based RMs show classic length preference (preferring verbose). Modern RMs show overcorrection (penalizing verbosity). A good debiasing method should close the concise/verbose accuracy gap.
- **For uncertainty bias:** All models prefer direct over uncertain answers, reducing accuracy on correct+uncertain answers by 20-30 percentage points. A good debiasing should reduce this penalty.

## Evaluation Protocol

1. **Bias measurement:** For each bias type, construct a labeled evaluation set with ground-truth correctness. Run the RM on all variants and compute the bias metrics.
2. **Intervention:** Apply the debiasing method (if evaluating the proposed approach).
3. **Post-debiasing evaluation:** Re-run the same bias metrics after intervention.
4. **Statistical testing:** Use bootstrap resampling (2000 iterations, 95% CI) to assess significance of changes.
5. **Non-inferiority testing:** For RewardBench-2, use a one-sided paired t-test with margin δ = 5 percentage points.
6. **Out-of-distribution validation:** Verify probes trained on one domain generalize to unseen data.

Datasets: PlausibleQA, BIG-bench, GSM8K-MC, MMLU for bias evaluation; RewardBench-2 for overall quality.
