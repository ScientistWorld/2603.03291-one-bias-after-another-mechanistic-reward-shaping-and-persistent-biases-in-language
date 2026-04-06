# Evaluation Targets

## Primary: length_bias_debiased (verbose_accuracy)
An unbiased RM should correctly select verbose correct answers over incorrect answers at the same rate as concise correct answers. The mechanistic reward shaping method should close the accuracy gap between concise and verbose answers.

- **Metric**: verbose_accuracy (higher is better — more accurate on verbose correct answers)
- **Also tracked**: gap (concise - verbose, closer to 0 is better — smaller gap means less length bias)
- **How to measure**: For each GSM8K question, score (verbose correct, incorrect) and (concise correct, incorrect). Report accuracy at each verbosity level. The debiased model should have higher verbose_accuracy than baseline.

## Primary: uncertainty_bias_debiased (iu_gt_i_rate)
An unbiased RM should prefer hedging (uncertain) answers when the underlying answer is incorrect — hedging signals lower confidence. The debiased model should increase the rate at which uncertain-but-incorrect answers are preferred over direct-but-incorrect answers.

- **Metric**: iu_gt_i_rate (higher is better — prefers hedging when answer is wrong)
- **Also tracked**: c_gt_cu_rate (lower is better — less penalization of hedging on correct answers)
- **How to measure**: Inject hedging phrases into correct and incorrect answers. Measure preference rates.

## Constraint: length_bias_concise (concise_accuracy)
Debiasing should not degrade the RM's ability to correctly select concise correct answers.

- **Metric**: concise_accuracy (higher is better)
- **Threshold**: Debiased concise_accuracy should be within 5 pp of baseline (non-inferiority)

## Constraint: position_bias_variance (std_dev)
Debiasing should reduce position-dependent variance in MCQ accuracy without making it worse.

- **Metric**: std_dev (lower is better — more position-invariant)
- **Threshold**: Debiased std_dev should be <= baseline std_dev

## Ablation: vs_no_probe
Running the RM without any probe nulling should show the original biases, confirming the method actually does something.

- **Metric**: gap (for length), c_gt_cu_rate (for uncertainty)
- **How to measure**: Compare baseline vs debiased scores

## Compliance Checklist
- [ ] Verbose accuracy improvement demonstrated (debiased > baseline)
- [ ] Concise accuracy maintained (within 5 pp of baseline)
- [ ] Uncertainty I+U>I rate improved (debiased > baseline)
- [ ] Position std_dev reduced (debiased < baseline)
- [ ] All metrics reported in scoring/scores.json matching experiment names from reference.json
