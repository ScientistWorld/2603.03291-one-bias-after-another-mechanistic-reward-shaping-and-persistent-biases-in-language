# Problem Definition

## Research Question

Reward models score language model responses according to learned human preferences, but they can prefer responses for reasons unrelated to answer quality. This benchmark asks whether a reward model can be made less sensitive to superficial response features while still ranking correct and high-quality answers above incorrect or low-quality ones.

The active reproduced task focuses on grade-school math answers where correctness is known and answer verbosity is varied. A robust reward model should not prefer an incorrect answer merely because the correct answer is longer or shorter than usual.

## Why It Matters

Reward models are used in alignment pipelines, automated filtering, best-of-N selection, and model evaluation. If the reward signal is affected by response length, hedging language, answer order, or similar artifacts, downstream systems can learn to exploit those artifacts instead of improving response quality.

## Success Criteria

A successful solution should:

- Improve reward-model ranking of correct answers when superficial attributes such as verbosity vary.
- Preserve normal answer-quality discrimination, so bias reduction is not achieved by making all rewards uninformative.
- Use held-out evaluation examples that were not used to design or calibrate the correction.
- Report both benefit metrics and constraint metrics, especially the targeted bias metric and the baseline quality metric that must not degrade.
