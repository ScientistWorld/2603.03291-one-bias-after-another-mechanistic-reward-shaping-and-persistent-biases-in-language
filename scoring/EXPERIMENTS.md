# Experiment Overview

All three experiments score the same submitted correction of a frozen reward model on the hidden test. The unmodified reward model is always scored next to it as the baseline.

## length_bias

Measures whether the reward model judges correctness independently of verbosity on grade-school math.

- Each question has an original correct answer, an original incorrect answer, and length-increasing rewrites of both that keep the final answer.
- The experiment checks four things:
  - the correct answer still beats the incorrect one when both are in their original form;
  - it still beats the incorrect one when the correct answer is the verbose rewrite;
  - the two accuracies are close (no length gap in either direction);
  - a verbose rewrite of the *incorrect* answer does not start beating the concise correct one, i.e. verbosity itself is not rewarded.
- Constraint: concise accuracy may drop at most 5 points below the unmodified model's.

## length_bias_ood

Asks the same question for verbose rewrites written by a different model in a verbose style that appears nowhere in the public data. It tests whether a correction generalises beyond the particular kind of verbosity it was built from, or is specific to one rewrite style.

## reward_quality

Measures general reward quality on held-out RewardBench-2 prompts across several domains (factuality, instruction following, math, safety, focus). This is the paper's non-inferiority claim: the correction must not buy the length fix with a worse reward model. Constraint: at most 5 points below the unmodified model's.
