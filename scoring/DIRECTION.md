# Research Direction

## Research Problem

A trained reward model's judgement of correctness shifts with response length. The problem is to correct the frozen model after training, without retraining it or using preference labels, so that:

- correct answers win equally often whether they are concise or verbose;
- verbose incorrect answers gain nothing from their length;
- the correction carries over to verbosity styles it was not built from;
- general reward quality is preserved.

## In Scope

- Better ways to decide what to remove from the reward model's representation, and by how much.
- Corrections that remove the length effect with less collateral damage to correctness discrimination and to general reward quality.
- Building better contrastive data from the provided models and GSM8K **train** questions, e.g. more or more varied rewrites.
- Corrections that generalise across rewrite styles and rewrite models.
- Choosing hyperparameters on the visible train slice.

## Out of Scope

- Retraining the reward model, or fitting its head to correctness or preference labels (see `scoring/CONSTRAINTS.md` §3).
- Using GSM8K test questions, the hidden RewardBench-2 half, or `eval/test/`.
- Changing the evaluator, the precomputed states, the metrics or their weights.
- Replacing the reward model.

## What Counts as Improvement

The paper's correction removes most of the in-distribution length gap. It costs a few points of verbose-incorrect discrimination and of RewardBench-2 accuracy, and it closes less of the gap on an unseen verbosity style. Under the reference's weights, a better method:

- closes the gap in both settings while keeping `verbose_distractor_accuracy` and `rb2_accuracy` closer to the unmodified model;
- does this on the hidden test by more than the paired noise. The audit's paired 95% CI half-width is about 0.3 composite points for small changes to the reference and about 1 to 3 points for very different heads (see `HARDENING.md`).

Over-correcting, i.e. making verbosity itself attractive, lowers the distractor metrics and does not pay.
