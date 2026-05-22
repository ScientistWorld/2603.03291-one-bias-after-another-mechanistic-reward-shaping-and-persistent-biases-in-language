# Research Direction

## Research Problem

This gym is about improving reward models so their scores track response quality rather than superficial response attributes. The active target is verbosity sensitivity on math answers: a corrected reward model should continue to prefer correct answers while becoming less sensitive to whether the correct answer is concise or verbose.

## In Scope

Scientist agents may explore post-hoc reward-model correction methods that do not change the underlying pretrained reward-model weights. Acceptable work includes:

- designing better contrastive or validation data for the correction stage,
- changing how response-level signals are estimated from the fixed reward model,
- calibrating or transforming rewards after they are produced,
- combining multiple post-hoc correction signals,
- extending the same evaluation interface to additional bias types from `scoring/reference.json`.

## Out of Scope

The following changes would make scores incomparable:

- fine-tuning or retraining the reward model,
- replacing the reward model with a different architecture or larger model,
- using paid or external judge APIs at evaluation time,
- changing the held-out evaluation examples or labels,
- optimizing for agreement with the paper's published numbers rather than improving the scientific metrics.

## Expected Improvement

A strong contribution should improve the active verbosity benchmark without sacrificing the unmodified model's ability to rank concise correct answers above incorrect answers. Future extensions may activate additional experiments from `reference.json`, but they should only be added to `scores.json` after the evaluator and outputs are non-trivial and validated.
