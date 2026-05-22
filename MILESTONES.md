# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-22 05:05] - none
- Read the paper and audited the existing partial implementation.
- Fixed dependency setup, method/eval script separation, and malformed length/uncertainty/position dataset logic.
- Prepared a GPU smoke job for the length-bias mechanistic reward shaping experiment.

### [2026-05-22 05:11] - none
- Audited the previous implementation and found evaluation honesty and split-leakage issues.
- Fixed the active length-bias evaluator to recompute metrics from raw reward records in `eval/`.
- Changed GSM8K usage to train examples for probe construction and held-out test examples for evaluation.
- Removed unsupported reward-head fallback behavior that could act as a surrogate.

### [2026-05-22 05:12] - none
- Fixed a scheduler portability failure by switching `container.def` from `nvcr.io/nvidia/cuda` to Docker Hub `nvidia/cuda`.

## Stop Justification
- Not stopped; next action is a submitted GPU test job.
