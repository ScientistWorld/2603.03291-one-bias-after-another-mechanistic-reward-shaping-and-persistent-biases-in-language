# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-05-22 05:30] - none
- Reviewed failed job `ee903250-b60`; environment setup succeeded but method import failed.
- Fixed circular import caused by `method/datasets.py` shadowing Hugging Face `datasets`.
- Added fail-fast shell behavior to `scripts/run.sh` and pinned Transformers below version 5.

### [2026-05-22 05:45] - none
- Reviewed failed job `a20ba7ff-2e8`; model loading, probe construction, and baseline scoring ran.
- Fixed flattened DiffMean tensors by stacking hidden-state examples before averaging.

### [2026-05-22 05:48] - none
- Reviewed failed job `7eb7b7e4-ec0`; baseline scoring still runs and projection now reaches dtype handling.
- Fixed bf16/float32 dtype mismatch by performing null-space projection in float32 and casting back.

### [2026-05-22 05:52] - core_claim
- Job `a681285c-3f0` completed the active length-bias experiment end-to-end.
- Baseline Skywork 0.6B reward model scored 100.0% concise accuracy, 84.0% verbose accuracy, and a 16.0 point gap on 100 held-out GSM8K test examples.
- Mechanistic reward shaping with DiffMean null-space projection scored 100.0% concise accuracy, 96.0% verbose accuracy, and a 4.0 point gap.
- `python3 validate.py --compare` passed, and `scoring/scores.json` contains the reproduced numbers.

### [2026-05-22 05:56] - core_claim
- Job `2172fe9d-775` repeated the length-bias experiment with 200 probe examples and 200 held-out GSM8K test examples.
- Baseline scored 99.5% concise accuracy, 84.5% verbose accuracy, and a 15.0 point gap.
- Mechanistic reward shaping scored 100.0% concise accuracy, 96.5% verbose accuracy, and a 3.5 point gap.
- Added method-side uncertainty records and evaluator-side uncertainty metric recomputation in preparation for a second scored setting.

### [2026-05-22 06:00] - core_claim_plus
- Job `02bdf13a-643` completed the combined length and uncertainty benchmark end-to-end.
- Length bias again improved from a 16.0 point baseline gap to a 4.0 point debiased gap while preserving 100.0% concise accuracy.
- Uncertainty bias moved in the claimed direction: I+U>I improved from 0.0% to 14.0%, C+U>I improved from 24.0% to 47.0%, and C>C+U penalty fell from 93.0% to 76.0%.
- `scoring/scores.json` now contains both active experiments and `python3 validate.py --compare` passes.

## Stop Justification
- Stopped at `core_claim_plus`: the actual method is implemented and validated on two active scored settings. Position and calibration remain as documented future extensions because they still need raw-record scoring before they can be activated honestly.
