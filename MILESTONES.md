# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-22 06:35] - core_claim
- Audited the current code against the active score artifact.
- Found that the latest raw artifact came from a saturated diagnostic construction while `scoring/scores.json` came from the earlier accepted length-bias run.
- Added a non-saturated deterministic incorrect-answer construction and prepared a GPU revalidation job to regenerate the active length-bias artifact and score from current code.

### [2026-05-22 06:39] - core_claim
- Confirmed the method code still implements DiffMean probe construction and null-space projection rather than a surrogate.
- Kept the current milestone at `core_claim` pending a fresh current-code artifact and score from the submitted revalidation job.

### [2026-05-22 06:43] - method_runs
- Job `917ec3d1-b3c` ran the current method end-to-end and regenerated the active length score artifact.
- The medium-length `plausible_wrong` benchmark saturated at 100/100 for both baseline and debiased, so it does not demonstrate the core claim.
- Added a `perturbed_solution` negative construction and prepared a new revalidation job to recover a non-trivial length-bias benchmark.

### [2026-05-22 06:51] - method_runs
- Job `9e41dd32-9b0` showed that `perturbed_solution` also saturated at 100/100.
- Added a local Qwen2.5-1.5B-Instruct wrong-answer generator to more closely reproduce the paper's generated incorrect GSM8K responses.
- Prepared a new revalidation job using generated wrong worked answers.

## Stop Justification
- Not stopping; current turn submits a revalidation job for the active benchmark.
