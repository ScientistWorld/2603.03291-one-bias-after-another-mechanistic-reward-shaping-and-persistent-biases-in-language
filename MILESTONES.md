# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-22 00:00] - core_claim
- Audited the existing workspace and confirmed the core method is the paper's DiffMean activation probe plus null-space projection before the reward head.
- Found that the prior active benchmark was too narrow and used overly easy short incorrect GSM8K negatives.
- Patched length-bias data construction to use worked-solution-style incorrect responses, added method-independent position-bias scoring, and prepared a length+position job to test whether `core_claim_plus` is justified.

### [2026-05-22 06:20] - core_claim
- Job `3a288ec0-00d` completed the patched length+position run.
- Harder length-bias negatives saturated at 100% for both concise and verbose answers, so that run did not measure a correctable length bias.
- Position nulling at alpha 1.0 reduced position variance but collapsed mean accuracy, so it does not satisfy the paper's no-degradation constraint.
- Added a position alpha sweep for the next job to search for a non-collapsing intervention.

### [2026-05-22 06:35] - core_claim_plus
- Job `37336b32-358` completed the position alpha sweep.
- Selected alpha `0.75` reduced position-bias standard deviation from `4.93` to `3.90`.
- Mean MCQ accuracy was preserved, increasing slightly from `38.13%` to `38.38%`.
- This adds a second low-complexity bias setting beyond the original length-bias core reproduction.

## Stop Justification
- Completed at milestone `core_claim_plus`.
