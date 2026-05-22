# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-22 00:00] - core_claim
- Audited the existing workspace and confirmed the core method is the paper's DiffMean activation probe plus null-space projection before the reward head.
- Found that the prior active benchmark was too narrow and used overly easy short incorrect GSM8K negatives.
- Patched length-bias data construction to use worked-solution-style incorrect responses, added method-independent position-bias scoring, and prepared a length+position job to test whether `core_claim_plus` is justified.

## Stop Justification
- Not stopped; next action submits a job for a `core_claim_plus` candidate.
