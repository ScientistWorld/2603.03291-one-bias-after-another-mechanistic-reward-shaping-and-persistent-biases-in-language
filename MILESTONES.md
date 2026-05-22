# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-22 06:35] - core_claim
- Audited the current code against the active score artifact.
- Found that the latest raw artifact came from a saturated diagnostic construction while `scoring/scores.json` came from the earlier accepted length-bias run.
- Added a non-saturated deterministic incorrect-answer construction and prepared a GPU revalidation job to regenerate the active length-bias artifact and score from current code.

## Stop Justification
- Not stopping; current turn submits a revalidation job for the active benchmark.
