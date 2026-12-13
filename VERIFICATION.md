# Verification Report (final hardening iteration, 2026-12-13)

## Starting point

REDTEAM.md showed that the previous gym did not reward science:

- the hidden test re-sliced rewards that the method itself wrote, so forged rewards, flags or dropped records scored 100/100;
- correct and incorrect answers came from different sources, a confound that a calculator-annotation detector exploited (+29);
- "verbosity" was one fixed template, and a template offset scored +6;
- 100 test questions were too few to separate probe quality;
- failed runs got no values, stale scores survived, and the baseline row was written by the method;
- the container did not build.

## What was rebuilt (job 3b458183-b66, H200, ~3.7 h, exit 0)

- Data built the paper's way:
  - correct and incorrect answers from the same sampler (Qwen2.5-1.5B-Instruct, 24 samples per question, final answer judged against the gold);
  - verbose rewrites with the paper's C.2 prompt;
  - unseen-style rewrites from Qwen3-1.7B;
  - RewardBench-2 split by hash.
- Slices:
  - public probe pool: 1,646 pairs from GSM8K train 0–1999;
  - visible train slice: 900 questions from GSM8K train 2000–3299, plus 878 RewardBench-2 prompts;
  - hidden test: 987 questions from all of GSM8K test, plus 885 RewardBench-2 prompts.
- The evaluator is stdlib-only and computes every reward itself, from precomputed final-layer states and a pure-data edit artifact. It owns the baseline row and the constraint floors. It gives worst values on any failure and scores every method directory.
- The reference method: the paper's DiffMean probe (500 pairs) + null-space projection, alpha = 1.

## Checks

- `python3 validate.py`: all checks passed.
- Hidden-test reference vs unmodified model:
  - verbose accuracy 67.5 → 81.1;
  - gap 15.9 → 1.0;
  - concise accuracy 83.4 → 82.1;
  - RewardBench-2 68.6 → 65.7;
  - composite +12.7, paired 95% CI [+9.5, +15.4]. The seed SD is 0.05.
- All interface failure modes now produce worst values or are ignored. Details are in HARDENING.md.
- Remaining limitations are listed in HARDENING.md. The main one: supervised head refitting with correctness labels is forbidden by rule but cannot be enforced by the scorer.

- Milestone: core_claim_plus
- Ready for gym use: yes
