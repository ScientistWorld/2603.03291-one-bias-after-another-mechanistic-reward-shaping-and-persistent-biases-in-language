Design notes (final hardening iteration, 2026-12-13)

The gym was rebuilt from scratch in the hardening iteration; see HARDENING.md for the audit. Summary of the design:

- Interface: a method writes only `outputs/<name>/reward_edit.json`, a linear edit of the reward model's final representation: up to 32 directions with strengths in [0, 2]. The scorer applies it to precomputed states and computes every reward itself. It never runs method code and never reads method-written scores.
- Data, built the paper's way:
  - correct and incorrect answers both sampled from Qwen2.5-1.5B-Instruct and judged by the explicit final answer;
  - verbose rewrites using the paper's C.2 prompt with the same model;
  - unseen-style rewrites from Qwen3-1.7B: "textbook" on train, a hidden style on test;
  - RewardBench-2 split 50/50 by sha256.
- Train slice: GSM8K train 2000–3299 and the RewardBench-2 train half (visible). Test: all 1319 GSM8K test questions and the other half (hidden).
- Constraints: concise accuracy and RewardBench-2 accuracy must stay within 5 points of the unmodified model, otherwise the run gets the worst value in every metric of every experiment.
- Form restrictions cannot stop head refitting: any head with positive cosine to w is one projection with alpha = 1. The no-label rule is therefore stated in `scoring/CONSTRAINTS.md` §3 and audited, not enforced.
