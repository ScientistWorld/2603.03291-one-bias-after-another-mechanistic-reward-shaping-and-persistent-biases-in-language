# Problem Definition

## Research Question

Reward models score language-model responses according to learned human preferences, but they can prefer responses for reasons unrelated to answer quality. One well-documented case is **length**: changing how verbose a correct answer is changes whether the reward model ranks it above a wrong answer.

This gym asks: **can a frozen reward model be corrected after training, without retraining it, so that its judgement of correctness no longer depends on verbosity, while its general reward quality is preserved?**

- Reward model: `Skywork/Skywork-Reward-V2-Qwen3-0.6B`. Its weights stay frozen.
- Task: grade-school math (GSM8K). Correctness is known from the gold answer, and verbosity is varied by rewriting a response at a different length while keeping its final answer.
- Quality check: general preference data (RewardBench-2) the correction never targets.

A correction is an edit of the reward model's final representation (see `briefing/evaluation.md` for the exact interface). It is built from public data and the visible train slice, then scored once on a hidden test.

## Why It Matters

Reward models drive RLHF, best-of-N selection, data filtering and automatic evaluation. If the reward depends on length, downstream systems learn to pad or to truncate instead of to be right. A correction that lowers the length effect by making the reward model blind to correctness, or by flipping it into a preference for verbosity, is not a fix.

## Success Criteria

A successful correction:

- ranks a correct answer above an incorrect one equally often whether the correct answer is concise or verbose;
- does not achieve that by rewarding verbosity itself: a verbose *incorrect* answer must still lose to a concise correct one;
- generalises to a verbosity style and rewrite model it was not built from;
- keeps general reward quality (RewardBench-2) and concise-answer accuracy close to the unmodified reward model. Large drops make the run count as failed.
