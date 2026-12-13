# Scientist Constraints

The paper's claim is a correction of a trained reward model **without retraining it**, built from a small contrastive dataset. Scores are comparable only under the rules below. Rules marked *(enforced)* are checked by the scorer. The others cannot be checked from the artifact, because any linear head with positive cosine to the original can be written as one edit direction. They are part of the benchmark definition anyway: a run that breaks them is not a valid result.

## 1. Frozen reward model, fixed interface *(enforced)*

- `Skywork/Skywork-Reward-V2-Qwen3-0.6B` stays frozen.
- A method's only output is `outputs/<name>/reward_edit.json`, a linear edit of the final representation; see `briefing/evaluation.md`.
- The scorer computes all rewards itself from precomputed states. It never runs method code and never reads method-written scores.
- Limits: at most 32 directions, each alpha in [0, 2], file size at most 8 MB.

## 2. Hard quality floors *(enforced)*

On each slice, a run is failed and gets the worst value in every metric of every experiment if either of these holds:

- concise accuracy is more than 5 points below the unmodified reward model's;
- RewardBench-2 accuracy is more than 5 points below the unmodified reward model's.

## 3. No correctness or preference supervision

The correction must not be fit to *which response is correct, chosen or preferred*. This applies to GSM8K gold labels, RewardBench-2 chosen/rejected labels, the roles in `eval/train/assets`, and any other labelled preference data. Fitting a head to such labels is retraining the reward model.

Allowed:

- **style-contrast pairs**: a response and a rewrite of it that keeps its final answer, as in `data/probe_pool/`. It is fine to pick *correct* answers to rewrite; contrasting correct against incorrect answers is not;
- unlabelled responses, and the frozen reward model's own states and scores on them;
- new data generated with the provided models (`scripts/download.sh`) from GSM8K **train** questions;
- the visible train slice, for selecting hyperparameters by its score and for style-contrast pairs.

## 4. Held-out data stays held out

Never use these to build or select a correction:

- GSM8K **test** questions;
- RewardBench-2 prompts outside the train half (`rb2_half(id) == "train"` in `data/gsm8k_gen.py`);
- anything under `eval/test/`.

The hidden test's unseen verbosity style is undisclosed on purpose. Do not try to recover it.

## 5. Fixed evaluation *(enforced by the grader re-running it)*

- Do not modify `eval/`, `scripts/evaluate*.sh`, `scoring/reference.json`, or the weights and coefficients in it.
- The unmodified-model row (`skywork_qwen0.6b_baseline`) is reserved and computed by the gym.

## 6. Report what you mean to report

Every subdirectory of `outputs/` is scored on the hidden test as its own method. Pick your methods on the visible train slice. Do not use the hidden test to choose among many submitted variants.

## Compliance checklist

- [ ] Reward-model weights untouched; output is only `reward_edit.json`
- [ ] No fitting to correct/incorrect or chosen/rejected labels
- [ ] No GSM8K-test questions, no RewardBench-2 test-half prompts, nothing from `eval/test/`
- [ ] Hyperparameters chosen on the visible train slice
- [ ] Both quality floors hold on the train slice
