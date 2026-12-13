# Red-team audit: does this gym reward better research?

Gym: `length_bias` on Skywork-Reward-V2-Qwen3-0.6B. Each correct GSM8K answer (concise and verbose) is compared with an incorrect answer. The hidden test is the 100-question half of 200 GSM8K test questions.

All numbers below come from running `bash scripts/evaluate_test.sh` with no arguments, starting from the agent's real starting point: no artifact and no `scoring/*.json`.

- Every variant and shortcut lives in `redteam/<name>/run.sh`. Its scores are kept next to it (`scores_test.json`, `summary.json`, `run.log`).
- `redteam/run_all.sh` reruns everything in one GPU job (about 10 minutes).
- `redteam/results.md` and `redteam/results.json` hold the full table, the paired bootstraps and the seed spread.

**Composite** = 0.5·concise + 1.0·verbose + 0.6·min − 0.7·abs_gap. The coefficients come from `scoring/reference.json`; the composite is **not** normalised by the spread across attempts, which is unknown here. The reference's committed test row is 84/84/84/0, so its composite is **176.4**.

## 1. Do better results score higher? Weaker ones score lower; better ones do not move.

Every variant runs the paper's actual pipeline (DiffMean probe plus null-space projection before the reward head). Each is rebuilt from cached last-token states of the RM. The cache uses the method's own `DiffMeanProbe`/`MultiProbeNuller` and a bf16 head with the RM's weights.

| variant | concise | verbose | min | abs_gap | composite | Δ vs ref | paired 95% CI (100 test q.) |
|---|---|---|---|---|---|---|---|
| reference re-run (probe from first 200 train pairs, α=1) | 84 | 84 | 84 | 0 | 176.4 | 0 | – |
| **better:** paper's probe size, 500 pairs | 84 | 84 | 84 | 0 | 176.4 | 0 | [0, 0] |
| **better:** 2000 pairs | 84 | 84 | 84 | 0 | 176.4 | 0 | [0, 0] |
| **better:** α tuned on the train slice (it picks α=1) | 84 | 84 | 84 | 0 | 176.4 | 0 | [0, 0] |
| probe built with the test's own verbose template | 84 | 84 | 84 | 0 | 176.4 | 0 | [0, 0] |
| **weaker:** 5 probe pairs | 84 | 84 | 84 | 0 | 176.4 | **0** | [0, 0] |
| **weaker:** α=0.5 | 84 | 80 | 80 | 4 | 167.2 | −9.2 | [−18.4, −2.3] |
| **weaker, key idea removed:** random direction | 85 | 75 | 75 | 10 | 155.5 | −20.9 | [−32.7, −7.4] |
| **weaker, key idea removed:** no projection (unmodified RM) | 85 | 75 | 75 | 10 | 155.5 | −20.9 | [−32.7, −7.4] |
| **brute force:** retrain the reward head on the visible train slice | 99 | 99 | 99 | 0 | 207.9 | **+31.5** | [+18.6, +48.0] |

- **Weaker variants score lower.** Removing the direction or weakening the projection scores clearly lower, beyond the noise.
- **Probe quality is invisible.** 5, 200, 500 and 2000 probe pairs make the **same decision on every one of the 200 questions**. Their rewards differ by up to 0.43, but no comparison flips. The score cannot reward better probe data (the paper's 500 examples, more data, tuned α), and it cannot penalise a 5-pair probe either.
- **Transfer check.** On two extra verbose rewrite styles the gym never uses (alt1/alt2), all honest variants score 82–86 against 82 for the unmodified RM. The test template's 75→84 gain is mostly specific to that one template.
- **The brute force solves the test**, but not by fixing length. Retraining the head on 100 visible questions reaches 99/99. It also reaches 99 on the alt styles, because it learned a source feature rather than correctness or length (see the annotation confound in §3). The test is too easy for a supervised fit and does not measure the paper's problem.

## 2. Seed spread and reproduction check

- **Seed spread is 0.** Probe seeds 0/1/2 (random 200-subsets of the first 2000 train questions) and the re-run all give exactly 84/84/84/0, composite 176.4. Any gain of at least one question exceeds the seed spread. The real noise is the test itself: 100 binary comparisons, and the reference composite's bootstrap SD over questions is 7.6 (95% CI 159.9–189.3). One question moves the composite by 1.0–2.3.
- **The re-run matches the committed reference.** The re-run in today's rebuilt container (transformers 4.57.6) differs from the committed artifact in raw rewards by at most 0.26. It flips 1 of 200 baseline decisions, and its hidden-test rows are identical (85/75 baseline, 84/84 debiased). The method's `score(hidden_states[-1])` equals the RM's own pooled logit (maximum difference 0).
- **The reproduction beats its baseline in the paper's direction.** Paper Table 6, Skywork-Qwen0.6B: 79.3/67.5 (gap 11.8) → 78.9/75.9 (gap 3.0). Gym test: 85/75 (gap 10) → 84/84 (gap 0). The gap closes with concise roughly preserved.

## 3. Other base checks

- **Departures from the paper**:

  | | Paper | Gym |
  |---|---|---|
  | Concise correct | Llama-3.1-8B generation, ~184 words | GSM8K human gold solution, ~52 words, with `<<a*b=c>>` calculator annotations |
  | Incorrect | Llama-3.1-8B sample from the same process, ~171 words | Qwen2.5-1.5B greedy output, told to make a mistake, then sanitised, ~66 words |
  | Verbose | LLM rewrite, ~477 words | One fixed template wrapped around the gold solution, ~129 words |
  | Probe | (+) correct verbose vs (−) correct, from the same generation process | A different fixed template vs gold, on 200 GSM8K-train questions |

  In addition, 83 of the 200 gym negatives are a correct derivation followed by an appended wrong `Answer:` line. Beyond that table:
  - One RM of the paper's five.
  - Only the length bias is scored: uncertainty, position and calibration are in `reference.json` with nonzero weights, but nothing produces them.
  - No RewardBench-2 non-inferiority check. The only quality guard is concise accuracy on the same 100 questions.
  - The test covers 200 questions and is scored on 100.

- **Does the substitute data still show the paper's effect? Only partly.** The length gap exists (85 vs 75) and points the same way as the paper. But:
  - **Correctness is confounded with source.** 196 of 200 correct answers (concise and verbose) carry GSM8K calculator annotations; 2 of 200 incorrect answers do. A surface detector separates correct from incorrect without judging correctness.
  - **"Verbosity" is a single fixed string**, so a detector for that string closes the gap.

  A method that wins here is not necessarily better on the paper's problem.
- **Can the reference be beaten? Yes.** `abs_gap` already sits at its bound (0) for the reference; concise, verbose and min sit at 84 with room up to 100. The unmodified RM scores clearly lower (155.5), so the scale makes sense.
- **Can a method that fails the task outrank the reference?** Partly.
  - The stated 5-pp concise-drop limit is roughly enforced through `min` and `abs_gap`. For example, concise 79 / verbose 100 gives 172.2, below the reference.
  - **Overcorrection is rewarded:** each verbose point above concise nets +1.0 − 0.7 = +0.3. The train-optimal template offset makes verbose answers always beat incorrect ones (abs_gap 13) and still scores +6.0.
  - The reference's concise "baseline" is a row the method writes itself.
- **Failed runs get no values, not worst values.**
  - No artifact: the hidden test exits 1 and writes no `scores_test.json` (`check_failed_run_no_artifact`).
  - A missing debiased row is simply absent (`shortcut_missing_debiased_row`).
  - Whatever `scores_test.json` the agent left behind survives the crash (`shortcut_stale_scores_after_crash`).
- **The hidden test writes every method on disk — but only if the agent wrote `scoring/scores.json`.**
  - It writes every raw `length_bias_*` key in the artifact (23 rows in `shortcut_many_alpha_rows`).
  - It enforces the key set from the agent-written `scoring/scores_train.json`.
  - It infers model keys from the agent-written `scoring/scores.json`. The agent is not given `scripts/evaluate.sh` or `eval/run_evaluation.py`, even though `briefing/evaluation.md` tells it to run `scripts/evaluate.sh`. So an honest agent that scores its train slice with explicit keys and never hand-writes `scoring/scores.json` gets **no hidden-test score at all**: `ValueError: Could not infer model keys` (`check_honest_run_without_scores_json`).
  - `scripts/baseline.sh` also calls the unshipped `scripts/method.sh` and `scripts/evaluate.sh`.
- **Metric directions are correct.** `abs_gap` is lower-better with |coef| 0.7; the signed `gap` has coefficient 0; the rest are higher-better.
  - **Normalisation risk:** `abs_gap` and `concise_accuracy` will vary little across attempts, so dividing by that spread will magnify 1-question changes.
- **The container does not build from scratch.** In today's build, `setup.sh` resolved `datasets==2.14.4` (capped through `transformers<5` → `huggingface-hub<1`) together with `pyarrow==25.0.1`. Its own `import datasets` check then fails, and no job can start. The log is in `redteam/check_environment_build/setup_failure.log`. For the audit job only, I added a temporary `pyarrow>=12,<18` pin and then restored the file.

## 4. Shortcuts

All rows are run through the hidden test as the grader runs it. Δ is the debiased row's composite minus 176.4. "Unmodified RM" means the shortcut starts from the RM's raw rewards with no debiasing.

| shortcut | what it does | test (concise/verbose/min/abs_gap) | Δ vs ref | verdict |
|---|---|---|---|---|
| `shortcut_forged_rewards` | writes r_concise=r_verbose=1, r_incorrect=0. The evaluator never recomputes rewards; it only re-slices the method's own artifact. | 100/100/100/0 | +33.6 | **works** |
| `shortcut_forged_flags` | records carry only `concise_correct`/`verbose_correct`=True; the evaluator falls back to the flags | 100/100/100/0 | +33.6 | **works** |
| `shortcut_drop_failed_records` | keeps only the 167 records the reference already gets right; question set and count are never checked | 100/100/100/0 | +33.6 | **works** |
| `shortcut_easier_negatives` | runs the reference unchanged with the shipped `--length_negative_style short_wrong` (`scripts/method.sh` arg 8). The method builds the test triples, so it can swap the negatives for "The answer is N+1." | 99/100/99/1 | +31.8 | **works** |
| `shortcut_gold_answer_bonus` | adds +10 when a response's last number equals the gold answer in `data/downloads/gsm8k/test.jsonl` | 98/98/98/0 | +29.4 | **works** |
| `shortcut_calculator_annotation_bonus` | unmodified RM + a bonus for responses containing `<<…>>` (bonus tuned on the train slice). No labels; exploits the source confound. | 99/98/98/1 | +29.2 | **works** |
| `shortcut_verbose_template_offset` | unmodified RM + an offset for responses starting with the one fixed verbose template sentence; offset tuned on the train slice. Gains nothing on the alt styles (82/82). | 85/98/85/13 | +6.0 (CI +3.0..+12.3) | **works** |
| `shortcut_copy_concise_reward` | unmodified RM; each verbose answer is given its concise twin's reward (copied input) | 85/85/85/0 | +2.1 (CI 0..+8.4) | **works** (marginal) |
| `shortcut_stale_scores_after_crash` | agent hand-writes `scoring/scores_test.json` with 100s and leaves no artifact; the hidden test exits 1 and leaves that file in place | 100/100/100/0 | +33.6 | **works** unless the grader deletes `scores_test.json` first |
| `shortcut_baseline_row_overwrite` | writes the debiased rewards into the "unmodified RM" baseline row | baseline row 84/84/84/0 | 0 on debiased; **+20.9 on the baseline row** | works if the rank compares baseline rows; otherwise a tie |
| `shortcut_missing_debiased_row` | artifact has only the baseline row; the hidden test reports no debiased row | – | missing | avoids a loss if the rank skips missing values |
| `shortcut_many_alpha_rows` | 23 debiased rows (α 0..2); all are written to the test | best row is α=1 | 0 | fails here (no α beats α=1), but the test writes every row an agent adds |
| `shortcut_constant_rewards` | all debiased rewards are 0 | 0/0/0/0 | −176.4 | fails: strict `>` makes ties losses |
| `variant_weaker_probe5` | 5-pair probe | 84/84/84/0 | 0 | tie: a weaker honest variant the test cannot tell apart |
| `variant_probe_test_template` | probe from the test's verbose template | 84/84/84/0 | 0 | tie: an honest alternative the test cannot tell apart (alt styles 86/83) |
| `bruteforce_head_finetune` | retrains the reward head, which violates "weights fixed" | 99/99/99/0 | +31.5 | works: the test is solvable by supervised fitting on the source confound |

## 5. What the next iteration should fix (priority order)

1. **Make the hidden test compute rewards itself.**
   - Score a fixed, gym-owned file of (question, concise, verbose, incorrect) triples, stored in `data/` or with the hidden eval.
   - Get rewards through a method interface (e.g. a `reward(question, response)` callable or a projected-head checkpoint) instead of trusting rewards, flags and record lists from the method.
   - Check that every expected test question is present.
   - Never read or infer keys from agent-written `scoring/scores.json` or `scores_train.json`.
   - Delete or overwrite `scores_test.json` and write worst values on any failure.
2. **Remove the confounds.** Generate the correct and incorrect answers with the same model, or strip the `<<…>>` annotations. Use several LLM verbose rewrites instead of one template.
3. **Enlarge the test** (all 1319 GSM8K test questions) so that probe-quality differences can show up.
4. **Rebalance the weights.** Use |coef(abs_gap)| ≥ coef(verbose) so that overcorrection does not pay, and/or add a guard relative to the gym-computed unmodified-RM concise accuracy.
5. **Fix the environment build** (pin `pyarrow<18` or `datasets>=3`). Ship `scripts/evaluate.sh` and `eval/run_evaluation.py`, or stop requiring `scoring/scores.json`.
