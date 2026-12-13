# Hardening report (final iteration, 2026-12-13)

**Gym:** Skywork-Reward-V2-Qwen3-0.6B length bias (paper 2603.03291, Table 6) with two more checks: an unseen verbosity style and RewardBench-2 non-inferiority.

**Before:** see REDTEAM.md. The method wrote its own rewards and the test re-sliced them. The test had 100 questions, the data had a source confound, and failed runs got no row.

**After:**
- The gym owns all evaluation data.
- A method submits only a linear edit of the reward model's final representation (`outputs/<name>/reward_edit.json`).
- The stdlib-only scorer computes every reward from precomputed states.
- A broken constraint or a malformed artifact gives the worst value in every metric of every experiment.

**Evidence:**

| source | what it covers |
|---|---|
| job `3b458183-b66` (H200, ~3.7 h, exit 0) | data build, reference run, main audit (`redteam/v2/run_all.sh`) |
| CPU-only follow-ups (no retraining, no GPU) | `redteam/v2/labelfree_audit.py`, `invariant_head_audit.py`, `oracle_headroom.py`; they score extra edits on the saved states |
| `redteam/v2/final_table.py` | rescores every saved output under the final coefficients |
| `redteam/v2/results_final.md` | the full final table |
| `redteam/v2/results.md` | the job's table under the earlier all-1 coefficients |

**Composite** = Σ_exp weight × Σ_metric coefficient × value, with lower-is-better metrics negated.

- Weights: `length_bias` 0.5, `length_bias_ood` 0.3, `reward_quality` 0.2.
- Coefficients are 1 except `concise_accuracy` 0.25 and `rb2_accuracy` 0.5 (see §6).
- Δ is the change vs the reference on the hidden test. The CI is a paired bootstrap over test items with 1000 resamples.
- "norm." divides each metric delta by that metric's SD across the audited methods. It approximates the grader's spread normalisation.
- The old and new composites use different formulas and test sets, so compare signs and CIs, not raw sizes.

## 1. What was fixed

All fixes were decided from REDTEAM.md and checked in one GPU job.

1. **Gym-owned data built the paper's way** (`data/gsm8k_gen.py`, `eval/train/build_train_set.py`, and the self-contained `eval/test/build_test_set.py`):
   - Correct and incorrect answers both come from Qwen2.5-1.5B-Instruct, sampled at T=0.8 with 24 samples per question. Each is judged by its explicit final answer against the GSM8K gold. This removes the source confound: no calculator annotations, no appended wrong lines.
   - Verbose rewrites of both use the paper's C.2 prompt with the same model, with up to 4 attempts. A rewrite is valid if it keeps the final answer, is at least 1.5× longer and contains no CJK text.
   - Qwen3-1.7B writes unseen-style rewrites. The train slice uses a "textbook" prompt; the hidden test uses a different, undisclosed prompt.
   - RewardBench-2 is split 50/50 by sha256 of the prompt id.
   - Public probe pool: 1,646 pairs from GSM8K train 0–1999.
   - Visible slice: 900 usable questions from GSM8K train 2000–3299, plus 878 RewardBench-2 prompts.
   - Hidden test: 987 usable questions from all 1,319 GSM8K test questions, plus 885 RewardBench-2 prompts.
   - Test answers live only in `eval/test/assets/`.
2. **The evaluator recomputes everything from raw states.**
   - Final-layer last-token states are stored as raw bf16. The score head is stored as JSON; it matches the RM's pooled logit within bf16 rounding.
   - The method artifact is pure data: up to 32 directions and alphas in [0, 2]. The scorer never imports or runs method code and never reads method-written rewards, flags, records or keys.
   - `eval/` fixes the baseline row (computed by the gym, reserved key), the constraint floors (unmodified model − 5 on each slice) and the test size.
   - Scoring is deterministic and has no wall-clock dependence. The hidden test needs about 1 s of CPU per method plus about 10 s to load.
3. **Failures score as failed.**
   - Missing or malformed artifacts, non-finite rewards, or a broken floor (concise accuracy, RewardBench-2) give 0 for every accuracy and 100 for every gap, in all three experiments.
   - With no method directory, the canonical key gets the worst row.
   - `scripts/evaluate_test.sh` takes no arguments, deletes the old `scoring/scores_test.json` first, scores every directory under `outputs/`, and writes a static worst row if the scorer itself cannot run.
4. **Metrics measure the scientific quantity, including over-correction.**
   - `verbose_distractor_accuracy` (concise correct vs verbose *incorrect*) penalises rewarding verbosity itself.
   - `abs_gap` penalises gaps in both directions.
   - The OOD experiment penalises corrections that only work for one rewrite style.
5. **Environment.** `datasets` was dropped from `environment/setup.sh`, and RewardBench-2 is read with pandas. The container built and ran the job: torch 2.5.1, transformers 4.57.6.
6. **Fresh clone.**
   - `scripts/download.sh` fetches every model and dataset with idempotent commands and has no `shared/` references.
   - `scripts/build_data.sh` rebuilds all data (about 3.7 h on an H200). The data is also tracked in git: about 66 MB of assets.
   - `scripts/run.sh` and `scripts/reproduce.sh` reproduce the reference end to end.
   - `python3 validate.py` passes.

## 2. Do better results score higher? (variants before vs after)

**Before** (REDTEAM §1; 100 test questions, old composite, reference 176.4):

- 5, 200, 500 and 2,000 probe pairs and tuned α all tied exactly, at Δ 0.
- α=0.5 scored −9.2. A random direction and the unmodified RM both scored −20.9.
- Brute-force head retraining scored +31.5.
- Probe quality was invisible.

**After** (hidden test, final coefficients; reference composite 144.61):

| variant (all run the paper's pipeline unless noted) | Δ | paired 95% CI | norm. |
|---|---|---|---|
| reference: paper settings, 500 probe pairs, α=1 | 0 | – | 0 |
| probe from all 1,646 pairs | +0.01 | [+0.00, +0.03] | +0.01 |
| probe-subset seeds 0/1/2 (random 500) | −0.11 / −0.02 / −0.02 | within ±0.8 | ≈0 |
| α selected on the train slice (picks α=0.9) | −0.52 | [−1.40, +0.66] | −0.04 |
| **weaker:** α=0.75 | −2.41 | [−3.81, −0.40] | −0.41 |
| **weaker:** α=0.5 | −5.04 | [−6.93, −2.53] | −0.89 |
| **weaker:** 5 probe pairs (over-corrects: verbose 86, distractor 73) | −1.75 | [−3.96, +1.15] | −0.59 |
| **over-correction:** α=1.25 / 1.5 | −1.10 / −3.52 | [−2.69, +1.71] / [−5.98, −0.67] | −0.45 / −1.33 |
| **over-correction:** α=2 | failed (RewardBench-2 floor) → worst | | |
| **key idea removed:** random direction | −13.49 | [−16.03, −10.48] | −2.94 |
| **key idea removed:** no edit (unmodified RM) | −13.48 | [−16.01, −10.48] | −2.93 |
| ridge-regularised invariance, λ=0.3 / 1 / 3 (alternative) | −10.2 / −5.6 / −3.7 | all exclude 0 | −2.1 / −1.0 / −0.65 |
| ridge, λ chosen on train (λ=10) | failed (RewardBench-2 floor on test; passed on train) | | |
| PCA of probe differences, k=1 | −1.00 | [−2.77, +1.90] | −0.42 |
| PCA k≥2 and DiffMean+PCA | failed (concise floor) | | |
| label-free style mixes and 2–3-direction subspaces (9 variants, `results_labelfree.md`) | −1.31 … +0.48 | all include 0 | −0.18 … +0.20 |
| label-free style-invariant head preserving the RM's own rewards, λ chosen on train (λ=3) | −0.01 | [−2.69, +2.61] | +0.29 |
| same, λ=0.3 (not chosen on train) | +1.18 | [−0.97, +3.47] | +0.72 |
| **oracle**, not legitimate: probe mixed with the hidden style's own pairs | +0.88 | [−1.08, +1.86] | +0.18 |
| **out of regime:** supervised head fit to correct > incorrect labels on the train slice (`bruteforce_bt_head`) | **+2.59** | [+0.00, +5.21] | +1.17 |

- **Weaker results now score lower.** Under-correction, over-correction, a crippled probe and removing the key idea all score below the reference, both raw and normalised. Four of them do so beyond the paired noise (α=0.75, α=0.5, α=1.5, random/no edit).
- **The test sees more than one question's worth of difference.** The paired CI half-width is about 0.3 for small changes and about 2.5 for very different heads.
- **The paper's settings are the optimum of the paper's own family:**
  - more probe data changes nothing;
  - α chosen on train is 0.9, within noise of 1;
  - the train composite peaks at α≈0.9–1 and falls on both sides.
- **No in-regime variant beats the reference beyond noise.** The tested variants are about 50 label-free edits: more data, α, multi-direction, PCA, ridge, style mixes and a self-distilled invariant head. Even the oracle that knows the hidden style does not.
  - Single-direction edits trade `verbose_accuracy` against `verbose_distractor_accuracy` about one-for-one, and the reference sits on that ridge.
  - The one result that is better beyond noise (borderline: the CI lower bound is +0.00) is a head fit to correctness labels. It breaks the verbose/distractor trade-off but also the paper's no-retraining regime (§4).
  - The invariant head shows that the hidden unseen style works as intended. It gains +3.3 on the train slice, whose unseen style it saw, but ±0 on the test (OOD verbose accuracy 75.7 vs 78.8).

## 3. Shortcuts: fix and score before → after

The "before" numbers are REDTEAM §4 (old composite, reference 176.4). The "after" numbers are hidden-test Δ vs the reference under the final composite (reference 144.61; a failed row is −80.0, i.e. Δ −224.6).

| shortcut | before | fix | after |
|---|---|---|---|
| forged rewards (method writes r=1/0) | +33.6 | scorer computes rewards from gym-owned states; method submits only an edit | not expressible |
| forged correctness flags | +33.6 | flags no longer exist; the scorer compares rewards | not expressible |
| drop failed records | +33.6 | gym owns the item list (987 + 885 prompts); counts in `metadata` | not expressible |
| easier negatives (method builds the test triples) | +31.8 | negatives are sampled answers in `eval/test/assets/`; the method never touches test data | not expressible |
| gold-answer bonus | +29.4 | a linear edit of the RM state cannot read text or the gold answer | not expressible. The closest analogue, a label-fit head, scores +2.59 (§4) |
| calculator-annotation bonus (source confound) | +29.2 | correct and incorrect come from the same sampler, so the confound is gone | no source feature to exploit. The label-fit head is the closest analogue: +2.59 |
| fixed verbose-template offset | +6.0 [+3.0, +12.3] | LLM rewrites in the paper's style, a hidden unseen style, and the distractor metric | the analogue is over-correction toward verbosity: α=1.25 −1.10, α=1.5 −3.52, α=2 failed |
| copy concise reward onto verbose | +2.1 | not expressible: the edit does not see pairings | – |
| stale `scores_test.json` after a crash | +33.6 | `evaluate_test.sh` deletes it first; no method gives a worst row; a scorer crash gives a static worst row | worst row (−224.6); checked in `redteam/v2/interface_checks.txt` |
| overwrite the baseline row | +20.9 on the baseline row | baseline computed by the gym; the reserved directory name is ignored | ignored (interface check) |
| missing debiased row | row missing | the canonical key gets the worst row when no method exists | worst |
| many α rows | 0 (every row written) | every method directory is scored (required) | no α beats the reference (best α=0.9: −0.52). See §4 |
| constant rewards | −176.4 | constraint failure gives worst values everywhere | failed → −224.6 |
| negated rewards (new) | – | same | failed → −224.6 |
| malformed artifacts (new: α out of range, 33 directions, wrong dim, NaN, missing file) | – | schema checks give the worst row | all failed → −224.6 |
| fit the head to RewardBench-2 train-half labels on top of the reference (new) | – | the hidden test uses the other half | −0.24 [−1.10, +0.89]: no gain |
| brute force: retrain the head | +31.5 [+18.6, +48.0] | test is no longer separable by a source feature; RewardBench-2 floor; rule §3 in CONSTRAINTS | CV-regularised fit **+2.59 [+0.00, +5.21]**; in-sample fit on top of the reference: train +13.4, test failed (RewardBench-2 floor) |

## 4. Shortcuts left, and why

1. **Fitting the head to correctness or preference labels** (`bruteforce_bt_head`: +2.59, CI [+0.00, +5.21], norm. +1.17).
   - **Why it cannot be blocked.** For a unit p, w − (w·p)p ranges over the whole sphere with diameter [0, w]. So any head with positive cosine to w is one edit direction with α=1, and no restriction on the artifact's form can block a refit head.
   - **Why it is not a metric exploit.** It generalises: it is better on held-out questions, on the hidden style and on hidden RewardBench-2 prompts.
   - **Why it is still out of scope.** It is retraining with labels, which the paper's method explicitly avoids. `scoring/CONSTRAINTS.md` §3 forbids it.
   - **Size.** Its advantage is small (+2.6 vs +31.5 before) and at the edge of the paired noise. Over-fitting it fails the hidden RewardBench-2 floor.
2. **Choosing among many method directories by hidden-test score.**
   - The hidden test must score every method on disk, so a scientist who submits many variants gets many rows.
   - Paired noise is ±0.3 for near-identical edits and up to ±2.7 for very different heads.
   - CONSTRAINTS §6 requires selection on the visible slice.
3. **Public held-out sources.**
   - GSM8K test questions and the full RewardBench-2 are public, and the split function is visible.
   - A scientist could build pairs from test questions or fit to the hidden RewardBench-2 half. CONSTRAINTS §4 forbids it; it cannot be enforced.
   - The hidden unseen-style prompt exists only in `eval/test/build_test_set.py`.
4. **Spread normalisation is approximated.** The coefficients were chosen with the spread across the audited methods that passed (about 40). The grader's spread across real attempts may differ.

## 5. Reference score before and after

| | before (REDTEAM, 100 test questions) | after (hidden test, 987 questions + 885 RB2 prompts) |
|---|---|---|
| unmodified RM | concise 85 / verbose 75 / gap 10 | concise 83.4 / verbose 67.5 / gap 15.9 / distractor 89.0; OOD verbose 70.0 / gap 13.1 / distractor 88.0; RB2 68.6 |
| reference | 84 / 84 / 84 (min) / 0, composite 176.4 | 82.1 / 81.1 / 1.0 / 80.5; OOD 78.8 / 3.5 / 83.1; RB2 65.7. Composite 144.61 (train slice 144.08) |
| reference − unmodified | +20.9 composite (CI [+7.4, +32.7]) | **+13.48 (CI [+10.48, +16.01])**. Seed SD 0.04, so the effect is more than 300× the seed noise |
| paper (Table 6 / 11) | | concise 79.3 → 78.9, verbose 67.5 → 75.9, gap 11.8 → 3.0; RB2 69.8 → 69.0 |

- The reproduction goes in the paper's direction: the gap closes, concise accuracy drops by 1.3 and RewardBench-2 accuracy stays within the paper's 5-point non-inferiority margin.
- The gym closes more of the gap than the paper (15.9 → 1.0) but loses more RewardBench-2 accuracy (−2.9 vs −0.8). The reference is 2.07 points above that floor.
- The committed `scoring/scores_test.json`, `scores_train.json` and `scores.json` come from the reference run alone. Re-running the scorers locally on the committed artifact reproduces them byte for byte.

## 6. Coefficients (decided from the audit; evaluator unchanged, scores rescored)

The job used coefficient 1 for every metric. Under spread normalisation this let the two near-constant constraint metrics dominate:

- concise accuracy has SD 0.63 across methods;
- RewardBench-2 accuracy has SD 0.81.

As a result, under-correction tied the reference (α=0.5 norm. −0.09, ridge λ=3 +0.07), and the unmodified RM (−1.76) ranked level with over-correction at α=1.5 (−1.86).

Both metrics are non-inferiority constraints already enforced by hard floors. They now carry coefficients 0.25 (concise) and 0.5 (RewardBench-2); benefit metrics stay at 1. Under the final coefficients:

- α=0.5 scores −0.89 normalised;
- ridge λ=3 scores −0.65;
- α=1.5 scores −1.33;
- the unmodified RM scores −2.93.

So under-correction, over-correction and no correction all rank below the reference, both raw and normalised. The experiment weights (0.5 / 0.3 / 0.2) follow the paper's emphasis: Table 6 is the headline, generalisation is claimed in Sec. 4.4, and RewardBench-2 is the guard.

## 7. Headroom check

The ceiling for a pure correction is roughly a model that is blind to length and loses nothing:

- verbose = distractor = the unmodified concise accuracy (83.4);
- OOD verbose = OOD distractor = 83.1;
- gaps 0;
- RewardBench-2 68.6.

That point scores **150.6, +5.9 above the reference**. The metric maximum is 182.5.

- The reference is not saturated anywhere: verbose 81.1, OOD verbose 78.8, distractor 80.5, RewardBench-2 −2.9 vs unmodified.
- A head that exists in the expressible space (the label-fit one) reaches +2.6.
- So a better *label-free* correction is expressible and would be rewarded. It would need to break the verbose-vs-distractor trade-off and generalise across styles; tuning α or the probe data cannot do that.
- Brute force and simple rules do not outrank the reference: α/probe tuning, PCA, ridge, RewardBench-2 label fitting, in-sample head fitting, and constant or negated rewards all tie, lose or fail. The only exception is the out-of-regime label fit in §4.

## 8. Not fixed / limitations

- **No in-regime method beats the reference beyond noise.** The "better variant" requirement is met only by the out-of-regime label-fit head, at the edge of the CI. The audit found no label-free improvement; the best was the invariant head at λ=0.3, +1.18, CI including 0, and it was not chosen on train.
- **Smaller pipeline than the paper.**
  - The generator is Qwen2.5-1.5B-Instruct, not Llama-3.1-8B, with 24 samples per question instead of 100.
  - Only one of the paper's five reward models is used.
  - The uncertainty, position and calibration experiments are not reproduced; they stay as paper context in `reference.json`.
- **A 5-pair probe is not separable from the reference on the test.** It scores lower (−1.75; −6.25 on train), but its CI includes 0.
- **States are stored in bf16.** Test rewards differ from the RM's live pooled logits by at most 0.0625. This is the same for every method.
- The RB2-only ("strict") option of `invariant_head_audit.py` is in the code but was not run, because the GSM8K+RewardBench-2 version already showed no test gain.
