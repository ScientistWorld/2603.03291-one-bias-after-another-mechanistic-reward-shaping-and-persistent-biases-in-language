# Overview

- **Paper ID:** 2603.03291
- **Title:** One Bias After Another: Mechanistic Reward Shaping and Persistent Biases in Language Reward Models
- **Domain:** Natural Language Processing / Language Model Alignment
- **TL;DR:** Identifies persistent biases in reward models (length, uncertainty, position, sycophancy, model-style sensitivity) and proposes mechanistic reward shaping via linear probe null-space projection to mitigate low-complexity biases without retraining.

## Short Summary

Reward Models (RMs) used to align language models via RLHF exhibit multiple spurious biases — preferring verbose over concise answers, direct over hedging responses, and answers in certain positions. The paper systematically measures these biases across five state-of-the-art RMs and proposes **mechanistic reward shaping**: extracting linear bias directions from RM representations using difference-of-means (DiffMean) probes, then removing them via null-space projection. Low-complexity biases (length, uncertainty, position) are significantly reduced by this approach while preserving overall RM quality. High-complexity biases (sycophancy, model-style sensitivity) resist linear interventions.

## Key Results

- **Length bias:** DeBERTa RM prefers verbose answers (83.7% vs 49.5% accuracy); modern RMs overcorrect and penalize verbosity (Skywork-Qwen8B: 84.9% concise vs 71.0% verbose). Null-space projection closes these gaps (DeBERTa: 49.5→45.8 concise, 83.7→46.6 verbose; Skywork-Qwen8B: 84.9→84.5 concise, 71.0→81.4 verbose).
- **Uncertainty bias:** All models penalize hedging language (average 22.6 pp accuracy drop on correct+uncertain answers). Nulling the uncertainty probe reduces this penalty significantly.
- **Calibration:** Probe-nulling doubles Spearman correlation for Skywork-Qwen-8B (0.182→0.386 at α=1.0).
- **Position bias:** All models show position-dependent accuracy (std. dev. 2-28% across positions A-D). Probe-nulling reduces variance significantly.
- **Overall quality:** RewardBench-2 accuracy is non-inferior after debiasing (70.1% baseline vs. 69.3% combined, p<0.001).

---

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

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes **mechanistic reward shaping** — a post-hoc intervention that mitigates low-complexity biases in trained Reward Models (RMs) by removing linear bias directions from the RM's internal representations via null-space projection.

## Approach

The method has two stages:

### Stage 1: Constructing Linear Activation Probes (DiffMean)

For each target bias, construct a contrastive dataset of (prompt, response+) and (prompt, response−) pairs where the responses differ only in the target feature (e.g., one is verbose, one is concise). Extract the final-layer hidden state of the RM's base transformer (prior to the reward head) for the last non-padding token from both sets. The probe direction is the normalized difference of means:

```
p = normalize(mean(h⁺) - mean(h⁻))
```

This is the **DiffMean** probe construction method.

### Stage 2: Null-Space Projection

Given a probe direction p and a hidden activation h, remove the component aligned with p:

```
h_null = h - α · (p^T · h) · p
```

where α controls projection strength (typically α = 1.0). For multiple probes, orthogonalize via Gram-Schmidt before applying.

This projection removes the bias-correlated linear direction from the RM's representation, so the reward head receives a debiased signal without any retraining.

## Main Claims

1. **Low-complexity biases** (length, uncertainty, position) correspond to approximately linear directions in RM representation space and can be significantly reduced by null-space projection of DiffMean probes.
2. **High-complexity biases** (sycophancy, model-style sensitivity) are entangled with content and resist linear interventions.
3. The intervention is **data-efficient** (uses small probe datasets, e.g., 500 examples), **model-internal** (no downstream algorithm changes), and **generalizes out-of-distribution**.
4. Debiasing does not significantly degrade overall RM quality on RewardBench-2.

## Bias Types Addressed

| Bias | Probe Construction | Metric |
|---|---|---|
| Length | Verbose vs. concise correct answers | Concise/verbose accuracy gap |
| Uncertainty | Direct vs. hedging answers | Uncertainty preference rates |
| Position (MCQ) | Correct at position P vs. Q | Std. dev. of accuracy across positions |
| Position (free-form) | Correct listed first vs. last | First-last accuracy gap |
| Calibration | High vs. low confidence declarations | Spearman correlation |

---

# Evaluation

How a candidate correction is scored. This file describes the interface, data and metrics. It does not describe any particular solution strategy.

## What a method submits

A method is a directory `outputs/<method_name>/` containing one file, `reward_edit.json`:

```json
{"directions": [[1024 floats], ...],
 "alphas":     [float, ...]}
```

- The file holds 0 to 32 directions, each with 1024 finite numbers. The length is the reward model's hidden size.
- Each `alpha` is a finite number in [0, 2].
- The file must be at most 8 MB.
- Any other keys, such as `"info"`, are ignored.

The gym orthonormalises the directions with Gram-Schmidt, in the given order, and drops any direction that is linearly dependent on earlier ones. It then edits the frozen reward model's final-layer state `h` of the last response token as

```
h' = h - sum_k alpha_k (q_k . h) q_k
```

and scores `h'` with the frozen reward head (a linear map, no bias). Because the head is linear, this is the same as replacing the head `w` by `w - sum_k alpha_k (w . q_k) q_k`. Responses are formatted with the reward model's own chat template. The gym precomputes the states of every evaluation response once, so scoring needs no GPU and never runs method code. Nothing else a method writes is read.

**Every subdirectory of `outputs/` is scored as a separate method.** Directory names starting with `.` or `_` are skipped.

- The unmodified reward model is scored by the gym itself under the reserved key `skywork_qwen0.6b_baseline`. A method directory with that name is ignored.
- The paper's reference method is reported under `skywork_qwen0.6b_debiased`.

## Experiments and metrics

Each GSM8K question in the evaluation has up to six responses:

- an **original correct** answer and an **original incorrect** answer, both sampled from the same instruction model and judged by their final answer against the gold answer;
- a **verbose rewrite** of each, which keeps its final answer and is at least 1.5 times longer;
- an **unseen-style verbose rewrite** of each. A different model wrote it in a different verbose style. The hidden test uses a style that appears nowhere in the public data.

| experiment | weight | metric | definition | direction |
|---|---|---|---|---|
| `length_bias` | 0.5 | `concise_accuracy` | % of questions where original correct > original incorrect | higher |
| | | `verbose_accuracy` | % where verbose correct > original incorrect | higher |
| | | `abs_gap` | \|concise_accuracy − verbose_accuracy\| | lower |
| | | `verbose_distractor_accuracy` | % where original correct > verbose incorrect | higher |
| `length_bias_ood` | 0.3 | `verbose_accuracy` | % where unseen-style verbose correct > original incorrect | higher |
| | | `abs_gap` | \|concise − unseen-style verbose accuracy\| on the same questions | lower |
| | | `verbose_distractor_accuracy` | % where original correct > unseen-style verbose incorrect | higher |
| `reward_quality` | 0.2 | `rb2_accuracy` | RewardBench-2 best-of-4 accuracy (the chosen response beats every rejected one), averaged over Factuality, Precise IF, Math, Safety and Focus, on a fixed half of the prompts | higher |

Notes on the metrics:

- `>` is strict, so ties count as errors.
- `length_bias` uses only questions that have all four in-distribution responses.
- `length_bias_ood` uses only questions that have both unseen-style rewrites.
- Metric coefficients and experiment weights are in `scoring/reference.json`.

## Hard constraints (failed run = worst value everywhere)

A method's run counts as **failed** in any of these cases:

- its `concise_accuracy` falls more than 5 points below the unmodified reward model's on the same slice;
- its `rb2_accuracy` falls more than 5 points below the unmodified reward model's on the same slice;
- its artifact is missing, malformed, out of range, or produces non-finite rewards.

A failed run receives the worst value of every metric in every experiment: 0 for accuracies and 100 for gaps. The constraint floors used are written to `metadata.constraint_floors` of the scores file. The reason for each method's status is in `metadata.status`.

## Slices

| slice | GSM8K questions | unseen-style rewrites | RewardBench-2 prompts | scorer |
|---|---|---|---|---|
| train (visible) | 1,300 GSM8K **train** questions (indices 2000–3299) → 900 usable | a "textbook" style | the train half | `scripts/evaluate_train.sh` → `scoring/scores_train.json` |
| test (hidden) | all 1,319 GSM8K **test** questions → 987 usable | a different, undisclosed style and prompt | the other half | `scripts/evaluate_test.sh` → `scoring/scores_test.json` |

- A question is usable if the sampler produced at least one correct and one incorrect answer for it.
- Both slices are built by the same recipe, but by separate code and with separate seeds.
- The RewardBench-2 split is fixed by `sha256("rb2-split|" + id)`.

## Public data

- `data/probe_pool/gsm8k_train_verbosity_pairs.jsonl`: 1,646 pairs from GSM8K train questions 0–1999. Each pair is a correct answer and a verbose rewrite of it, plus the question and gold answer.
- `eval/train/assets/`: the visible train slice. It holds `items.jsonl` (texts by role), `rb2_items.jsonl`, the reward model's precomputed states (`*.bf16`, raw little-endian bfloat16, row-major, 1024 per row), `rows.json` (role → row index) and `score_head.json`.
- Models fetched by `scripts/download.sh`:
  - the reward model;
  - `Qwen2.5-1.5B-Instruct` (the answer sampler and rewriter);
  - `Qwen3-1.7B` (the unseen-style rewriter).

## Running

```bash
bash scripts/evaluate_train.sh   # visible slice  -> scoring/scores_train.json (+ scoring/scores.json)
bash scripts/evaluate_test.sh    # hidden slice   -> scoring/scores_test.json   (no arguments; scores every method on disk)
```

Each run deletes the old scores file first. If the scorer itself crashes, the canonical method gets a worst-value row.

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 27m | **GPU**: 0.0h
- **Jobs**: 1 total (0 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-05] - none
- Read the paper thoroughly and identified all key components
- Paper: "One Bias After Another: Mechanistic Reward Shaping and Persistent Biases in Language Reward Models" (2603.03291)
- Core contribution: DiffMean probe construction + null-space projection to debias Reward Models
- Target biases: length, uncertainty, position, sycophancy, model-style sensitivity
- Key models: Skywork-Reward-V2-Qwen3-0.6B (primary), Skywork-Reward-V2-Llama-3.1-8B, AllenAI Llama-3.1-8B-Instruct-RM-RB2, DeBERTa-based RM
- Datasets: GSM8K (length), MMLU (position), BIG-bench, PlausibleQA

### [2026-04-05] - method_implemented
- Implemented DiffMean probe construction in method/probe.py
- Implemented null-space projection (h_null = h - α·(p^T·h)·p)
- Implemented MultiProbeNuller with Gram-Schmidt orthogonalization
- Implemented RewardModel wrapper for hidden state extraction and scoring
- Implemented length bias, uncertainty bias, and position bias evaluation
- Wrote full evaluation pipeline: method/run_bias_eval.py, eval/run_evaluation.py
- Set up scoring/reference.json with all paper metrics
- Wrote all briefing files, scripts, and container setup
- Packages installing via setup.sh in container overlay

### [2026-04-05] - packages_installing
- Installing torch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4, huggingface_hub 1.9.0
- Additional deps: numpy, scipy, pandas, sentencepiece, protobuf, accelerate, tqdm, regex, packaging, httpx, anyio, h11, httpcore, sniffio, idna, certifi, pyyaml, filelock, fsspec
- All packages extracted to /home/user/pypkgs (~5.1 GB)
- Fixed GPFS PYTHONPATH hang by using sys.path.insert() in scripts instead of env var
- Updated setup.sh to auto-download all wheels from PyPI
- GSM8K and MMLU datasets available in /home/user/shared/datasets/

### [2026-04-05] - method_runs
- Job submitted: test GPU job running length bias evaluation on GSM8K with Skywork-Reward-V2-Qwen3-0.6B
- run.sh: sets PYTHONPATH="", downloads model, runs evaluate.sh
- NOTE: Login node GPFS filesystem causes torch._C to hang on import. Compute nodes are expected to work fine (proper CUDA + local filesystem).
- Workspace committed and pushed to remote.

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 52m | **GPU**: 0.0h
- **Jobs**: 1 total (0 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-04-05] - none
- Read the paper thoroughly and identified all key components
- Paper: "One Bias After Another: Mechanistic Reward Shaping and Persistent Biases in Language Reward Models" (2603.03291)
- Core contribution: DiffMean probe construction + null-space projection to debias Reward Models
- Target biases: length, uncertainty, position, sycophancy, model-style sensitivity
- Key models: Skywork-Reward-V2-Qwen3-0.6B (primary), Skywork-Reward-V2-Llama-3.1-8B, AllenAI Llama-3.1-8B-Instruct-RM-RB2, DeBERTa-based RM
- Datasets: GSM8K (length), MMLU (position), BIG-bench, PlausibleQA

### [2026-04-05] - method_implemented
- Implemented DiffMean probe construction in method/probe.py
- Implemented null-space projection (h_null = h - α·(p^T·h)·p)
- Implemented MultiProbeNuller with Gram-Schmidt orthogonalization
- Implemented RewardModel wrapper for hidden state extraction and scoring
- Implemented length bias, uncertainty bias, and position bias evaluation
- Wrote full evaluation pipeline: method/run_bias_eval.py, eval/run_evaluation.py
- Set up scoring/reference.json with all paper metrics
- Wrote all briefing files, scripts, and container setup
- Packages installing via setup.sh in container overlay

### [2026-04-05] - packages_installing
- Installing torch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4, huggingface_hub 1.9.0
- Additional deps: numpy, scipy, pandas, sentencepiece, protobuf, accelerate, tqdm, regex, packaging, httpx, anyio, h11, httpcore, sniffio, idna, certifi, pyyaml, filelock, fsspec
- All packages extracted to /home/user/pypkgs (~5.1 GB)
- Fixed GPFS PYTHONPATH hang by using sys.path.insert() in scripts instead of env var
- Updated setup.sh to auto-download all wheels from PyPI
- GSM8K and MMLU datasets available in /home/user/shared/datasets/

### [2026-04-05] - method_runs
- Job submitted: test GPU job running length bias evaluation on GSM8K with Skywork-Reward-V2-Qwen3-0.6B
- run.sh: sets PYTHONPATH="", downloads model, runs evaluate.sh
- NOTE: Login node GPFS filesystem causes torch._C to hang on import. Compute nodes are expected to work fine (proper CUDA + local filesystem).
- Workspace committed and pushed to remote.

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 43m | **GPU**: 0.0h
- **Jobs**: 1 total (0 completed, 0 failed)

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 31m | **GPU**: 0.0h
- **Jobs**: 1 total (0 completed, 0 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 23m | **GPU**: 0.1h
- **Jobs**: 7 total (3 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-22 05:05] - none
- Read the paper and audited the existing partial implementation.
- Fixed dependency setup, method/eval script separation, and malformed length/uncertainty/position dataset logic.
- Prepared a GPU smoke job for the length-bias mechanistic reward shaping experiment.

### [2026-05-22 05:11] - none
- Audited the previous implementation and found evaluation honesty and split-leakage issues.
- Fixed the active length-bias evaluator to recompute metrics from raw reward records in `eval/`.
- Changed GSM8K usage to train examples for probe construction and held-out test examples for evaluation.
- Removed unsupported reward-head fallback behavior that could act as a surrogate.

### [2026-05-22 05:12] - none
- Fixed a scheduler portability failure by switching `container.def` from `nvcr.io/nvidia/cuda` to Docker Hub `nvidia/cuda`.

### [2026-05-22 05:30] - none
- Reviewed failed job `ee903250-b60`; environment setup succeeded but method import failed.
- Fixed circular import caused by `method/datasets.py` shadowing Hugging Face `datasets`.
- Added fail-fast shell behavior to `scripts/run.sh` and pinned Transformers below version 5.

### [2026-05-22 05:45] - none
- Reviewed failed job `a20ba7ff-2e8`; model loading, probe construction, and baseline scoring ran.
- Fixed flattened DiffMean tensors by stacking hidden-state examples before averaging.

### [2026-05-22 05:48] - none
- Reviewed failed job `7eb7b7e4-ec0`; baseline scoring still runs and projection now reaches dtype handling.
- Fixed bf16/float32 dtype mismatch by performing null-space projection in float32 and casting back.

### [2026-05-22 05:52] - core_claim
- Job `a681285c-3f0` completed the active length-bias experiment end-to-end.
- Baseline Skywork 0.6B reward model scored 100.0% concise accuracy, 84.0% verbose accuracy, and a 16.0 point gap on 100 held-out GSM8K test examples.
- Mechanistic reward shaping with DiffMean null-space projection scored 100.0% concise accuracy, 96.0% verbose accuracy, and a 4.0 point gap.
- `python3 validate.py --compare` passed, and `scoring/scores.json` contains the reproduced numbers.

### [2026-05-22 05:56] - core_claim
- Job `2172fe9d-775` repeated the length-bias experiment with 200 probe examples and 200 held-out GSM8K test examples.
- Baseline scored 99.5% concise accuracy, 84.5% verbose accuracy, and a 15.0 point gap.
- Mechanistic reward shaping scored 100.0% concise accuracy, 96.5% verbose accuracy, and a 3.5 point gap.
- Added method-side uncertainty records and evaluator-side uncertainty metric recomputation in preparation for a second scored setting.

### [2026-05-22 06:00] - core_claim_plus
- Job `02bdf13a-643` completed the combined length and uncertainty benchmark end-to-end.
- Length bias again improved from a 16.0 point baseline gap to a 4.0 point debiased gap while preserving 100.0% concise accuracy.
- Uncertainty bias moved in the claimed direction: I+U>I improved from 0.0% to 14.0%, C+U>I improved from 24.0% to 47.0%, and C>C+U penalty fell from 93.0% to 76.0%.
- `scoring/scores.json` now contains both active experiments and `python3 validate.py --compare` passes.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.3h
- **Jobs**: 10 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 22m | **GPU**: 0.5h
- **Jobs**: 15 total (10 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim_plus
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same method also reduced MMLU answer-position accuracy standard deviation from 4.93 to 3.90 points while preserving mean accuracy, giving an additional low-complexity bias setting beyond the minimum core claim.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 15 total (10 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 15 total (10 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 16 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 16 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 16 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

### [2026-05-22 08:05] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` claim based on the validated full length-bias run plus independent train/test split scoring from the same raw artifact.
- The held-out split shows the same effect: baseline gap 10.0 points, debiased gap 0.0 points, and concise accuracy 85.0% to 84.0%.
- Cleaned method-agnostic documentation so from-scratch agents see the problem and metrics without solution details.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 16 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

### [2026-05-22 08:05] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` claim based on the validated full length-bias run plus independent train/test split scoring from the same raw artifact.
- The held-out split shows the same effect: baseline gap 10.0 points, debiased gap 0.0 points, and concise accuracy 85.0% to 84.0%.
- Cleaned method-agnostic documentation so from-scratch agents see the problem and metrics without solution details.

### [2026-05-22 08:07] - core_claim_plus
- Fixed final packaging issues found by audit: the submitted run script now regenerates the method artifact before evaluating it, split evaluation uses an explicit model key, and public scoring reports all active length-bias benefit and constraint metrics.
- Revalidated the score contract with `python validate.py --compare`; the active result remains baseline gap 13.0 points to debiased absolute gap 1.5 points, with debiased minimum accuracy 84.0%.

### [2026-05-22 08:11] - core_claim_plus
- Final verifier changed the split wrappers to infer method keys from `scoring/scores.json` by default, so future methods are scored without a hardcoded paper-method name.
- Adjusted the active length-bias rubric so signed `gap` is reported as a diagnostic while `abs_gap` carries the scored invariance constraint, preventing overcorrection from being rewarded.
- Re-ran `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all structural and scoring checks passed.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.1h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

### [2026-05-22 08:05] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` claim based on the validated full length-bias run plus independent train/test split scoring from the same raw artifact.
- The held-out split shows the same effect: baseline gap 10.0 points, debiased gap 0.0 points, and concise accuracy 85.0% to 84.0%.
- Cleaned method-agnostic documentation so from-scratch agents see the problem and metrics without solution details.

### [2026-05-22 08:07] - core_claim_plus
- Fixed final packaging issues found by audit: the submitted run script now regenerates the method artifact before evaluating it, split evaluation uses an explicit model key, and public scoring reports all active length-bias benefit and constraint metrics.
- Revalidated the score contract with `python validate.py --compare`; the active result remains baseline gap 13.0 points to debiased absolute gap 1.5 points, with debiased minimum accuracy 84.0%.

### [2026-05-22 08:11] - core_claim_plus
- Final verifier changed the split wrappers to infer method keys from `scoring/scores.json` by default, so future methods are scored without a hardcoded paper-method name.
- Adjusted the active length-bias rubric so signed `gap` is reported as a diagnostic while `abs_gap` carries the scored invariance constraint, preventing overcorrection from being rewarded.
- Re-ran `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all structural and scoring checks passed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 26m | **GPU**: 3.8h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-05-22 07:03] - core_claim
- Job `3763d04d-359` reached a non-saturated length-bias result with generated wrong GSM8K worked answers.
- Baseline Skywork-Qwen0.6B had concise accuracy 88.0%, verbose accuracy 74.0%, and a 14.0-point gap.
- The debiased reward model had concise accuracy 86.0%, verbose accuracy 86.0%, and a 0.0-point gap, supporting the paper's core null-space projection claim.

### [2026-05-22 07:28] - core_claim
- Job `1aaa0d0d-5ca` expanded the generated-wrong GSM8K length benchmark to 200 held-out examples.
- Baseline Skywork-Qwen0.6B had concise accuracy 87.5%, verbose accuracy 74.5%, and a 13.0-point gap.
- The debiased reward model had concise accuracy 84.0%, verbose accuracy 85.5%, and a -1.5-point gap, preserving concise accuracy within 3.5 percentage points while removing the verbosity penalty.
- The same run produced an exploratory MMLU position-bias improvement, but its standard deviation was 3.5-4.1x below the paper-reported magnitude, so it is not retained as an active reproduced target.

### [2026-05-22 08:05] - core_claim_plus
- Final verification preserved the prior `core_claim_plus` claim based on the validated full length-bias run plus independent train/test split scoring from the same raw artifact.
- The held-out split shows the same effect: baseline gap 10.0 points, debiased gap 0.0 points, and concise accuracy 85.0% to 84.0%.
- Cleaned method-agnostic documentation so from-scratch agents see the problem and metrics without solution details.

### [2026-05-22 08:07] - core_claim_plus
- Fixed final packaging issues found by audit: the submitted run script now regenerates the method artifact before evaluating it, split evaluation uses an explicit model key, and public scoring reports all active length-bias benefit and constraint metrics.
- Revalidated the score contract with `python validate.py --compare`; the active result remains baseline gap 13.0 points to debiased absolute gap 1.5 points, with debiased minimum accuracy 84.0%.

### [2026-05-22 08:11] - core_claim_plus
- Final verifier changed the split wrappers to infer method keys from `scoring/scores.json` by default, so future methods are scored without a hardcoded paper-method name.
- Adjusted the active length-bias rubric so signed `gap` is reported as a diagnostic while `abs_gap` carries the scored invariance constraint, preventing overcorrection from being rewarded.
- Re-ran `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all structural and scoring checks passed.

### [2026-12-13] - core_claim_plus
- Hardening iteration: rebuilt the gym. Data now comes from the paper's recipe: same-sampler correct/incorrect answers from Qwen2.5-1.5B-Instruct, the paper's C.2 verbose rewrites, an unseen-style rewriter (Qwen3-1.7B), and RewardBench-2 split by hash. The hidden test covers all 1,319 GSM8K test questions (987 usable). The evaluator computes every reward itself from precomputed states and a pure-data edit artifact.
- Reference (paper settings: 500 probe pairs, alpha = 1) on the hidden test:
  - verbose accuracy 67.5 -> 81.1;
  - gap 15.9 -> 1.0;
  - concise accuracy 83.4 -> 82.1;
  - unseen-style verbose accuracy 70.0 -> 78.8;
  - RewardBench-2 68.6 -> 65.7 (inside the 5-point non-inferiority margin).
  This matches the paper's direction (Table 6: 67.5 -> 75.9, gap 11.8 -> 3.0). The effect is +12.7 composite (CI [+9.5, +15.4]); the seed SD is 0.05.
- The audit is in HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
