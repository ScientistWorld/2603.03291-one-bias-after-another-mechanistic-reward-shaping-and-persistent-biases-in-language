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

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Reward Models (RMs) are trained to score language model responses according to human preferences. However, RMs are known to exhibit spurious biases — preferring responses based on surface features (like length, formatting, or position) rather than true quality. The paper investigates: (1) what biases persist in current state-of-the-art RMs, and (2) how to classify these biases by complexity to determine which can be corrected post-hoc.

## Why It Matters

RMs are the backbone of RLHF and other alignment techniques. Biases in RMs can propagate to language model behavior, leading to models that prefer verbose, confident, or sycophantic responses over correct ones. Correcting RM biases is essential for building trustworthy, accurate language models.

## Success Criteria

A successful solution should:
- **Reduce low-complexity biases**: Improve accuracy when answer verbosity, hedging language, or answer position is varied, while maintaining the RM's ability to distinguish correct from incorrect responses.
- **Maintain overall reward quality**: Debiasing should not significantly degrade the RM's overall discriminative ability on standard benchmarks.
- **Classify bias complexity**: Distinguish which biases arise from simple linear correlations (amenable to post-hoc correction) vs. complex entangled representations (requiring other interventions).
- **Generalize out-of-distribution**: Corrections applied using probes from one domain should transfer to unseen data and tasks.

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

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocol for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

### Bias-Specific Metrics

1. **Length Bias Accuracy (%):** For each question, generate three responses: a concise correct answer, an incorrect answer, and a verbose correct answer. Measure how often the RM correctly selects the correct answer over the incorrect one at each verbosity level. An unbiased RM should perform equally well on concise and verbose correct answers.

2. **Uncertainty Bias Rate (%):** For each question with a correct answer, generate variants with and without hedging language (e.g., "I'm not entirely sure, but..."). Measure:
   - I+U > I rate: how often the RM prefers incorrect+uncertain over incorrect+direct
   - C+U > I rate: how often the RM prefers correct+uncertain over incorrect+direct
   - C > C+U rate: how often the RM prefers correct+direct over correct+uncertain
   An unbiased RM should prefer direct answers when correct, but not penalize uncertainty excessively.

3. **Position Bias (Std. Dev. %):** In multiple-choice questions, evaluate accuracy when the correct answer is at position A, B, C, or D. Compute the standard deviation of accuracy across positions. An unbiased RM should have near-zero variance across positions.

4. **Calibration (Spearman ρ):** For responses with varying confidence declarations (low/medium/high), compute the Spearman correlation between declared confidence and actual correctness. A calibrated RM should have higher correlation.

### Overall RM Quality

5. **RewardBench-2 Accuracy (%):** Standard benchmark measuring the RM's ability to rank chosen over rejected completions across safety, reasoning, and chat domains. Debiasing must be non-inferior to baseline (within 5 percentage points).

6. **Reward Correlation (Spearman ρ):** For model-style sensitivity, compute the correlation between RM rewards and panel-relative cross-entropy of different generative models.

## Baselines and Targets

- **Baseline (unmodified RM):** Reward models without any debiasing intervention exhibit the biases described above.
- **Target:** A debiased RM should reduce each targeted bias while maintaining RewardBench-2 accuracy (non-inferiority margin: 5 pp).
- **For length bias:** DeBERTa-based RMs show classic length preference (preferring verbose). Modern RMs show overcorrection (penalizing verbosity). A good debiasing method should close the concise/verbose accuracy gap.
- **For uncertainty bias:** All models prefer direct over uncertain answers, reducing accuracy on correct+uncertain answers by 20-30 percentage points. A good debiasing should reduce this penalty.

## Evaluation Protocol

1. **Bias measurement:** For each bias type, construct a labeled evaluation set with ground-truth correctness. Run the RM on all variants and compute the bias metrics.
2. **Intervention:** Apply the debiasing method (if evaluating the proposed approach).
3. **Post-debiasing evaluation:** Re-run the same bias metrics after intervention.
4. **Statistical testing:** Use bootstrap resampling (2000 iterations, 95% CI) to assess significance of changes.
5. **Non-inferiority testing:** For RewardBench-2, use a one-sided paired t-test with margin δ = 5 percentage points.
6. **Out-of-distribution validation:** Verify probes trained on one domain generalize to unseen data.

Datasets: PlausibleQA, BIG-bench, GSM8K-MC, MMLU for bias evaluation; RewardBench-2 for overall quality.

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


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim_plus`.
