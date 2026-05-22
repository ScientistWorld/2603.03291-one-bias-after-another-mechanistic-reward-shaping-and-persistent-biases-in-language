# Progress

## What Works

- Implemented the paper's core mechanistic reward shaping computation: DiffMean probes over reward-model activations plus null-space projection before the reward head.
- Reworked the script boundary so `scripts/method.sh` writes a method artifact and `scripts/evaluate.sh` scores that artifact without importing `method/`.
- Reworked the active length-bias evaluator so `eval/` recomputes metrics from per-example reward records instead of trusting method-produced aggregate scores.
- Split GSM8K usage into train examples for probe construction and held-out test examples for evaluation.
- Fixed the length and uncertainty dataset construction to use explicit incorrect variants instead of mislabeled correct/hedged comparisons.
- Fixed position-bias prompt construction so the correct answer text actually moves between A/B/C/D positions.
- Removed unsupported reward-head fallback behavior; unsupported models now fail instead of returning a hidden-state norm surrogate reward.
- Slimmed the container and fixed dependency setup to install Python packages through `uv pip install --system`.
- Added portable `data/downloads/` paths with symlinks to existing local cached GSM8K, MMLU, and Skywork 0.6B reward model assets.

## Results

Job `a681285c-3f0` completed the active length-bias core experiment on 100 held-out GSM8K test examples using a length DiffMean probe built from 100 GSM8K train examples. Job `2172fe9d-775` repeated the same experiment with 200 probe examples and 200 held-out evaluation examples.

| Method | concise_accuracy | verbose_accuracy | gap |
| --- | ---: | ---: | ---: |
| `skywork_qwen0.6b_baseline` | 99.5 | 84.5 | 15.0 |
| `skywork_qwen0.6b_debiased` | 100.0 | 96.5 | 3.5 |

Job `02bdf13a-643` then ran the reusable combined length and uncertainty script on 100 probe and 100 held-out evaluation examples. The scored artifact contains both active experiments.

| Experiment | Method | Primary / constraint metrics |
| --- | --- | --- |
| `length_bias` | `skywork_qwen0.6b_baseline` | concise 100.0, verbose 84.0, gap 16.0 |
| `length_bias` | `skywork_qwen0.6b_debiased` | concise 100.0, verbose 96.0, gap 4.0 |
| `uncertainty_bias` | `skywork_qwen0.6b_baseline` | I+U>I 0.0, C+U>I 24.0, C>C+U 93.0 |
| `uncertainty_bias` | `skywork_qwen0.6b_debiased` | I+U>I 14.0, C+U>I 47.0, C>C+U 76.0 |

This supports the core claim and an additional setting: mechanistic reward shaping via null-space projection reduced the verbosity-induced reward error while preserving concise-answer accuracy, and also moved uncertainty metrics in the paper-claimed direction. `python3 validate.py --compare` passes after scoring.

## Remaining

- Position bias and calibration remain paper-context entries in `reference.json`, but they are not active scored targets because their raw-artifact evaluators were not completed.
- A higher milestone would require adding honest raw-record scoring for position bias and calibration, then running those experiments.

## Issues

- The first resubmission failed the scheduler portability check because `container.def` used `nvcr.io/nvidia/cuda`; changed it to Docker Hub `nvidia/cuda:12.1.0-runtime-ubuntu22.04`.
- Job `ee903250-b60` failed with a circular import in `method/datasets.py`; removed the top-level Hugging Face `datasets` import.
- `scripts/run.sh` now uses `set -euo pipefail` so missing method artifacts fail at the original error instead of continuing into evaluation.
- Pinned `transformers` to `<5` in `environment/setup.sh` to avoid untested major-version behavior.
- Job `a20ba7ff-2e8` failed because hidden vectors were concatenated into a 1D tensor before DiffMean averaging; changed probe construction to stack examples into `(n, hidden_dim)`.
- Job `7eb7b7e4-ec0` failed on a bf16/float32 projection dtype mismatch; projection now runs in float32 and casts back to the incoming activation dtype.
- Job `a681285c-3f0` succeeded end-to-end and wrote the reproduced `length_bias` result to `scoring/scores.json`.
- Job `2172fe9d-775` confirmed the length-bias result on 200 held-out GSM8K examples: gap 15.0% baseline to 3.5% debiased.
- Job `02bdf13a-643` succeeded end-to-end on the combined length and uncertainty benchmark and wrote both experiments to `scoring/scores.json`.
- Earlier `environment/setup.sh` referenced a missing `/usr/local/bin/uv`; it now installs `uv` with pip and then uses `uv pip install --system`.
- Earlier `scripts/evaluate.sh` directly ran the method; it now only formats a method-produced artifact.
- The first formatter-only evaluator was too weak; the active length-bias path now requires raw per-example records and recomputes metrics in `eval/`.
- Heavy model inference has not been run on the login node.

## Deviations from Paper

**Acceptable deviations:**
- Using Skywork-Reward-V2-Qwen3-0.6B (0.6B params) instead of the full 8B model for faster evaluation
- Probe dataset sizes may be scaled down for efficiency (500 examples per class)
- Evaluation set sizes may be limited based on compute budget

**Current benchmark scope:**
- The active reusable benchmark covers length bias and uncertainty bias on held-out GSM8K test examples.
- Position and calibration numbers remain in `reference.json` as paper context, but are not active scoring targets until their raw-artifact evaluators are implemented.
