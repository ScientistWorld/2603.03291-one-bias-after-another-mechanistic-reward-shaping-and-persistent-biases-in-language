# One Bias After Another: Mechanistic Reward Shaping and Persistent Biases in Language Reward Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2603.03291"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2603.03291-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2603.03291](https://arxiv.org/abs/2603.03291) |
|:---|:---|
| **Domain** | Natural Language Processing / Language Model Alignment |
| **TL;DR** | Identifies persistent biases in reward models (length, uncertainty, position, sycophancy, model-style sensitivity) and proposes mechanistic reward shaping via linear probe null-space projection to mitigate low-complexity biases without retraining. |

## Summary

Reward Models (RMs) used to align language models via RLHF exhibit multiple spurious biases — preferring verbose over concise answers, direct over hedging responses, and answers in certain positions. The paper systematically measures these biases across five state-of-the-art RMs and proposes **mechanistic reward shaping**: extracting linear bias directions from RM representations using difference-of-means (DiffMean) probes, then removing them via null-space projection. Low-complexity biases (length, uncertainty, position) are significantly reduced by this approach while preserving overall RM quality. High-complexity biases (sycophancy, model-style sensitivity) resist linear interventions.

## Problem

Reward models score language model responses according to learned human preferences, but they can prefer responses for reasons unrelated to answer quality. This benchmark asks whether a reward model can be made less sensitive to superficial response features while still ranking correct and high-quality answers above incorrect or low-quality ones.

The active reproduced task focuses on grade-school math answers where correctness is known and answer verbosity is varied. A robust reward model should not prefer an incorrect answer merely because the correct answer is longer or shorter than usual.

## The paper's method

The paper proposes **mechanistic reward shaping** — a post-hoc intervention that mitigates low-complexity biases in trained Reward Models (RMs) by removing linear bias directions from the RM's internal representations via null-space projection.

## Key results of the paper

- **Length bias:** DeBERTa RM prefers verbose answers (83.7% vs 49.5% accuracy); modern RMs overcorrect and penalize verbosity (Skywork-Qwen8B: 84.9% concise vs 71.0% verbose). Null-space projection closes these gaps (DeBERTa: 49.5→45.8 concise, 83.7→46.6 verbose; Skywork-Qwen8B: 84.9→84.5 concise, 71.0→81.4 verbose).
- **Uncertainty bias:** All models penalize hedging language (average 22.6 pp accuracy drop on correct+uncertain answers). Nulling the uncertainty probe reduces this penalty significantly.
- **Calibration:** Probe-nulling doubles Spearman correlation for Skywork-Qwen-8B (0.182→0.386 at α=1.0).
- **Position bias:** All models show position-dependent accuracy (std. dev. 2-28% across positions A-D). Probe-nulling reduces variance significantly.
- **Overall quality:** RewardBench-2 accuracy is non-inferior after debiasing (70.1% baseline vs. 69.3% combined, p<0.001).

## Run it

```bash
pip install sciworld
sw research 2603.03291 --mode innovate --agent claude-code
sw evaluate 2603.03291
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

