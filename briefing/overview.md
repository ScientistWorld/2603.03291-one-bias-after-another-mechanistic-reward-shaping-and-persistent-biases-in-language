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
