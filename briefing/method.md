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
