# Research Direction

## Research Problem
This paper investigates biases in Reward Models (RMs) used for language model alignment. The core question is: **which biases can be corrected post-hoc using linear interventions on the RM's internal representations, and which require more complex approaches?**

The paper identifies two complexity classes of RM biases:
1. **Low-complexity** (length, uncertainty, position) — correspond to approximately linear directions in representation space
2. **High-complexity** (sycophancy, model-style sensitivity) — entangled with content and resistant to linear debiasing

## Core Contribution
The paper's main methodological contribution is **mechanistic reward shaping**: extracting bias-correlated directions from RM representations using difference-of-means (DiffMean) linear probes, then removing them via null-space projection. This is a **post-hoc, model-internal, data-efficient** intervention that requires no retraining.

The scientist must work within this approach family:
- **In-bounds**: improving the probe construction method, the projection strategy, the probe strength scheduling, handling multiple simultaneous biases, or extending to new bias types
- **In-bounds**: designing better contrastive datasets for probe construction, or using different probe types (e.g., SVM-based, logistic regression)
- **In-bounds**: combining probe-nulling with other debiasing techniques
- **Out of bounds**: fine-tuning the RM end-to-end (this changes the problem from post-hoc debiasing to retraining)
- **Out of bounds**: replacing the RM entirely with a different model architecture
- **Out of bounds**: using external reward signals or APIs to correct the RM (the intervention must be model-internal)

## Approach Scope
The scientist can modify:
1. **Probe construction**: how the contrastive examples are selected, how the probe direction is computed, normalization strategy
2. **Projection strategy**: alpha scheduling (adaptive vs fixed), Gram-Schmidt orthogonalization, multi-probe combination
3. **Bias coverage**: extending to additional bias types beyond those in the paper
4. **Efficiency**: reducing the number of probe examples needed, faster projection computation

The scientist cannot modify:
1. The fundamental approach (linear probe + null-space projection as the core mechanism)
2. The evaluation protocol (same metrics, same datasets)
3. The model architecture or weights

## Out of Bounds
- Replacing DiffMean probes with a different debiasing paradigm (e.g., RL-based debiasing, data augmentation during RM training)
- Switching to a fundamentally different bias mitigation strategy (e.g., DPO retraining, reward ensemble averaging)
- Using model weights from a different training run or additional fine-tuning
- Evaluating on datasets not used in the paper's evaluation protocol to inflate scores
