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
