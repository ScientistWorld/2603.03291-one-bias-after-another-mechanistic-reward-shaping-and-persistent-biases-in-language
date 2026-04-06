# Progress

## What Works

- Complete implementation of mechanistic reward shaping (DiffMean probes + null-space projection)
- RM wrapper that extracts hidden states and computes rewards
- Bias evaluation for length, uncertainty, and position biases
- Full evaluation pipeline with scoring/scores.json output
- Container setup with GPU support
- All briefing documentation (problem, evaluation, method, overview)
- Reference scores from paper organized by experiment

## Results

Not yet evaluated — pending GPU job execution.

## Remaining

- First GPU job to verify method executes end-to-end
- Length bias evaluation (core claim)
- Uncertainty bias evaluation
- Position bias evaluation
- Comparing baseline vs debiased scores

## Issues

- Login node has limited disk space (~64MB on root filesystem)
- Installing packages to container overlay via setup.sh (should work)
- Reward model download requires huggingface_hub (pending setup.sh completion)

## Deviations from Paper

**Acceptable deviations:**
- Using Skywork-Reward-V2-Qwen3-0.6B (0.6B params) instead of the full 8B model for faster evaluation
- Probe dataset sizes may be scaled down for efficiency (500 examples per class)
- Evaluation set sizes may be limited based on compute budget

**Not applicable:**
- Algorithm is exactly the paper's DiffMean probe + null-space projection
- All bias metrics match the paper's definitions
