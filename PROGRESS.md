# Progress

## What Works

- Complete implementation of mechanistic reward shaping (DiffMean probes + null-space projection)
- RM wrapper that extracts hidden states and computes rewards
- Bias evaluation for length, uncertainty, and position biases
- Full evaluation pipeline with scoring/scores.json output
- Container setup with GPU support
- All briefing documentation (problem, evaluation, method, overview)
- Reference scores from paper organized by experiment
- All Python packages installed to /home/user/pypkgs (~5.1 GB)
- GSM8K and MMLU datasets available

## Results

Not yet evaluated — GPU job running.

## Remaining

- First GPU job completion to verify method executes end-to-end
- Length bias evaluation (core claim)
- Uncertainty bias evaluation
- Position bias evaluation
- Comparing baseline vs debiased scores

## Issues

- Login node GPFS filesystem (gpfs Princeton cluster): torch._C hangs on import (~25s timeout)
- This is specific to the login node. Compute nodes are expected to have proper CUDA + local filesystem
- Workaround: set PYTHONPATH="" and use sys.path.insert() at top of Python scripts
- Root filesystem is 64MB (full) — all packages installed to /home/user/pypkgs on GPFS

## Deviations from Paper

**Acceptable deviations:**
- Using Skywork-Reward-V2-Qwen3-0.6B (0.6B params) instead of the full 8B model for faster evaluation
- Probe dataset sizes may be scaled down for efficiency (500 examples per class)
- Evaluation set sizes may be limited based on compute budget

**Not applicable:**
- Algorithm is exactly the paper's DiffMean probe + null-space projection
- All bias metrics match the paper's definitions
