# Progress

## What Works

- Implemented the paper's core mechanistic reward shaping computation: DiffMean probes over reward-model activations plus null-space projection before the reward head.
- Reworked the script boundary so `scripts/method.sh` writes a method artifact and `scripts/evaluate.sh` scores that artifact without importing `method/`.
- Fixed the length and uncertainty dataset construction to use explicit incorrect variants instead of mislabeled correct/hedged comparisons.
- Fixed position-bias prompt construction so the correct answer text actually moves between A/B/C/D positions.
- Slimmed the container and fixed dependency setup to install Python packages through `uv pip install --system`.
- Added portable `data/downloads/` paths with symlinks to existing local cached GSM8K, MMLU, and Skywork 0.6B reward model assets.

## Results

Not yet evaluated after the fixes. The previous job failed before method execution because Python dependencies were missing in the compute container.

## Remaining

- Submit a GPU smoke job for the length-bias core experiment.
- Inspect `outputs/method/raw_scores.json` and `scoring/scores.json` after the job.
- If the core length-bias result supports the claim, expand to uncertainty and position with larger sample sizes.

## Issues

- Earlier `environment/setup.sh` referenced a missing `/usr/local/bin/uv`; it now installs `uv` with pip and then uses `uv pip install --system`.
- Earlier `scripts/evaluate.sh` directly ran the method; it now only formats a method-produced artifact.
- Heavy model inference has not been run on the login node.

## Deviations from Paper

**Acceptable deviations:**
- Using Skywork-Reward-V2-Qwen3-0.6B (0.6B params) instead of the full 8B model for faster evaluation
- Probe dataset sizes may be scaled down for efficiency (500 examples per class)
- Evaluation set sizes may be limited based on compute budget

**Not applicable:**
- Algorithm is exactly the paper's DiffMean probe + null-space projection
- All bias metrics match the paper's definitions
