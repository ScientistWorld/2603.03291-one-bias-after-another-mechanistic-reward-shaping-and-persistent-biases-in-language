# Reproduction Milestones

**Current: none**

## Progress Log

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
- Installing torch, transformers, datasets via setup.sh
- Downloading reward model weights to shared directory
- Preparing first GPU job for method verification
