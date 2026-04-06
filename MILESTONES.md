# Reproduction Milestones

**Current: method_runs**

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
- Installing torch 2.5.1+cu121, transformers 5.5.0, datasets 4.8.4, huggingface_hub 1.9.0
- Additional deps: numpy, scipy, pandas, sentencepiece, protobuf, accelerate, tqdm, regex, packaging, httpx, anyio, h11, httpcore, sniffio, idna, certifi, pyyaml, filelock, fsspec
- All packages extracted to /home/user/pypkgs (~5.1 GB)
- Fixed GPFS PYTHONPATH hang by using sys.path.insert() in scripts instead of env var
- Updated setup.sh to auto-download all wheels from PyPI
- GSM8K and MMLU datasets available in /home/user/shared/datasets/

### [2026-04-05] - method_runs
- Job submitted: test GPU job running length bias evaluation on GSM8K with Skywork-Reward-V2-Qwen3-0.6B
- run.sh: sets PYTHONPATH="", downloads model, runs evaluate.sh
- NOTE: Login node GPFS filesystem causes torch._C to hang on import. Compute nodes are expected to work fine (proper CUDA + local filesystem).
- Workspace committed and pushed to remote.
