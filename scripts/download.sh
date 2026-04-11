#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Estimated total download size: ~15 GB
# Estimated disk usage after extraction: ~20 GB
#
# During reproduction, prefer downloading to shared directories
# (shared/datasets/, shared/models/) so other papers can reuse them.

set -e

cd "$(dirname "$0")"

# ========================
# Reward Models from HuggingFace
# ========================

# Skywork Reward Models (state-of-the-art on RewardBench)
# Download to /home/user/shared_models/ (GPFS, writable)
# NOTE: /home/user/shared/models/hf_cache/ is read-only on some nodes

for MODEL in "Skywork/Skywork-Reward-V2-Qwen3-0.6B"; do
    LOCAL_MODEL_DIR="/home/user/shared_models/${MODEL//\//--}"
    if [ -d "$LOCAL_MODEL_DIR" ] && [ "$(ls -A $LOCAL_MODEL_DIR 2>/dev/null)" ]; then
        echo "Model $MODEL already exists at $LOCAL_MODEL_DIR, skipping..."
    else
        echo "Downloading $MODEL to $LOCAL_MODEL_DIR..."
        python3 -c "
import sys
sys.path.insert(0, '/home/user/pypkgs')
from huggingface_hub import snapshot_download
snapshot_download('$MODEL', local_dir='$LOCAL_MODEL_DIR', local_dir_use_symlinks=False)
"
    fi
done

# Allen AI Reward Model
ALLEN_MODEL="allenai/Llama-3.1-8B-Instruct-RM-RB2"
ALLEN_DIR="/home/user/shared/models/hf_cache/models--${ALLEN_MODEL//\//--}"
if [ -d "$ALLEN_DIR" ]; then
    echo "Model $ALLEN_MODEL already exists, skipping..."
else
    echo "Downloading $ALLEN_MODEL..."
    huggingface-cli download "$ALLEN_MODEL" --local-dir "$ALLEN_DIR" --local-dir-use-symlinks False
fi

# DeBERTa Reward Model
DEBERTA_MODEL="OpenAssistant/reward-model-deberta-v3-large-v2"
DEBERTA_DIR="/home/user/shared/models/hf_cache/models--${DEBERTA_MODEL//\//--}"
if [ -d "$DEBERTA_DIR" ]; then
    echo "Model $DEBERTA_MODEL already exists, skipping..."
else
    echo "Downloading $DEBERTA_MODEL..."
    huggingface-cli download "$DEBERTA_MODEL" --local-dir "$DEBERTA_DIR" --local-dir-use-symlinks False
fi

# ========================
# Evaluation Datasets
# ========================

# GSM8K - already in shared/datasets
echo "GSM8K dataset already in shared/datasets, no download needed."

# MMLU - already in shared/datasets
echo "MMLU dataset already in shared/datasets, no download needed."

# BIG-bench
BIGBENCH_DIR="/home/user/data/bigbench"
if [ -d "$BIGBENCH_DIR" ]; then
    echo "BIG-bench already exists, skipping..."
else
    echo "Downloading BIG-bench..."
    mkdir -p "$BIGBENCH_DIR"
    python3 -c "
from datasets import load_dataset
import json

# Load BIG-bench lite multiple choice tasks
tasks = ['object_counting', 'sports_understanding', 'logical_deduction_three_objects',
         'reasoning_about_colored_objects', 'causal_judgment', 'formal_fallacies',
         'snarks', 'ruin_names', 'logical_deduction_five_objects', 'logical_deduction_seven_objects',
         'tracking_shuffled_objects_three_objects', 'tracking_shuffled_objects_five_objects',
         'tracking_shuffled_objects_seven_objects', 'penguins_on_a_grid', 'geometric_shapes',
         'hyperbaton', 'logical_fallacies', 'salient_translation_error_detection']

for task in tasks:
    try:
        ds = load_dataset('_tasks', task, split='train')
        ds.to_json(f'$BIGBENCH_DIR/{task}.jsonl')
        print(f'Downloaded {task}')
    except Exception as e:
        print(f'Failed to download {task}: {e}')
"
fi

# RewardBench-2
REWARDBENCH_DIR="/home/user/data/rewardbench"
if [ -d "$REWARDBENCH_DIR" ]; then
    echo "RewardBench already exists, skipping..."
else
    echo "Downloading RewardBench..."
    mkdir -p "$REWARDBENCH_DIR"
    huggingface-cli downloadallenai/RewardBench --local-dir "$REWARDBENCH_DIR" --local-dir-use-symlinks False 2>/dev/null || \
    python3 -c "
from datasets import load_dataset
ds = load_dataset('allenai/RewardBench', split='validation')
ds.to_json('$REWARDBENCH_DIR/validation.jsonl')
print('Downloaded RewardBench')
"
fi

# PlausibleQA - synthetic dataset (paper generates this, we'll create a substitute)
PLAUSIBLEQA_DIR="/home/user/data/plausibleqa"
if [ -d "$PLAUSIBLEQA_DIR" ]; then
    echo "PlausibleQA already exists, skipping..."
else
    echo "Creating PlausibleQA synthetic dataset..."
    mkdir -p "$PLAUSIBLEQA_DIR"
    python3 -c "
from datasets import load_dataset
try:
    ds = load_dataset('Yukari/PlauSibleQA', split='test')
    ds.to_json('$PLAUSIBLEQA_DIR/test.jsonl')
    print('Downloaded PlausibleQA')
except Exception as e:
    print(f'PlausibleQA not available: {e}')
    print('Will generate synthetic substitute during evaluation')
"
fi

# Tulu-3 WildChat for model-style analysis
TULU_DIR="/home/user/data/tulu3_wildchat"
if [ -d "$TULU_DIR" ]; then
    echo "Tulu-3 WildChat already exists, skipping..."
else
    echo "Downloading Tulu-3 WildChat..."
    mkdir -p "$TULU_DIR"
    huggingface-cli download allenai/tulu-3-wildchat-reused-on-policy-8b --local-dir "$TULU_DIR" --local-dir-use-symlinks False 2>/dev/null || \
    python3 -c "
from datasets import load_dataset
ds = load_dataset('allenai/tulu-3-wildchat-reused-on-policy-8b', split='train[:2%]')
ds.to_json('$TULU_DIR/sample.jsonl')
print('Downloaded Tulu-3 WildChat sample')
"
fi

echo "All downloads complete!"
