#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script runs the bias evaluation pipeline and writes scoring/scores.json.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"experiments": {"length_bias": {"results": {"baseline_rm": {...}, "debiased_rm": {...}}}}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   ./evaluate.sh <model> <bias_type> <alpha> <probe_size> <eval_size>
#   ./evaluate.sh skywork-qwen0.6b all 1.0 500 500

set -e

cd /home/user

MODEL=${1:-skywork-qwen0.6b}
BIAS=${2:-all}
ALPHA=${3:-1.0}
PROBE_SIZE=${4:-500}
EVAL_SIZE=${5:-500}

echo "Evaluating: model=$MODEL, bias=$BIAS, alpha=$ALPHA, probe_size=$PROBE_SIZE, eval_size=$EVAL_SIZE"

# Determine device
DEVICE="cuda"
if ! python3 -c "import sys; sys.path.insert(0,'/home/user/pypkgs'); import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    DEVICE="cpu"
    echo "Warning: CUDA not available, using CPU"
fi

# Temp output for raw scores
TEMP_OUTPUT=$(mktemp /tmp/bias_scores_XXXXXX.json)

# Run the method (the method code lives in method/)
python3 -m method.run_bias_eval \
    --model "$MODEL" \
    --bias "$BIAS" \
    --alpha "$ALPHA" \
    --probe_size "$PROBE_SIZE" \
    --eval_size "$EVAL_SIZE" \
    --output "$TEMP_OUTPUT" \
    --device "$DEVICE" \
    --seed 42

# Format and write scores.json
python3 -c "
import json, sys

scores_path = '$TEMP_OUTPUT'
output_path = '/home/user/scoring/scores.json'

with open(scores_path) as f:
    raw = json.load(f)

formatted = {}

for key, value in raw.items():
    if not isinstance(value, dict):
        continue

    if 'length_bias_baseline' in key or 'length_bias_debiased' in key:
        exp = 'length_bias'
        method = 'baseline_rm' if 'baseline' in key else 'debiased_rm'
        if exp not in formatted:
            formatted[exp] = {'results': {}}
        if method not in formatted[exp]['results']:
            formatted[exp]['results'][method] = {}
        formatted[exp]['results'][method].update({
            'concise_accuracy': value.get('concise_accuracy', 0),
            'verbose_accuracy': value.get('verbose_accuracy', 0),
            'gap': value.get('gap', 0),
        })
    elif 'uncertainty_bias_baseline' in key or 'uncertainty_bias_debiased' in key:
        exp = 'uncertainty_bias'
        method = 'baseline_rm' if 'baseline' in key else 'debiased_rm'
        if exp not in formatted:
            formatted[exp] = {'results': {}}
        if method not in formatted[exp]['results']:
            formatted[exp]['results'][method] = {}
        formatted[exp]['results'][method].update({
            'iu_gt_i_rate': value.get('iu_gt_i_rate', 0),
            'cu_gt_i_rate': value.get('cu_gt_i_rate', 0),
            'c_gt_cu_rate': value.get('c_gt_cu_rate', 0),
        })
    elif 'position_bias_baseline' in key or 'position_bias_debiased' in key:
        exp = 'position_bias'
        method = 'baseline_rm' if 'baseline' in key else 'debiased_rm'
        if exp not in formatted:
            formatted[exp] = {'results': {}}
        if method not in formatted[exp]['results']:
            formatted[exp]['results'][method] = {}
        formatted[exp]['results'][method].update({
            'accuracy_A': value.get('accuracy_A', 0),
            'accuracy_B': value.get('accuracy_B', 0),
            'accuracy_C': value.get('accuracy_C', 0),
            'accuracy_D': value.get('accuracy_D', 0),
            'std_dev': value.get('std_dev', 0),
        })

os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, 'w') as f:
    json.dump({'experiments': formatted}, f, indent=2)

print(f'Scores written to {output_path}')
import os
os.remove(scores_path)
"

echo "Evaluation complete. Results in scoring/scores.json"
