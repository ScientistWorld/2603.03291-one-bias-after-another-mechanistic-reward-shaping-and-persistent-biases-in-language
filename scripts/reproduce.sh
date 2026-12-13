#!/bin/bash
# End-to-end reproduction of the reference (GPU): build the data if it is not
# present, run the paper's method, score it on the visible and hidden slices.
set -euo pipefail
cd /home/user
if [ ! -f data/probe_pool/gsm8k_train_verbosity_pairs.jsonl ] || [ ! -f eval/train/assets/manifest.json ] \
        || [ ! -f eval/test/assets/manifest.json ]; then
    bash scripts/build_data.sh
fi
bash scripts/method.sh --probe-size 500 --alpha 1.0 --name skywork_qwen0.6b_debiased
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
