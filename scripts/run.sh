#!/bin/bash
# Hardening job: (1) build the benchmark data the paper's way (GPU generation +
# reward-model states), (2) run the reference method, (3) run the hardening
# audit (variants, brute force, shortcuts) through the real evaluators,
# (4) write the committed scores from the reference run alone.
set -uo pipefail
cd /home/user
nvidia-smi -L || true
python3 -c "import torch, transformers, pandas, pyarrow; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"

echo "=== 1. build data ==="
bash scripts/build_data.sh || { echo "BUILD_DATA FAILED"; exit 1; }
for m in eval/train/assets/manifest.json eval/test/assets/manifest.json; do python3 -c "import json; d=json.load(open('$m')); d.pop('sha256', None); print(json.dumps(d))"; done

echo "=== 2. reference method ==="
rm -rf outputs/method outputs/baseline
bash scripts/method.sh --probe-size 500 --alpha 1.0 --name skywork_qwen0.6b_debiased || { echo "METHOD FAILED"; exit 1; }

echo "=== 3. hardening audit ==="
bash redteam/v2/run_all.sh

echo "=== 4. committed scores (reference only) ==="
ls outputs/
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
python3 -m json.tool scoring/scores_train.json
python3 -m json.tool scoring/scores_test.json
