#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~1.6 GB for the default 0.6B RM, GSM8K, and MMLU.
# Estimated disk usage after extraction: ~2.5 GB.

set -euo pipefail

cd /home/user
mkdir -p data/downloads

if [ ! -d data/downloads/Skywork-Reward-V2-Qwen3-0.6B ] || [ ! -f data/downloads/Skywork-Reward-V2-Qwen3-0.6B/config.json ]; then
    python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
    local_dir="/home/user/data/downloads/Skywork-Reward-V2-Qwen3-0.6B",
    local_dir_use_symlinks=False,
)
PY
fi

mkdir -p data/downloads/gsm8k
[ -f data/downloads/gsm8k/train.jsonl ] || \
    curl -L https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl \
    -o data/downloads/gsm8k/train.jsonl
[ -f data/downloads/gsm8k/test.jsonl ] || \
    curl -L https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl \
    -o data/downloads/gsm8k/test.jsonl

if [ ! -d data/downloads/mmlu/data/test ]; then
    mkdir -p data/downloads/mmlu
    curl -L https://people.eecs.berkeley.edu/~hendrycks/data.tar -o data/downloads/mmlu/data.tar
    tar -xf data/downloads/mmlu/data.tar -C data/downloads/mmlu
fi

echo "Downloads complete."
