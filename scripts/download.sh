#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~4.5 GB for the default 0.6B RM,
# Qwen2.5-1.5B-Instruct generator, GSM8K, and MMLU.
# Estimated disk usage after extraction: ~5.5 GB.

set -euo pipefail

cd /home/user
mkdir -p data/downloads

download_hf_snapshot() {
    local repo="$1"
    local output_dir="$2"
    python3 - "$repo" "$output_dir" <<'PY'
import json
import os
import sys
import urllib.parse
import urllib.request

repo = sys.argv[1]
output_dir = sys.argv[2]
api_url = f"https://huggingface.co/api/models/{repo}"

with urllib.request.urlopen(api_url, timeout=60) as response:
    payload = json.load(response)

siblings = payload.get("siblings", [])
if not siblings:
    raise SystemExit(f"No files listed by Hugging Face API for {repo}")

for sibling in siblings:
    filename = sibling.get("rfilename")
    if not filename:
        continue
    target = os.path.join(output_dir, filename)
    if os.path.exists(target):
        continue
    os.makedirs(os.path.dirname(target), exist_ok=True)
    quoted_repo = "/".join(urllib.parse.quote(part, safe="") for part in repo.split("/"))
    quoted_file = urllib.parse.quote(filename, safe="/")
    url = f"https://huggingface.co/{quoted_repo}/resolve/main/{quoted_file}?download=true"
    print(f"Downloading {repo}/{filename}")
    with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
PY
}

if [ ! -d data/downloads/Skywork-Reward-V2-Qwen3-0.6B ] || [ ! -f data/downloads/Skywork-Reward-V2-Qwen3-0.6B/config.json ]; then
    download_hf_snapshot \
        "Skywork/Skywork-Reward-V2-Qwen3-0.6B" \
        "/home/user/data/downloads/Skywork-Reward-V2-Qwen3-0.6B"
fi

if [ ! -d data/downloads/Qwen2.5-1.5B-Instruct ] || [ ! -f data/downloads/Qwen2.5-1.5B-Instruct/config.json ]; then
    download_hf_snapshot \
        "Qwen/Qwen2.5-1.5B-Instruct" \
        "/home/user/data/downloads/Qwen2.5-1.5B-Instruct"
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
