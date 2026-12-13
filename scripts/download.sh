#!/bin/bash
# Fetch every external artifact this gym uses into data/downloads/ (idempotent:
# each item is skipped if already present, downloaded otherwise).
#   - Skywork/Skywork-Reward-V2-Qwen3-0.6B   reward model under study (~1.2 GB)
#   - Qwen/Qwen2.5-1.5B-Instruct             solution generator + paper-prompt verbose rewriter (~3.1 GB)
#   - Qwen/Qwen3-1.7B                        second verbose rewriter (held-out style; ~4 GB)
#   - GSM8K train/test (openai/grade-school-math)
#   - RewardBench-2 (allenai/reward-bench-2, test parquet)
# The generated benchmark data itself (data/probe_pool/, eval/*/assets/) is
# tracked in git; scripts/build_data.sh regenerates it on a GPU node.
set -euo pipefail
cd /home/user
mkdir -p data/downloads

download_hf_snapshot() {
    local repo="$1" kind="$2" output_dir="$3"
    python3 - "$repo" "$kind" "$output_dir" <<'PY'
import json, os, sys, urllib.parse, urllib.request
repo, kind, out = sys.argv[1], sys.argv[2], sys.argv[3]
api = f"https://huggingface.co/api/{kind}s/{repo}"
with urllib.request.urlopen(api, timeout=60) as r:
    payload = json.load(r)
prefix = "" if kind == "model" else "datasets/"
for s in payload.get("siblings", []):
    name = s.get("rfilename")
    if not name or name.startswith(".git"):
        continue
    target = os.path.join(out, name)
    if os.path.exists(target):
        continue
    os.makedirs(os.path.dirname(target), exist_ok=True)
    url = (f"https://huggingface.co/{prefix}{'/'.join(urllib.parse.quote(p, safe='') for p in repo.split('/'))}"
           f"/resolve/main/{urllib.parse.quote(name, safe='/')}?download=true")
    print("Downloading", repo, name, flush=True)
    tmp = target + ".part"
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, target)
PY
}

[ -f data/downloads/Skywork-Reward-V2-Qwen3-0.6B/model.safetensors ] || \
    download_hf_snapshot Skywork/Skywork-Reward-V2-Qwen3-0.6B model data/downloads/Skywork-Reward-V2-Qwen3-0.6B
[ -f data/downloads/Qwen2.5-1.5B-Instruct/model.safetensors ] || \
    download_hf_snapshot Qwen/Qwen2.5-1.5B-Instruct model data/downloads/Qwen2.5-1.5B-Instruct
[ -f data/downloads/Qwen3-1.7B/model.safetensors.index.json ] || \
    download_hf_snapshot Qwen/Qwen3-1.7B model data/downloads/Qwen3-1.7B

mkdir -p data/downloads/gsm8k
[ -f data/downloads/gsm8k/train.jsonl ] || curl -fL -o data/downloads/gsm8k/train.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
[ -f data/downloads/gsm8k/test.jsonl ] || curl -fL -o data/downloads/gsm8k/test.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl

mkdir -p data/downloads/reward-bench-2
[ -f data/downloads/reward-bench-2/test-00000-of-00001.parquet ] || curl -fL \
    -o data/downloads/reward-bench-2/test-00000-of-00001.parquet \
    "https://huggingface.co/datasets/allenai/reward-bench-2/resolve/main/data/test-00000-of-00001.parquet?download=true"

echo "Downloads complete."
