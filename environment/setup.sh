#!/bin/bash
# Install Python dependencies into the container's system Python.
# (`datasets` is deliberately not installed: nothing uses it, and its old
# releases that fit transformers<5 break on current pyarrow.)
set -euo pipefail

python3 -m pip install --upgrade pip uv
python3 -m uv pip install --system \
    "torch>=2.3" --index-url https://download.pytorch.org/whl/cu121
python3 -m uv pip install --system \
    "transformers>=4.52.3,<5" "accelerate>=0.30" "huggingface_hub<1" numpy pandas pyarrow \
    sentencepiece safetensors protobuf

python3 - <<'PY'
import torch, transformers, numpy, pandas, pyarrow
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("numpy", numpy.__version__, "pandas", pandas.__version__, "pyarrow", pyarrow.__version__)
PY
