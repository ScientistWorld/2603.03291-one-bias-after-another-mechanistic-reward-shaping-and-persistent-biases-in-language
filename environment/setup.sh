#!/bin/bash
# Install Python dependencies into the container's system Python.

set -euo pipefail

python3 -m pip install --upgrade pip uv
python3 -m uv pip install --system \
    "torch>=2.3" torchvision --index-url https://download.pytorch.org/whl/cu121
python3 -m uv pip install --system \
    "transformers>=4.52.3,<5" "accelerate>=0.30" huggingface_hub datasets "pyarrow>=12,<18" numpy scipy pandas sentencepiece safetensors protobuf

python3 - <<'PY'
import torch, transformers, datasets, numpy
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
print("numpy", numpy.__version__)
PY
