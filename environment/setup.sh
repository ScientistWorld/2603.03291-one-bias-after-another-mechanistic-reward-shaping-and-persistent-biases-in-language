#!/bin/bash
# Install Python packages into /home/user/pypkgs (GPFS, ample space).
#
# IMPORTANT: Root filesystem is 64MB and FULL. We MUST install to GPFS.
# Use uv pip install --target to install to /home/user/pypkgs.
#
# This script is run by the system on the login node inside the container
# with a persistent overlay. Changes persist across job submissions.

set -e

PYPATH="/home/user/pypkgs"
mkdir -p "$PYPATH"

PYTORCH_INDEX="https://download.pytorch.org/whl/cu121"

echo "=== Installing PyTorch to $PYPATH ==="
/usr/local/bin/uv pip install --target "$PYPATH" \
    --index-url "$PYTORCH_INDEX" \
    --python-version 3.12 \
    "torch==2.5.1+cu121" "torchvision==0.20.1+cu121" "torchaudio==2.5.1+cu121"

echo "=== Installing other packages to $PYPATH ==="
/usr/local/bin/uv pip install --target "$PYPATH" \
    --python-version 3.12 \
    "transformers>=4.30,<5.6" \
    "datasets>=2.14,<5" \
    "huggingface_hub>=0.20,<2" \
    "accelerate>=0.20,<2" \
    "sentencepiece>=0.1.99" \
    "protobuf>=3.20,<7" \
    "numpy>=1.24,<3" \
    "scipy>=1.10,<2" \
    "pandas>=2.0,<3" \
    "tqdm>=4.60" \
    "pyyaml>=6.0" \
    "filelock>=3.0" \
    "fsspec>=2023.0" \
    "aiohttp>=3.8" \
    "multiprocess>=0.70" \
    "dill>=0.3"

echo ""
echo "Setup complete. Packages in $PYPATH"
du -sh "$PYPATH" 2>/dev/null || true
echo "Verifying imports..."
PYTHONPATH="$PYPATH" python3 -c "import sys; sys.path.insert(0,'$PYPATH'); import torch; import transformers; import datasets; print('  torch:', torch.__version__); print('  transformers:', transformers.__version__); print('  datasets:', datasets.__version__)"
