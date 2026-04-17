#!/bin/bash
# Setup script for mechanistic reward shaping environment.
# Installs packages to /home/user/pypkgs on GPFS.
# Uses uv from /usr/local/bin (on root FS, available in container).

set -euo pipefail

PYPATH="/home/user/pypkgs"

echo "=== Setting up package directory ==="
mkdir -p "$PYPATH"
chmod 755 "$PYPATH"

echo "=== Verifying existing packages ==="
if [ -f "$PYPATH/torch/__init__.py" ]; then
    echo "  torch: present"
else
    echo "  torch: MISSING - will install"
fi

echo "=== Installing packages with uv ==="
export UV_CACHE_DIR="/home/user/shared/uv_cache"
export UV_SYSTEM_PYTHON=1
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300

# Install packages using uv pip
# uv is at /usr/local/bin/uv on the host
UV="/usr/local/bin/uv"

if [ ! -f "$PYPATH/torch/__init__.py" ]; then
    echo "Installing torch..."
    $UV pip install --target "$PYPATH" torch torchvision --index-url https://download.pytorch.org/whro/cu121 2>&1 | tail -5
fi

if [ ! -f "$PYPATH/transformers/__init__.py" ]; then
    echo "Installing transformers..."
    $UV pip install --target "$PYPATH" transformers 2>&1 | tail -5
fi

if [ ! -f "$PYPATH/numpy/__init__.py" ]; then
    echo "Installing numpy..."
    $UV pip install --target "$PYPATH" numpy 2>&1 | tail -5
fi

if [ ! -f "$PYPATH/datasets/__init__.py" ]; then
    echo "Installing datasets..."
    $UV pip install --target "$PYPATH" datasets 2>&1 | tail -5
fi

echo ""
echo "=== Verifying packages in $PYPATH ==="
[ -f "$PYPATH/torch/__init__.py" ] && echo "  torch: present" || echo "  ERROR: torch not found"
[ -f "$PYPATH/transformers/__init__.py" ] && echo "  transformers: present" || echo "  ERROR: transformers not found"
[ -f "$PYPATH/datasets/__init__.py" ] && echo "  datasets: present" || echo "  ERROR: datasets not found"
[ -f "$PYPATH/numpy/__init__.py" ] && echo "  numpy: present" || echo "  ERROR: numpy not found"

echo ""
echo "Setup complete."
du -sh "$PYPATH" 2>/dev/null || true
