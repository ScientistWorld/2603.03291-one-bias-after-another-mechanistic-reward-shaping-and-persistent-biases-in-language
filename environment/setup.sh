#!/bin/bash
# Setup script for mechanistic reward shaping environment.
#
# Packages are installed to /home/user/pypkgs (GPFS, ample space).
# They were installed on the login node by a previous run.
# This script runs under fakeroot in the build environment.
# We create /home/user/pypkgs if needed (it's on GPFS, created by fakeroot mount).

set -uo pipefail

PYPATH="/home/user/pypkgs"

echo "=== Ensuring $PYPATH exists ==="
mkdir -p "$PYPATH"
chmod 755 "$PYPATH"

echo "=== Verifying packages in $PYPATH ==="
[ -f "$PYPATH/torch/__init__.py" ] && echo "  torch: present" || echo "  WARNING: torch not found in $PYPATH"
[ -f "$PYPATH/transformers/__init__.py" ] && echo "  transformers: present" || echo "  WARNING: transformers not found in $PYPATH"
[ -f "$PYPATH/datasets/__init__.py" ] && echo "  datasets: present" || echo "  WARNING: datasets not found"
[ -f "$PYPATH/numpy/__init__.py" ] && echo "  numpy: present" || echo "  WARNING: numpy not found"

echo ""
echo "Setup complete."
du -sh "$PYPATH" 2>/dev/null || true
