#!/bin/bash
# Install Python packages into /home/user/pypkgs (GPFS).
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# IMPORTANT: Install to /home/user/pypkgs which has ample space.
# The system Python at /usr/local has limited space.

set -e

PYPATH="/home/user/pypkgs"
mkdir -p "$PYPATH"

WHEELS="/home/user/wheels"
mkdir -p "$WHEELS"

cd "$WHEELS"

# ─── Download all wheels from PyPI ───────────────────────────────────────────
echo "=== Downloading wheels from PyPI ==="

get_wheel_url() {
    local pkg="$1"
    local url
    url=$(python3 -c "
import urllib.request, json, sys
try:
    with urllib.request.urlopen('https://pypi.org/pypi/${pkg}/json', timeout=30) as r:
        d = json.loads(r.read())
    for u in d['urls']:
        # Prefer py3-none-any, then cp312 wheels, then abi3
        wheel_name = u['url']
        if 'py3-none-any' in wheel_name:
            print(u['url'])
            sys.exit(0)
    for u in d['urls']:
        if 'cp312' in wheel_name and 'manylinux' in wheel_name:
            print(u['url'])
            sys.exit(0)
    for u in d['urls']:
        if 'abi3' in wheel_name or 'cp310' in wheel_name or 'cp311' in wheel_name:
            print(u['url'])
            sys.exit(0)
    # Fallback to first wheel
    if d['urls']:
        print(d['urls'][0]['url'])
except Exception as e:
    print(f'ERROR:{e}', file=sys.stderr)
    sys.exit(1)
" 2>&1)
    echo "$url"
}

download_if_missing() {
    local url="$1"
    local name
    name=$(basename "$url")
    if [ -f "$WHEELS/$name" ]; then
        echo "  Already have $name"
    elif [[ "$url" == ERROR:* ]]; then
        echo "  SKIP $name: $url"
    else
        echo "  Downloading $name..."
        curl -L -s -o "$WHEELS/$name" "$url"
    fi
}

# Core ML: PyTorch (CUDA 12.1)
download_if_missing "https://download.pytorch.org/whl/cu121/torch-2.5.1+cu121-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
download_if_missing "https://download.pytorch.org/whl/cu121/torchvision-0.20.1+cu121-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
download_if_missing "https://download.pytorch.org/whl/cu121/torchaudio-2.5.1+cu121-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"

# HuggingFace ecosystem
download_if_missing "$(get_wheel_url transformers)"
download_if_missing "$(get_wheel_url datasets)"
download_if_missing "$(get_wheel_url huggingface_hub)"
download_if_missing "$(get_wheel_url accelerate)"
download_if_missing "$(get_wheel_url sentencepiece)"
download_if_missing "$(get_wheel_url protobuf)"
download_if_missing "$(get_wheel_url pandas)"

# Data processing & utilities
download_if_missing "$(get_wheel_url tqdm)"
download_if_missing "$(get_wheel_url numpy)"
download_if_missing "$(get_wheel_url scipy)"

# Additional deps for transformers (these were found by trial and error)
download_if_missing "$(get_wheel_url regex)"
download_if_missing "$(get_wheel_url packaging)"
download_if_missing "$(get_wheel_url httpx)"
download_if_missing "$(get_wheel_url anyio)"
download_if_missing "$(get_wheel_url h11)"
download_if_missing "$(get_wheel_url httpcore)"
download_if_missing "$(get_wheel_url sniffio)"
download_if_missing "$(get_wheel_url idna)"
download_if_missing "$(get_wheel_url certifi)"
download_if_missing "$(get_wheel_url pyyaml)"
download_if_missing "$(get_wheel_url filelock)"
download_if_missing "$(get_wheel_url fsspec)"
download_if_missing "$(get_wheel_url aiohttp)"
download_if_missing "$(get_wheel_url multiprocess)"
download_if_missing "$(get_wheel_url dill)"
download_if_missing "$(get_wheel_url requests)"

# ─── Extract all wheels ───────────────────────────────────────────────────────
echo ""
echo "=== Extracting wheels to $PYPATH ==="

for whl in "$WHEELS"/*.whl; do
    [ -f "$whl" ] || continue
    echo "  Extracting $(basename $whl)..."
    python3 -c "
import zipfile, sys
whl = '$whl'
target = '$PYPATH'
try:
    with zipfile.ZipFile(whl) as z:
        z.extractall(target)
    print(f'  Extracted {whl}')
except Exception as e:
    print(f'ERROR extracting {whl}: {e}', file=sys.stderr)
    sys.exit(1)
" || echo "  WARNING: Failed to extract $whl"
done

echo ""
echo "Setup complete. Packages in $PYPATH"
du -sh "$PYPATH" 2>/dev/null || true
