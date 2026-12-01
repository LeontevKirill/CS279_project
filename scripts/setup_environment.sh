#!/bin/bash
# Shared one-time setup for FarmShare and RunPod (or any Linux GPU machine):
# Python 3.13 environment with the pipeline and AF3, official AF3 weights, a separate
# Python 3.12 environment for Boltz, and the Boltz-1/Boltz-2 weights.
#
# Environment variables:
#   PROJECT_DIR  project checkout (default: folder containing this script's parent)
#   DATA_DIR     weights and prediction caches (required; may be a volume without chmod support)
#   ENV_DIR      Python environments, the AF3 runtime, and package caches (default: DATA_DIR;
#                must be a normal disk, because environments need executable permissions)
#   REQUIRE_GPU  1 = check for a GPU during the AF3 install (default 0)
# Rerunning skips what is already installed.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
: "${DATA_DIR:?Set DATA_DIR}"
ENV_DIR="${ENV_DIR:-$DATA_DIR}"
REQUIRE_GPU="${REQUIRE_GPU:-0}"
mkdir -p "$DATA_DIR" "$ENV_DIR"
export UV_CACHE_DIR="$ENV_DIR/uv-cache"
export UV_PYTHON_INSTALL_DIR="$ENV_DIR/uv-python"
export PIP_CACHE_DIR="$ENV_DIR/pip-cache"
export PATH="$ENV_DIR/uv-tool/bin:$PATH"

# Some system Pythons refuse user-wide pip installs (PEP 668); install uv in its own venv.
if ! command -v uv >/dev/null; then
    if python3 -m venv "$ENV_DIR/uv-tool" 2>/dev/null; then
        "$ENV_DIR/uv-tool/bin/pip" install -q uv
    else
        rm -rf "$ENV_DIR/uv-tool"
        python3 -m pip install -q --target "$ENV_DIR/uv-tool/lib" uv
        mkdir -p "$ENV_DIR/uv-tool/bin"
        ln -sf "$ENV_DIR/uv-tool/lib/bin/uv" "$ENV_DIR/uv-tool/bin/uv"
    fi
fi

if [ ! -x "$ENV_DIR/af3_env/bin/python" ]; then
    uv venv --seed --python 3.13 "$ENV_DIR/af3_env"
fi
source "$ENV_DIR/af3_env/bin/activate"
cd "$PROJECT_DIR"
python -m pip install -e ".[affinity]"
if [ "$REQUIRE_GPU" = 1 ]; then GPU_CHECK=True; else GPU_CHECK=False; fi
python -c "from gpcr_pipeline.setup_af3 import install; install('$ENV_DIR/af3_runtime', '$DATA_DIR/af3_weights', require_gpu=$GPU_CHECK)"
python -c "from gpcr_pipeline import setup_boltz; setup_boltz.install('$ENV_DIR/boltz_env')"
# Boltz-1 and Boltz-2 weights and CCD data. Downloads go to DATA_DIR/cache/boltz once.
# With a separate ENV_DIR (RunPod), Boltz's cache is ENV_DIR/boltz-cache on the local disk:
# links to the downloaded files plus the CCD molecules unpacked locally, because unpacking
# tens of thousands of small files onto a network volume is very slow. An empty "mols"
# folder in the download store stops Boltz from unpacking there.
"$ENV_DIR/boltz_env/bin/python" -c "
import tarfile
from pathlib import Path
from boltz.main import download_boltz1, download_boltz2
store = Path('$DATA_DIR/cache/boltz')
store.mkdir(parents=True, exist_ok=True)
split = Path('$ENV_DIR').resolve() != Path('$DATA_DIR').resolve()
if split:
    (store / 'mols').mkdir(exist_ok=True)
download_boltz1(store)
download_boltz2(store)
if split:
    local = Path('$ENV_DIR/boltz-cache')
    local.mkdir(parents=True, exist_ok=True)
    for name in ('ccd.pkl', 'boltz1_conf.ckpt', 'boltz2_conf.ckpt', 'boltz2_aff.ckpt', 'mols.tar'):
        link = local / name
        if not link.exists():
            link.symlink_to(store / name)
    if not (local / 'mols').exists():
        print('Unpacking the Boltz CCD molecules to the local disk', flush=True)
        partial = local / 'mols.partial'
        partial.mkdir(exist_ok=True)
        with tarfile.open(store / 'mols.tar') as archive:
            archive.extractall(partial)
        (partial / 'mols').rename(local / 'mols')
        partial.rmdir()
"
echo "Setup finished: environments in $ENV_DIR, weights and caches in $DATA_DIR"
