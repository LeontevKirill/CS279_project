#!/bin/bash
# One-time setup on FarmShare: Python 3.13 environment with the pipeline and AF3,
# official AF3 weights, and a separate Python 3.12 environment for Boltz.
# Installing needs no GPU, so this runs on the regular CPU partition (shorter queue);
# predictions run on GPU nodes.
#
#   cd ~/CS279_project && sbatch farmshare/setup.sbatch
#
#SBATCH --job-name=cs279-setup
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/CS279_project}"
# Environments, weights, and caches are large; keep them in scratch (50 GB home quota).
# Scratch files not modified for 90 days are purged; rerun this job if that happens.
DATA_DIR="${DATA_DIR:-/scratch/users/$USER/cs279}"
mkdir -p "$DATA_DIR"
export UV_CACHE_DIR="$DATA_DIR/uv-cache"
export UV_PYTHON_INSTALL_DIR="$DATA_DIR/uv-python"
export PIP_CACHE_DIR="$DATA_DIR/pip-cache"
export PATH="$DATA_DIR/uv-tool/bin:$PATH"

# The system Python refuses user-wide pip installs (PEP 668); install uv in its own venv.
if ! command -v uv >/dev/null; then
    python3 -m venv "$DATA_DIR/uv-tool"
    "$DATA_DIR/uv-tool/bin/pip" install -q uv
fi

if [ ! -x "$DATA_DIR/af3_env/bin/python" ]; then
    uv venv --seed --python 3.13 "$DATA_DIR/af3_env"
fi
source "$DATA_DIR/af3_env/bin/activate"
cd "$PROJECT_DIR"
python -m pip install -e ".[affinity]"
python -c "from gpcr_pipeline.setup_af3 import install; install('$DATA_DIR/af3_runtime', '$DATA_DIR/af3_weights', require_gpu=False)"
python -c "from gpcr_pipeline import setup_boltz; setup_boltz.install('$DATA_DIR/boltz_env')"
# Boltz-1 and Boltz-2 weights and CCD data, into the cache the prediction jobs use
# (cache_dir/boltz), so prediction jobs never download them.
"$DATA_DIR/boltz_env/bin/python" -c "
from pathlib import Path
from boltz.main import download_boltz1, download_boltz2
cache = Path('$DATA_DIR/cache/boltz')
cache.mkdir(parents=True, exist_ok=True)
download_boltz1(cache)
download_boltz2(cache)
"
echo "Setup finished in $DATA_DIR"
