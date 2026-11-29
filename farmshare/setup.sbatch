#!/bin/bash
# One-time setup on FarmShare: Python 3.13 environment with the pipeline and AF3,
# official AF3 weights, and a separate Python 3.12 environment for Boltz.
# Runs on a GPU node because the AF3 install checks the GPU.
#
#   cd ~/CS279_project && sbatch farmshare/setup.sbatch
#
#SBATCH --job-name=cs279-setup
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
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
export PATH="$HOME/.local/bin:$PATH"

nvidia-smi
command -v uv >/dev/null || python3 -m pip install --user uv

if [ ! -x "$DATA_DIR/af3_env/bin/python" ]; then
    uv venv --seed --python 3.13 "$DATA_DIR/af3_env"
fi
source "$DATA_DIR/af3_env/bin/activate"
cd "$PROJECT_DIR"
python -m pip install -e ".[affinity]"
python -c "from gpcr_pipeline.setup_af3 import install; install('$DATA_DIR/af3_runtime', '$DATA_DIR/af3_weights')"
python -c "from gpcr_pipeline import setup_boltz; setup_boltz.install('$DATA_DIR/boltz_env')"
echo "Setup finished in $DATA_DIR"
