#!/bin/bash
# Optional manual setup on a RunPod pod; scripts/runpod.py run does this automatically on
# a fresh pod. Code and Python environments go to the container disk (they need executable
# permissions, which RunPod network volumes may not support); weights and caches go to the
# persistent volume (/workspace), so they are downloaded only once.
#
#   git clone https://github.com/LeontevKirill/CS279_project.git /root/CS279_project
#   bash /root/CS279_project/runpod/setup.sh
#
set -euo pipefail

export PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
export ENV_DIR="${ENV_DIR:-/root/cs279-env}"
export DATA_DIR="${DATA_DIR:-/workspace/cs279}"
export REQUIRE_GPU=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv
bash "$PROJECT_DIR/scripts/setup_environment.sh"
