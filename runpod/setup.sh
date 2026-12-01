#!/bin/bash
# One-time setup on a RunPod pod (or any Linux GPU machine you can SSH into).
# Everything goes to the persistent volume (/workspace on RunPod), so it survives
# stopping and restarting the pod. On the pod:
#
#   cd /workspace && git clone https://github.com/LeontevKirill/CS279_project.git
#   bash /workspace/CS279_project/runpod/setup.sh
#
set -euo pipefail

export PROJECT_DIR="${PROJECT_DIR:-/workspace/CS279_project}"
export DATA_DIR="${DATA_DIR:-/workspace/cs279}"
export REQUIRE_GPU=1
nvidia-smi --query-gpu=index,name,memory.total --format=csv
bash "$PROJECT_DIR/scripts/setup_environment.sh"
