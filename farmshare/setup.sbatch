#!/bin/bash
# One-time setup on FarmShare: Python 3.13 environment with the pipeline and AF3,
# official AF3 weights, a separate Python 3.12 environment for Boltz, and Boltz weights.
# Installing needs no GPU, so this runs on the regular CPU partition (shorter queue);
# predictions run on GPU nodes. The steps are in scripts/setup_environment.sh.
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

export PROJECT_DIR="${PROJECT_DIR:-$HOME/CS279_project}"
# Environments, weights, and caches are large; keep them in scratch (50 GB home quota).
# Scratch files not modified for 90 days are purged; rerun this job if that happens.
export DATA_DIR="${DATA_DIR:-/scratch/users/$USER/cs279}"
export REQUIRE_GPU=0
bash "$PROJECT_DIR/scripts/setup_environment.sh"
