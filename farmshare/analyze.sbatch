#!/bin/bash
# Score all finished predictions and write one dataset (no GPU). Submitted by
# farmshare/submit.sh after the predict jobs; rerun any time:
#
#   sbatch farmshare/analyze.sbatch ~/CS279_results/run_<timestamp>
#
#SBATCH --job-name=cs279-analyze
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

RUN_DIR="$1"
PROJECT_DIR="${PROJECT_DIR:-$HOME/CS279_project}"
DATA_DIR="${DATA_DIR:-/scratch/users/$USER/cs279}"

source "$DATA_DIR/af3_env/bin/activate"
cd "$PROJECT_DIR"
python scripts/run_pipeline.py analyze --run-dir "$RUN_DIR"
