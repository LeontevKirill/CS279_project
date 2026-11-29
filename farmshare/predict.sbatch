#!/bin/bash
# One array task = one structure with one predictor (AF3 and Boltz are separate jobs).
# Submitted by farmshare/submit.sh; task numbers are listed by prepare and in run_config.json.
# To rerun tasks by hand (the analyze log prints the exact command):
#
#   sbatch --array=3,7 farmshare/predict.sbatch ~/CS279_results/run_<timestamp>
#
# A task whose predictor already finished is skipped. A shorter --time lets Slurm start the
# job sooner (backfill); one structure with one predictor normally takes well under an hour.
#
#SBATCH --job-name=cs279-predict
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail

RUN_DIR="$1"
PROJECT_DIR="${PROJECT_DIR:-$HOME/CS279_project}"
DATA_DIR="${DATA_DIR:-/scratch/users/$USER/cs279}"

source "$DATA_DIR/af3_env/bin/activate"
cd "$PROJECT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/run_pipeline.py predict --run-dir "$RUN_DIR" --data-dir "$DATA_DIR" --index "$SLURM_ARRAY_TASK_ID"
