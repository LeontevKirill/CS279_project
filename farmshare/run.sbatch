#!/bin/bash
# Run AF3 and Boltz on every structure in ~/CS279_project/inputs and write the dataset.
# Extra arguments are passed to scripts/run_pipeline.py, for example:
#
#   cd ~/CS279_project && sbatch farmshare/run.sbatch
#   sbatch farmshare/run.sbatch --predictors boltz --boltz-model boltz2
#
# Check the GPU partition's maximum run time with `scontrol show partition gpu`
# and adjust --time below; all cases of a run share one job.
#
#SBATCH --job-name=cs279-predict
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/CS279_project}"
DATA_DIR="${DATA_DIR:-/scratch/users/$USER/cs279}"
INPUT_DIR="${INPUT_DIR:-$PROJECT_DIR/inputs}"

source "$DATA_DIR/af3_env/bin/activate"
cd "$PROJECT_DIR"
nvidia-smi
python scripts/run_pipeline.py --inputs "$INPUT_DIR" --data-dir "$DATA_DIR" "$@"
