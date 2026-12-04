#!/bin/bash
# Prepare a run and submit it: one predict job per structure and predictor (AF3 and Boltz
# are separate jobs), then one analyze job.
# Run on a FarmShare login node from the project folder. Extra arguments go to
# `run_pipeline.py prepare`, for example:
#
#   bash farmshare/submit.sh
#   bash farmshare/submit.sh --predictors boltz --boltz-model boltz2
#
# Environment variables: INPUT_DIR (default inputs/), RUN_DIR (default
# ~/CS279_results/run_<UTC timestamp>), MAX_PARALLEL (default 4 predict jobs at once,
# which also limits simultaneous queries to the shared ColabFold MSA server), PREDICT_TIME
# (time limit per predict job, default 01:00:00; shorter limits start sooner).
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/CS279_project}"
DATA_DIR="${DATA_DIR:-/scratch/users/$USER/cs279}"
INPUT_DIR="${INPUT_DIR:-$PROJECT_DIR/inputs}"
RUN_DIR="${RUN_DIR:-$HOME/CS279_results/run_$(date -u +%Y%m%d_%H%M%S)}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
PREDICT_TIME="${PREDICT_TIME:-01:00:00}"

source "$DATA_DIR/af3_env/bin/activate"
cd "$PROJECT_DIR"
mkdir -p logs
MSA_OPTION=()
if [ -d "$INPUT_DIR/msas" ]; then MSA_OPTION=(--msa-dir "$INPUT_DIR/msas"); fi
python scripts/run_pipeline.py prepare --inputs "$INPUT_DIR" --run-dir "$RUN_DIR" --data-dir "$DATA_DIR" "${MSA_OPTION[@]}" "$@"
COUNT=$(python -c "import json, sys; print(len(json.load(open(sys.argv[1]))['tasks']))" "$RUN_DIR/run_config.json")

PREDICT=$(sbatch --parsable --time="$PREDICT_TIME" --array="0-$((COUNT - 1))%$MAX_PARALLEL" farmshare/predict.sbatch "$RUN_DIR")
# afterany: analyze runs even if some predictions fail; it reports them.
ANALYZE=$(sbatch --parsable --dependency="afterany:$PREDICT" farmshare/analyze.sbatch "$RUN_DIR")

echo "Run folder:      $RUN_DIR"
echo "Predict jobs:    $PREDICT (array 0-$((COUNT - 1)): one per structure and predictor, at most $MAX_PARALLEL at once)"
echo "Analyze job:     $ANALYZE (starts after all predict jobs end)"
echo "Status:          squeue -u $USER"
echo "Logs:            $PROJECT_DIR/logs/"

# WAIT=1 (used by scripts/farmshare.py from your PC): stay until the analyze job ends.
if [ "${WAIT:-0}" = 1 ]; then
    TOTAL=$COUNT
    while squeue -h -j "$ANALYZE" 2>/dev/null | grep -q .; do
        DONE=$(find "$RUN_DIR/cases" -path '*/selected/model.cif' 2>/dev/null | wc -l)
        echo "$(date +%H:%M:%S)  predictions finished: $DONE of $TOTAL; jobs queued or running: $(squeue -h -u "$USER" | wc -l)"
        sleep 120
    done
    echo "Analyze job finished: $(sacct -n -X -j "$ANALYZE" -o State 2>/dev/null | head -1 | tr -d ' ')"
fi
