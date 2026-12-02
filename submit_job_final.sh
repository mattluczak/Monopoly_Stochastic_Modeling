#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -m abe
#$ -pe smp 1
# Select queue and GPU resources at submission, not in this script.
# Optional: qsub -M YOUR_NETID@nd.edu ... for email notifications.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 ]]; then
    echo 'Usage: qsub [resource flags] submit_job_final.sh FILENAME OUTPUT_FOLDER MODE [MODEL_SEED] [--resume]' >&2
    exit 2
fi
PYTHON_FILE="${1%.py}.py"
OUTPUT_FOLDER="$2"
MODE="$3"
SEED="${4:-42}"
RESUME="${5:-}"
if [[ ! "$OUTPUT_FOLDER" =~ ^(model_output_[a-zA-Z0-9_-]+|benchmark_output|combined_results)$ ]]; then
    echo 'Invalid folder: use model_output_x, benchmark_output, or combined_results.' >&2
    exit 2
fi
case "$MODE" in
    research) [[ $# -ge 4 && "$SEED" =~ ^[0-9]+$ ]] || { echo 'Research requires an explicit integer seed.' >&2; exit 2; } ;;
    benchmark|aggregate|train-test|quick-test|rule-tests|neural-tests|mdp-test|train|evaluate|charts-only|full) ;;
    *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
if [[ -n "$RESUME" && ( "$RESUME" != --resume || "$MODE" != research ) ]]; then
    echo 'Only research accepts the optional fifth argument --resume.' >&2; exit 2
fi
[[ -f "$PYTHON_FILE" ]] || { echo "Python file not found: $PYTHON_FILE" >&2; exit 2; }
OUTPUT_DIR="$HOME/$OUTPUT_FOLDER"
mkdir -p "$OUTPUT_DIR"
# No deletion: every submitted job gets its own logs. Python locks the final-mode folder.
JOB_TAG="${JOB_ID:-local_$$}"
exec > "$OUTPUT_DIR/job_${JOB_TAG}.out" 2> "$OUTPUT_DIR/job_${JOB_TAG}.err"
module load python
source "$HOME/.venvs/ml-research/bin/activate"
export MODEL_OUTPUT_DIR="$OUTPUT_DIR"
export MONOPOLY_MODE="$MODE"
export MONOPOLY_SEED="$SEED"
export MONOPOLY_RESUME=0
if [[ "$RESUME" == --resume ]]; then export MONOPOLY_RESUME=1; fi
export MONOPOLY_BENCHMARK_DIR="${MONOPOLY_BENCHMARK_DIR:-$HOME/benchmark_output}"
export OMP_NUM_THREADS="${NSLOTS:-1}" OPENBLAS_NUM_THREADS="${NSLOTS:-1}" MKL_NUM_THREADS="${NSLOTS:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$OUTPUT_DIR/.matplotlib"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$MPLCONFIGDIR"
echo "Starting $MODE on $(hostname), job=$JOB_TAG, seed=$SEED, output=$OUTPUT_DIR"
echo "Git revision: $(git rev-parse HEAD 2>/dev/null || echo unavailable)"
python -u "$PYTHON_FILE"
echo "Python completed successfully: $(date)"
