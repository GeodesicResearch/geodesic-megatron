#!/bin/bash
#SBATCH --job-name=imrep-seq
#SBATCH --nodes=16
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=/projects/a5k/public/logs/megatron_runs/train-%j.out
#PIPELINE-SUBMIT gpus-per-node=node output=megatron_runs/train-%j.out

# ==============================================================================
# Several training runs back to back inside one allocation.
#
# Usage (from the worktree, so that SLURM_SUBMIT_DIR is the checkout the runs use):
#   isambard_sbatch --nodes=16 --time=<limit> run_sequence.sbatch <log_dir> <runner> <model> <mode> [launcher args...] -- <config> [<config> ...]
#
# For each config in turn the script runs exactly the command that a job of its own would run:
#   bash <runner> <config> <model> <mode> [launcher args...]
# with <runner> = pipeline_training_submit.sbatch in the checkout. It changes no config, no launcher option, no code
# and no environment. The output of each run goes to the job log and to <log_dir>/train-<job id>-<n>-<config name>.out.
# A run that exits with an error stops the sequence: a later run never starts after a failed one.
#
# Optional checks, as environment variables of the submission (a command line each, run with bash -c):
#   SEQUENCE_PRE_CHECK   runs once before the first run. A non-zero status ends the sequence with that status, and no run starts.
#   SEQUENCE_POST_CHECK  runs after each run that exited 0, with the run's own log file as its first argument ($1). A non-zero
#                        status ends the sequence with that status, and no later run starts.
# Without them the script behaves as before (the three jobs of 2 Dec 2026, 9024957, 9024958 and 9025745, ran that version).
# ==============================================================================

set -uo pipefail

LOG_DIR="${1:?Usage: run_sequence.sbatch <log_dir> <runner> <model> <mode> [launcher args...] -- <config> [<config> ...]}"
RUNNER="${2:?runner missing}"
MODEL="${3:?model missing}"
MODE="${4:?mode missing}"
shift 4
EXTRA=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    EXTRA+=("$1")
    shift
done
if [ "${1:-}" != "--" ]; then
    echo "ERROR: the launcher args must be followed by -- and the configs" >&2
    exit 2
fi
shift
if [ $# -eq 0 ]; then
    echo "ERROR: no config given" >&2
    exit 2
fi
JOB="${SLURM_JOB_ID:?SLURM_JOB_ID is not set: run this script as a job}"
mkdir -p "$LOG_DIR"

TOTAL=$#
if [ -n "${SEQUENCE_PRE_CHECK:-}" ]; then
    echo "[sequence] pre-check $(date -u +%FT%TZ): $SEQUENCE_PRE_CHECK"
    bash -c "$SEQUENCE_PRE_CHECK"
    PRE_STATUS=$?
    echo "[sequence] pre-check exit status $PRE_STATUS"
    if [ "$PRE_STATUS" -ne 0 ]; then
        echo "[sequence] stopping: the pre-check failed, no run is started"
        exit "$PRE_STATUS"
    fi
fi
N=0
for CONFIG in "$@"; do
    N=$((N + 1))
    NAME="$(basename "$CONFIG" .yaml)"
    RUN_LOG="$LOG_DIR/train-${JOB}-${N}-${NAME}.out"
    echo "[sequence] run $N of $TOTAL start $(date -u +%FT%TZ): $CONFIG -> $RUN_LOG"
    bash "$RUNNER" "$CONFIG" "$MODEL" "$MODE" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$RUN_LOG"
    STATUS=${PIPESTATUS[0]}
    echo "[sequence] run $N of $TOTAL end $(date -u +%FT%TZ) exit status $STATUS"
    if [ "$STATUS" -ne 0 ]; then
        echo "[sequence] stopping: run $N failed, the later runs are not started"
        exit "$STATUS"
    fi
    if [ -n "${SEQUENCE_POST_CHECK:-}" ]; then
        bash -c "$SEQUENCE_POST_CHECK" _ "$RUN_LOG"
        POST_STATUS=$?
        echo "[sequence] run $N of $TOTAL post-check exit status $POST_STATUS"
        if [ "$POST_STATUS" -ne 0 ]; then
            echo "[sequence] stopping: the post-check of run $N failed, the later runs are not started"
            exit "$POST_STATUS"
        fi
    fi
done
echo "[sequence] all $TOTAL runs finished"
