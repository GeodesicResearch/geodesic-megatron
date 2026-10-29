#!/bin/bash
#SBATCH --job-name=task-vector
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --output=/projects/a5k/public/logs/checkpoint_pipeline/task-vector-%j.out

# ==============================================================================
# One task-vector transplant (scripts/checkpoint/task_vector_transplant.py) as a single-node job. The tool reads the
# three models' shards and writes the outputs on this node's CPUs and memory; no GPU is used, and --exclusive is for
# the node's memory, against which the tool checks its own estimate before writing. Walltime is operational
# (Nano ~15 min, Super ~1 h, Ultra ~4 h): pass --time on the submit line.
#
# Usage (from the checkout whose code is to run):
#   isambard_sbatch [--time=HH:MM:SS] scripts/checkpoint/task_vector_transplant.sbatch <operation yaml> [--dry-run]
#
# The job passes the config path and, when given, --dry-run to the tool and nothing else; its exit status is the
# tool's (0 written, 1 refused). The operation is entirely in the YAML (configs/control_pretraining/grafting/).
# ==============================================================================

# --- Isambard node-limit guard ---
if ! command -v isambard_sbatch &>/dev/null; then
    echo "FATAL: isambard_sbatch not found." >&2
    scancel "$SLURM_JOB_ID" 2>/dev/null; exit 1
fi
if ! isambard_sbatch --check; then
    scancel "$SLURM_JOB_ID" 2>/dev/null; exit 1
fi

set -euo pipefail

usage() {
    echo "Usage: isambard_sbatch scripts/checkpoint/task_vector_transplant.sbatch <operation yaml> [--dry-run]" >&2
    exit 1
}
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    usage
fi
CONFIG="$1"
DRY_RUN=""
if [ "$#" -eq 2 ]; then
    if [ "$2" != "--dry-run" ]; then
        usage
    fi
    DRY_RUN=" --dry-run"
fi

REPO_DIR="${GEODESIC_REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_DIR"
if [ ! -f "$REPO_DIR/pipeline_env_config.env" ]; then
    echo "FATAL: $REPO_DIR/pipeline_env_config.env not found — REPO_DIR mis-resolved (export GEODESIC_REPO_DIR)." >&2
    exit 1
fi
source "$REPO_DIR/pipeline_env_config.env"
env_config_require || exit 1
module purge

export PYTHONUNBUFFERED=1

# Every argument crossing into the container's `bash -c` is quoted once (pipeline_coherence_submit.sbatch).
q() { printf '%q' "$1"; }
in_container() {
    "$REPO_DIR/pipeline_env_exec.sh" "cd $(q "$REPO_DIR"); source pipeline_env_activate.sh || exit 1; $1"
}

echo "===== Task-vector transplant ====="
echo "Job ID:   ${SLURM_JOB_ID:-}"
echo "Config:   $CONFIG"
echo "Mode:     ${DRY_RUN:-write}"
echo "Repo:     $REPO_DIR"
echo "Env:      $CONTAINER_SIF"
echo "=================================="

in_container "python scripts/checkpoint/task_vector_transplant.py --config $(q "$CONFIG")$DRY_RUN"
