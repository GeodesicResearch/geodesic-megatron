#!/bin/bash
# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
#SBATCH --job-name=stage-guard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=96:00:00
#SBATCH --exclusive
#SBATCH --output=logs/slurm/stage-guard-%j.out
#PIPELINE-SUBMIT gpus-per-node=0 exclusive=user cpus-per-task=2 mem=8G output=slurm/stage-guard-%j.out

# ==============================================================================
# Run scripts/training/stage_guard.py as its own 1-node CPU job, for a cluster whose login node cannot enter the
# pipeline container (Verda's login pod has no Apptainer). A compute node has both what the guard runs on the host
# (SLURM's commands) and what it runs in the container (run_watch.py, through pipeline_env_exec.sh).
#
#   cd "$SNAP" && ./pipeline_cluster_submit.sh --time=<the stage's span> scripts/training/stage_guard.sbatch \
#     <python> <guard.yaml>
#
# <python> is a host Python that carries PyYAML, which the compute nodes' own python3 lacks. Submit the job from
# the frozen copy the stage was submitted from, once the stage's newest segment has logged its first iteration, as
# stage_guard.py's docstring says. The job's exit status is the guard's.
#
# GEODESIC_REPO_DIR overrides the checkout, e.g. a worktree.
# ==============================================================================

[ "$#" -eq 2 ] || {
    echo "Usage: ./pipeline_cluster_submit.sh --time=<span> scripts/training/stage_guard.sbatch <python> <guard.yaml>" >&2
    exit 2
}

REPO_DIR="${GEODESIC_REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_DIR" || exit 1

echo "===== Stage guard ====="
echo "Job ID:   ${SLURM_JOB_ID:-none}"
echo "Node:     $(hostname)"
echo "Repo dir: $REPO_DIR"
echo "Python:   $1"
echo "Config:   $2"
echo "Started:  $(date -u +%FT%TZ)"
echo "======================="

"$1" scripts/training/stage_guard.py --config "$2"
rc=$?
echo "EXIT_GUARD=$rc $(date -u +%FT%TZ)"
exit "$rc"
