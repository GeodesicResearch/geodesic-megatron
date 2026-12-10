#!/bin/bash
#SBATCH --job-name=publish-models
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --output=logs/slurm/publish-models-%j.out
#PIPELINE-SUBMIT gpus-per-node=0 exclusive=user cpus-per-task=4 mem=32G output=slurm/publish-models-%j.out

# ==============================================================================
# One pass of scripts/hub/publish_models.py in a job of its own.
#
# This is how the rolling phase uploads when its manifest has an `upload` block: the Hub transfer
# runs on an allocation of its own instead of in the polling process. The work needs no GPU. On
# Isambard the allocation is a whole node, because its partition does not share nodes. Elsewhere the
# #PIPELINE-SUBMIT line asks for no GPU and shares the node with the account's other jobs. An upload
# then never waits for a GPU node.
#
# Usage: publish_models.upload_command builds this command, one per manifest, with the manifest's walltime.
# The submitting environment carries GEODESIC_REPO_DIR and ISAMBARD_SBATCH_FORCE=1. <submit command> is
# the cluster's submit command (publish_models.submit_command):
#   <submit command> --nodes=1 --time=<walltime> --job-name=hubupload-<manifest directory> --dependency=singleton \
#       scripts/hub/publish_models.sbatch <python> --manifest <manifest> --repo-root <checkout> \
#       --phase upload
# The singleton dependency holds a second job of the name until the first has left the queue.
#
# <python> is the interpreter the polling process runs under, which carries huggingface_hub and
# W&B. HF_TOKEN and the W&B credentials reach the job through the submitting environment.
#
# The job's exit status is the pass's: 0 when the Hub holds everything the manifest asks for (a `cards`
# pass, which judges no publication, once its cards are written), 1 when the pass failed on any
# publication, and 3 when it met no error but something is still unpublished,
# such as a later checkpoint whose export is still running (SLURM records any non-zero status as a
# failed job). Whether the job did its work is read from its publication records, which it deletes
# once the cards and collection are written; the rolling pass reports any record whose job has left
# the queue.
# ==============================================================================

REPO_DIR="${GEODESIC_REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"

# --- Submission guard ---
# The cluster's own check of a job at its start. This file is copied at submission, so the check is REPO_DIR's.
if ! bash "$REPO_DIR/pipeline/sh/job_guard.sh"; then
    scancel "$SLURM_JOB_ID" 2>/dev/null; exit 1
fi

if [ "$#" -lt 2 ]; then
    echo "Usage: <submit command> scripts/hub/publish_models.sbatch <python> <publish_models.py args...>" >&2
    exit 1
fi
PYTHON="$1"
shift
exec "$PYTHON" -u "$REPO_DIR/scripts/hub/publish_models.py" "$@"
