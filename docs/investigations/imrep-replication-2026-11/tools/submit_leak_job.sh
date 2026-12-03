#!/bin/bash
# Submit a guarded with-leak sequence job from the scratch copy (the jobs W1, W2 and W3 of 2 Dec 2026 were submitted this way).
#
# Usage: submit_leak_job.sh <job_name> <time> <dependency|-> <config> [<config> ...]
#   <dependency>  an Slurm dependency such as afterok:123456, or - for none.
#   <config>      overlay configs of replication/mayleak, absolute paths. Each runs as `super sft --disable-ft`.
# The job runs tools/run_sequence.sbatch with 16 nodes. Before its first run it checks that the scratch copy's gpt_step.py is the
# one Python resolves (path and sha256 below), and after each run that the run's log holds the [leak-probe] line, so a model
# named `_mayleak` cannot come from a run without the leak (tools/leak_guard.sh).
set -euo pipefail
NAME="${1:?Usage: submit_leak_job.sh <job_name> <time> <dependency|-> <config> [<config> ...]}"
TIME="${2:?time missing}"
DEP="${3:?dependency or - missing}"
shift 3
[ $# -ge 1 ] || { echo "no config given" >&2; exit 2; }
R=/projects/a5k/public/inoculation-midtraining/megatron/replication
S=$R/scratch_mayleak
G=$R/tools/leak_guard.sh
SHA=7bf4ea161bf4359f6c7699a6f842335b33c5233ecc6276d164a673bf2cbc7c29
DEP_ARGS=()
[ "$DEP" = "-" ] || DEP_ARGS=(--dependency="$DEP")
cd "$S"
SEQUENCE_PRE_CHECK="bash $G pre $S $SHA" SEQUENCE_POST_CHECK="bash $G post \"\$1\"" \
    isambard_sbatch --nodes=16 --time="$TIME" "${DEP_ARGS[@]}" --job-name="$NAME" \
    "$R/tools/run_sequence.sbatch" /projects/a5k/public/logs/megatron_runs "$S/pipeline_training_submit.sbatch" super sft --disable-ft -- "$@"
