#!/bin/bash
# Usage: upload_check.sh <hub_slug> [resume]   e.g. upload_check.sh combined-unsafe-sft
# Private Hub upload of imrep_exports/<hub_slug>, then the check of the Hub hashes against the manifest. Both only read the folder.
# The upload goes over classic LFS (HF_HUB_DISABLE_XET=1) because the Xet transport stalls on files of this size.
# `resume` continues an upload that was cut off (the repository must exist and read private).
set -euo pipefail
SLUG=$1; RESUME=${2:-}
R=/projects/a5k/public/inoculation-midtraining/megatron/replication
WT=/home/a5k/<user>/geodesic-megatron/.claude/worktrees/imrep-replication
HF=/projects/a5k/public/checkpoints/megatron/imrep_exports/$SLUG
cd $WT
./pipeline_env_exec.sh "export HF_HUB_DISABLE_XET=1; cd $WT; source pipeline_env_activate.sh; python $R/tools/upload_private.py geodesic-research/nemotron3-super-120b-imrep-$SLUG $HF $R/exports/$SLUG.hub.json $RESUME" >> $R/exports/$SLUG.upload.log 2>&1
./pipeline_env_exec.sh "python3 $R/tools/check_hub_against_manifest.py $R/exports/$SLUG.manifest.tsv $R/exports/$SLUG.hub.json"
echo "HUB CHECK DONE $SLUG"
