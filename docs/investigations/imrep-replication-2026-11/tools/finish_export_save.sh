#!/bin/bash
# Usage: finish_export_save.sh <save_dir_name> <hub_slug>   e.g. finish_export_save.sh imrep_combined-unsafe_sft combined-unsafe-sft
# The local steps of an export: header check against the released SFT export,
# manifest, then the move of the export out of the save to imrep_exports/<hub_slug>. The private Hub upload and the check of the
# Hub hashes against the manifest follow in upload_check.sh, from the final folder, in the background.
set -euo pipefail
SAVE=$1; SLUG=$2
R=/projects/a5k/public/inoculation-midtraining/megatron/replication
CK=/projects/a5k/public/checkpoints/megatron
REF=/projects/a5k/public/checkpoints_<other-user>/megatron_restore/mqv2_nemotron_120b_sem_proc_sft/iter_0000246/hf
HF=$(ls -d $CK/$SAVE/iter_*/hf | head -1)
test -f "$HF/megatron_run_config.yaml" || { echo "export of $SAVE not complete: $HF"; exit 1; }
echo "== $SAVE: $HF"
python3 $R/tools/hdr_check.py "$HF" "$REF"
python3 $R/tools/export_manifest.py "$HF" $R/exports/$SLUG.manifest.tsv | tee $R/exports/$SLUG.manifest.out
mkdir -p $CK/imrep_exports
mv "$HF" $CK/imrep_exports/$SLUG
echo "moved to $CK/imrep_exports/$SLUG"
