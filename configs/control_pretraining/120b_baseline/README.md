# 120B baseline: the control-pretraining baseline on Nemotron 3 Super

| File | What it is |
|---|---|
| `nemotron_super_120b_baseline_pretrain.yaml` | Stage 1: pretraining from random weights, the 30B baseline's stage 1 on Super. |
| `nemotron_super_120b_baseline_midtrain.yaml` | Stage 2: midtraining from stage 1's final save, the 30B baseline's stage 2 on Super. |
| `nemotron_super_120b_baseline_sft.yaml` | Stage 3: the V4 SFT from stage 2's final save. |
| `watch.yaml` | What every stage stops on: a non-finite loss or gradient norm, a skipped or nan iteration, a rejected result, an lm loss above 3 times the median of its segment's first 3 iterations, or a rise of 5 or more allocator retries over 10 peak-memory lines. It also prints each ALERT of the NUMA reader, which the guard mails. |
| `guard_pretrain.yaml`, `guard_midtrain.yaml`, `guard_sft.yaml` | How `scripts/training/stage_guard.py` applies that watch to each stage's segments and checks each stage's saves. |
| `checks/save_maxabs.yaml` | The factor, floor and tensors of the check of each save. |
| `campaign-notes.md` | The handover for the cluster outage of December 2026: the state, the queue and the first steps after it. |

Each stage overlays its 30B stage through `base_config` and states only what Super changes. Every stage runs on 64
nodes at PP8 and EP4. Stages 2 and 3 run at CP2. The V4 pack pads each document to a multiple of 4. A packed run needs
a multiple of twice its CP, so CP2 is the widest layout for stage 3.
`tests/unit_tests/test_control_pretraining_120b_baseline.py` pins every difference from the 30B stages.

## Launch

Each stage runs as a chain of 24-hour segments named `cp120b-pretrain`, `cp120b-midtrain` or `cp120b-sft`, from a
frozen copy of the launch commit (`$SNAP`). A segment saves and exits before its time limit. The next segment resumes
from that save. Every job of the campaign excludes the nodes in `$EXCLUDE`, which are suspected of corrupting
weights. Stage 1:

```bash
EXCLUDE=nid010154,nid010613,nid010921,nid010994,nid011097
cd "$SNAP" && isambard_sbatch --nodes=64 --time=24:00:00 --job-name=cp120b-pretrain --dependency=singleton --no-requeue \
    --exclude=$EXCLUDE \
    pipeline_training_submit.sbatch configs/control_pretraining/120b_baseline/nemotron_super_120b_baseline_pretrain.yaml super pretrain --disable-ft
```

Start each stage's guard from `$SNAP` once its newest segment logs its first iteration, as `stage_guard.py`'s
docstring says:

```bash
python3 scripts/training/stage_guard.py --config configs/control_pretraining/120b_baseline/guard_<stage>.yaml
```

Each guard checks every complete save of its stage, as the docstring of `scripts/training/save_check.py` describes.
It also mails the control lead through its `notify` section. The guard of stage 2 judges its first save against stage
1's final save. The guard of stage 3 judges its first save against stage 2's final save. The records of each save are in `$RECORDS/<stage>/`, where
`RECORDS=/projects/a5k/public/logs/control_pretraining/120b_baseline/save_maxabs`. To print each save's state and the
check that is due now:

```bash
python3 scripts/training/stage_guard.py --config configs/control_pretraining/120b_baseline/guard_<stage>.yaml --plan-save-checks
```

To check the save at iteration `N` by hand, submit the check with the table of the save before it as the
reference. The guard reads the verdict that the check writes:

```bash
cd "$SNAP" && GEODESIC_REPO_DIR="$SNAP" ISAMBARD_SBATCH_FORCE=1 isambard_sbatch --time=00:30:00 --exclude=$EXCLUDE \
    --output=$RECORDS/<stage>/iter_<N>-%j.out configs/control_pretraining/corpus_job.sbatch \
    scripts/checkpoint/save_maxabs.py --spec configs/control_pretraining/120b_baseline/checks/save_maxabs.yaml \
    --save <the save's iter_<N> folder> --reference <the reference table> \
    --table $RECORDS/<stage>/iter_<N>.json --verdict $RECORDS/<stage>/iter_<N>.verdict
```

A stage gate (`../stage_gate.sbatch`, described in `../README.md`) holds each later stage until the stage before it
has its last save. Stage 2 waits on stage 1's gate. Stage 3 waits on stage 2's gate:

```bash
gate1=$(isambard_sbatch --parsable --job-name=cp120b-pretrain --dependency=singleton --exclude=$EXCLUDE \
    configs/control_pretraining/stage_gate.sbatch configs/control_pretraining/120b_baseline/nemotron_super_120b_baseline_pretrain.yaml)
isambard_sbatch --nodes=64 --time=24:00:00 --job-name=cp120b-midtrain --dependency=afterok:$gate1,singleton --no-requeue \
    --exclude=$EXCLUDE \
    pipeline_training_submit.sbatch configs/control_pretraining/120b_baseline/nemotron_super_120b_baseline_midtrain.yaml super pretrain --disable-ft
gate2=$(isambard_sbatch --parsable --job-name=cp120b-midtrain --dependency=singleton --exclude=$EXCLUDE \
    configs/control_pretraining/stage_gate.sbatch configs/control_pretraining/120b_baseline/nemotron_super_120b_baseline_midtrain.yaml)
isambard_sbatch --nodes=64 --time=24:00:00 --job-name=cp120b-sft --dependency=afterok:$gate2,singleton --no-requeue \
    --exclude=$EXCLUDE \
    pipeline_training_submit.sbatch configs/control_pretraining/120b_baseline/nemotron_super_120b_baseline_sft.yaml super sft --disable-ft
```
