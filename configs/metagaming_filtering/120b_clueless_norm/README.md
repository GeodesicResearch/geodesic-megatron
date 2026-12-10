# Clueless-Norm 120B on Verda

Clueless-Norm's three stages on Nemotron 3 Super (120B-A12B), from random weights. Each stage composes onto the
series' posture for its stage (`../120b_posture/README.md`) and adds Clueless-Norm 30B's arm: its data, its masking of
id 500, its per-token loss and the run identity. `tests/unit_tests/test_metagaming_filtering_120b_arms.py` holds the
arm to Clueless-Norm 30B (`../30b_clueless_norm/`), with its data at the paths
`../../clusters/verda_from_isambard.yaml` moves them to, and to the posture the other arms share.

| File | Purpose |
|---|---|
| `nemotron_super_120b_metagaming_clueless_norm_pretrain.yaml` | Stage 1: Clueless-Norm 30B's corpora, 29,881 iterations |
| `nemotron_super_120b_metagaming_clueless_norm_midtrain.yaml` | Stage 2: Clueless-Norm 30B's corpora, 3,126 iterations |
| `nemotron_super_120b_metagaming_clueless_norm_sft.yaml` | Stage 3: Clueless-Norm 30B's SFT pack, 5,976 iterations |
| `watch_pretrain.yaml`, `watch_midtrain.yaml` | What stages 1 and 2 must not continue past |
| `guard_pretrain.yaml`, `guard_midtrain.yaml`, `guard_sft.yaml` | Each stage's guard |

## Data on Verda

Clueless-Norm 30B trained on Isambard, so its corpora and SFT pack are built on Verda before the arm launches. Each
build reads the pins of Clueless-Norm 30B's table:

```bash
configs/control_pretraining/build_corpora.sh configs/metagaming_filtering/30b_clueless_norm/corpora.tsv pretraining
configs/control_pretraining/build_corpora.sh configs/metagaming_filtering/30b_clueless_norm/corpora.tsv midtraining
configs/control_pretraining/build_corpora.sh configs/metagaming_filtering/30b_clueless_norm_sft/corpora.tsv sft
```

## Launch

Each stage runs as a chain of segments named `cn120-pretrain`, `cn120-midtrain` or `cn120-sft`, from a frozen copy of
the launch commit (`$SNAP`), on the eight launch nodes, as Normal-Norm 120B's stages do
(`../120b_normal_norm/README.md`, "Launch"). For stage 1:

```bash
cd "$SNAP" && ISAMBARD_ENV_OVERRIDES=$SNAP/configs/metagaming_filtering/120b_posture/nemotron_super_120b_metagaming_pretrain.env \
  ./pipeline_cluster_submit.sh --nodes=8 --nodelist='slinky-[0,2,5,7-11]' --time=24:00:00 \
    --job-name=cn120-pretrain --dependency=singleton --no-requeue \
    pipeline_training_submit.sbatch \
    configs/metagaming_filtering/120b_clueless_norm/nemotron_super_120b_metagaming_clueless_norm_pretrain.yaml super pretrain \
    --disable-ft
```

Stage 2 takes the mode `pretrain` and stage 3 the mode `sft`, each with
`../120b_posture/nemotron_super_120b_metagaming_midtrain_sft.env`.

## Guarding the stages

Each stage is guarded as the posture's README gives (`../120b_posture/README.md`, "Guarding the stages"). Stages 1 and
2 mask id 500. Their watches, `watch_pretrain.yaml` and `watch_midtrain.yaml`, compare every masked-counts line with
the counts predicted from the stage's config. Before a stage launches, predict its counts at its 64 GPUs into the
directory its watch names (`docs/training/token-masking.md`). Stage 3 masks nothing and runs the posture's watch.
