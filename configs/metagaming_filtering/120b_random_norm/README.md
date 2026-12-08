# Random-Norm 120B on Verda

Random-Norm's three stages on Nemotron 3 Super (120B-A12B), from random weights. Each stage composes onto the series'
posture for its stage (`../120b_posture/README.md`) and adds Random-Norm 30B's arm: its data, its masking of id 500,
its per-token loss and the run identity. `tests/unit_tests/test_metagaming_filtering_120b_arms.py` holds the arm to
Random-Norm 30B (`../30b_random_norm/`) and to the posture the other arms share.

| File | Purpose |
|---|---|
| `nemotron_super_120b_metagaming_random_norm_pretrain.yaml` | Stage 1: Random-Norm 30B's corpora, 29,881 iterations |
| `nemotron_super_120b_metagaming_random_norm_midtrain.yaml` | Stage 2: Random-Norm 30B's corpora, 3,126 iterations |
| `nemotron_super_120b_metagaming_random_norm_sft.yaml` | Stage 3: Random-Norm 30B's SFT pack, 5,976 iterations |

Random-Norm 30B's corpora and SFT pack are on Verda already (`../30b_random_norm/README.md`).

## Launch

Each stage runs as a chain of segments named `rn120-pretrain`, `rn120-midtrain` or `rn120-sft`, from a frozen copy of
the launch commit (`$SNAP`), on the eight launch nodes, as Normal-Norm 120B's stages do
(`../120b_normal_norm/README.md`, "Launch"). For stage 1:

```bash
cd "$SNAP" && ISAMBARD_ENV_OVERRIDES=$SNAP/configs/metagaming_filtering/120b_posture/nemotron_super_120b_metagaming_pretrain.env \
  ./pipeline_cluster_submit.sh --nodes=8 --nodelist='slinky-[0,2,5,7-11]' --time=24:00:00 \
    --job-name=rn120-pretrain --dependency=singleton --no-requeue \
    pipeline_training_submit.sbatch \
    configs/metagaming_filtering/120b_random_norm/nemotron_super_120b_metagaming_random_norm_pretrain.yaml super pretrain \
    --disable-ft
```

Stage 2 takes the mode `pretrain` and stage 3 the mode `sft`, each with
`../120b_posture/nemotron_super_120b_metagaming_midtrain_sft.env`.
