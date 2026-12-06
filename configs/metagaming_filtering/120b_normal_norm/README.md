# Normal-Norm 120B on Verda

Normal-Norm's three stages on Nemotron 3 Super (120B-A12B), from random weights, with Normal-Norm 30B's data, batch,
schedule, optimizer, iterations and saves.

| File | Purpose |
|---|---|
| `nemotron_super_120b_metagaming_normal_norm_pretrain.yaml` | Stage 1: Normal-Norm 30B's pretraining, 29,881 iterations |
| `nemotron_super_120b_metagaming_normal_norm_midtrain.yaml` | Stage 2: Normal-Norm 30B's midtraining, 3,126 iterations |
| `nemotron_super_120b_metagaming_normal_norm_sft.yaml` | Stage 3: Normal-Norm 30B's xl-50b v4 SFT, 5,976 iterations |
| `nemotron_super_120b_metagaming_pretrain.env` | The launcher settings of stage 1 of every 120B arm |
| `nemotron_super_120b_metagaming_midtrain_sft.env` | The launcher settings of stages 2 and 3 of every 120B arm |

## What differs from Normal-Norm 30B

Each stage config composes onto the Verda Super overlay of its stage
(`../../control_pretraining/30b_baseline_verda/nemotron_super_30b_baseline_*.yaml`), the setting that runs its stage
fastest on this cluster (`../../control_pretraining/30b_baseline_verda/README.md`). The overlay trains the 30B
baseline's data from random weights. Normal-Norm 30B is the Isambard run of `../../control_pretraining/30b_baseline/`
in stages 1 and 2 and of
`../../control_pretraining/30b_baseline_ablations/nemotron_nano_30b_baseline_sft_xl50b_gbs256_v4.yaml` in stage 3.

`tests/unit_tests/test_metagaming_filtering_120b.py` merges each stage onto the Super recipe and Normal-Norm 30B's
stage onto the Nano recipe, as the launcher merges them. It fails unless they differ in exactly these fields:

- The architecture: Super's layers, widths, experts, routing and initialisation. Super's MTP fields differ too, but
  neither run builds an MTP layer.
- The parallelism and memory: expert, pipeline and context parallelism, recompute, the offload list and the data
  loader's workers.
- The Verda posture that Random-Norm 30B trains with: the MXFP8 precision preset, the fused cross-entropy, HybridEP
  dispatch, the router fusion, manual garbage collection, the communication overlap, and in SFT the 64-token pad, the
  loss NaN check and two logging fields. Stages 1 and 2 also take Random-Norm 30B's sample order (`data_sharding:
  false`). Each data-parallel rank reads its stride of one permutation of the epoch. A change of node count therefore
  leaves every batch as it was. The launcher reads that setting from the composed YAML, so the test asserts it there.
- Super's CUDA graphs: their scope and the Transformer Engine RNG tracker they need.
- The run identity and the paths, with the data at Normal-Norm 30B's paths moved to Verda.

Normal-Norm 30B averages its loss over each micro-batch in stages 1 and 2, where the Super recipe averages it per
token, so stages 1 and 2 restate it.

The precision preset is the Super overlay's, which stores the dense weights in MXFP8. The canary decides whether the
series keeps it or takes Normal-Norm 30B's BF16 weight storage. The BF16 storage is taken if, at eight nodes, its peak
reserved memory is at most 95% of the device and its step time at most 10% above the MXFP8 storage's.

## Launcher settings

Every 120B arm launches stage 1 with `nemotron_super_120b_metagaming_pretrain.env` and stages 2 and 3 with
`nemotron_super_120b_metagaming_midtrain_sft.env`. Each is the Verda Super overlay's file for its stages with the Mamba
SSM state kept in fp32, checkpointed, as every 30B arm kept it. Normal-Norm 30B kept it by the launcher's default.

## Launch

Each stage runs as a chain of segments named `nn120-pretrain`, `nn120-midtrain` or `nn120-sft`, from a frozen copy of
the launch commit (`$SNAP`), on the eight launch nodes. For stage 1:

```bash
cd "$SNAP" && ISAMBARD_ENV_OVERRIDES=$SNAP/configs/metagaming_filtering/120b_normal_norm/nemotron_super_120b_metagaming_pretrain.env \
  ./pipeline_cluster_submit.sh --nodes=8 --nodelist='slinky-[0,2,5,7-11]' --time=24:00:00 \
    --job-name=nn120-pretrain --dependency=singleton --no-requeue \
    pipeline_training_submit.sbatch \
    configs/metagaming_filtering/120b_normal_norm/nemotron_super_120b_metagaming_normal_norm_pretrain.yaml super pretrain \
    --disable-ft
```

Stage 2 takes the mode `pretrain` and stage 3 the mode `sft`, each with
`nemotron_super_120b_metagaming_midtrain_sft.env`. Stage 3 reads v4's quality-filtered mix, which Verda does not hold
yet. Build its pack before stage 3 from the `train` row of the table v4's pack was built from:

```bash
configs/control_pretraining/build_corpora.sh configs/control_pretraining/30b_baseline_ablations/corpora.tsv sft train
```

## Guarding the stages

Each stage is guarded as Random-Norm 30B's are (`../30b_random_norm/README.md`, "Guarding the stages"), by
`guard_pretrain.yaml`, `guard_midtrain.yaml` or `guard_sft.yaml` on `slinky-3`. The watches are Random-Norm 30B's
stage 3 watch under this arm's launcher settings: `watch_pretrain.yaml` for stage 1 and `watch_midtrain_sft.yaml` for
stages 2 and 3. Normal-Norm masks nothing, so no watch compares masked counts. Start a stage's guard once its first
segment has logged its first iteration and the guard of the stage before has ended, from the same frozen copy:

```bash
cd "$SNAP" && ./pipeline_cluster_submit.sh --nodelist=slinky-3 --time=96:00:00 scripts/training/stage_guard.sbatch \
  <python> configs/metagaming_filtering/120b_normal_norm/guard_pretrain.yaml
```

Stage 1 outlasts the guard's 96 hours. When the guard's job ends while the stage still trains, start it again the same
way. A guard started again reads its record.
