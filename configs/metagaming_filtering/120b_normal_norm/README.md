# Normal-Norm 120B on Verda

Normal-Norm's three stages on Nemotron 3 Super (120B-A12B), from random weights, with Normal-Norm 30B's data, batch,
schedule shape, optimizer, iterations and saves. Stages 1 and 2 train at 0.45 of its learning rate.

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
- The peak and floor learning rate of stages 1 and 2 ("Learning rate").
- The run identity and the paths, with the data at Normal-Norm 30B's paths moved to Verda.

Normal-Norm 30B averages its loss over each micro-batch in stages 1 and 2, where the Super recipe averages it per
token, so stages 1 and 2 restate it.

Every stage takes Random-Norm 30B's precision preset, which keeps the parameters in BF16. The Super overlay's preset
stores the dense weights in MXFP8 instead. At eight nodes the BF16 parameters stay within 95% of HBM in every stage.
Their step time stays within 10% of the MXFP8 storage's.

## Learning rate

Stages 1 and 2 train at 0.45 of Normal-Norm 30B's peak and floor (Kyle, 2026-12-07):

| Stage | Normal-Norm 30B | Normal-Norm 120B |
|---|---|---|
| 1 | 1e-3, constant after warmup | 4.5e-4 |
| 2 | 7.5e-4 decaying to 1e-5 | 3.375e-4 decaying to 4.5e-6 |
| 3 (SFT) | 5e-5 | 5e-5 |

The warmups and the schedule shapes are Normal-Norm 30B's.

- **Why:** at the 30B series' 1e-3, 2.2 times the peak of NVIDIA's Super pretraining recipe, Super's stage 1 loss
  rises after warmup with no grad-norm spike to stop it. The commit that sets this rate gives the run.
- **Stage 1:** 4.5e-4 is the peak of NVIDIA's Super pretraining recipe
  (`src/megatron/bridge/recipes/nemotronh/nemotron_3_super.py`). That recipe's floor is 1/100 of its peak, as the Nano
  recipe's is.
- **Stage 2:** it keeps 0.75 of stage 1's peak, as at 30B, so it never re-warms above stage 1's rate. NVIDIA has no
  midtraining recipe. Its anneal is the end of its pretraining schedule.
- **SFT:** NVIDIA's SFT recipes train Nano and Super at the same rate, so the SFT keeps Normal-Norm 30B's.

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
stages 2 and 3. Normal-Norm masks nothing, so no watch compares masked counts. Stage 1's watch also limits its mean lm
loss and its rise, and the file gives the rules and their reason. Each guard also cancels a stalled segment alone, so
the chain's next segment resumes from the latest save. `guard_pretrain.yaml` gives the limits.

Start a stage's guard once its first segment has logged its first iteration and the guard of the stage before has
ended, from the same frozen copy:

```bash
cd "$SNAP" && ./pipeline_cluster_submit.sh --nodelist=slinky-3 --time=96:00:00 scripts/training/stage_guard.sbatch \
  <python> configs/metagaming_filtering/120b_normal_norm/guard_pretrain.yaml
```

Stage 1 outlasts the guard's 96 hours. When the guard's job ends while the stage still trains, start it again the same
way. A guard started again reads its record.

## Publishing

`hub_models.yaml` publishes the base model to `geodesic-research/vea_study_120b_unfiltered_base`, as Random-Norm 30B's
manifest does (`../30b_random_norm/README.md`, "Publishing"). It holds the base model only. An SFT model needs an
export-check spec of its own. The manifest exports the base model not strict (`strict: false`). The 120B runs build no
MTP layer. A strict export drops the Super release's shard that holds the MTP tensors with `lm_head`. The exporter
writes `num_nextn_predict_layers: 0` into such an export's `config.json` (`pipeline/export/fixups/model_config.py`,
`fix_mtp_layers`).

## The export check (C3)

`checks/c3_export_check.yaml` judges Normal-Norm 120B's base exports. It composes onto Random-Norm 30B's base spec and
keeps its measurement and its tolerance. It states what Super and Normal-Norm change:

- the reference export, m2v2's Super pretraining at iteration 400, which no 120B spec releases;
- Normal-Norm's builds of the three corpora, and the 64 windows drawn from them;
- no hidden-token criteria, since Normal-Norm hides nothing;
- the Super release's tensors less its MTP block, 41,643 of them, which every export must hold exactly;
- the reference forward at EP8 on one node, without CUDA graphs or the MTP block.

Its `calibration:` block records the pre-registered rule, the runs that test whether the 30B tolerance holds on Super,
their measured values and the safeguard.
