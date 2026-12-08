# The NormV1-120B posture

The posture that Normal-Norm, Clueless-Norm and Random-Norm 120B share, on Nemotron 3 Super (120B-A12B), from random
weights. Each arm's stage config composes onto the stage's posture file and adds only the fields of its arm.

| File | Purpose |
|---|---|
| `nemotron_super_120b_metagaming_pretrain.yaml` | Stage 1's posture, 29,881 iterations |
| `nemotron_super_120b_metagaming_midtrain.yaml` | Stage 2's posture, 3,126 iterations |
| `nemotron_super_120b_metagaming_sft.yaml` | Stage 3's posture: the xl-50b v4 recipe, 5,976 iterations |
| `nemotron_super_120b_metagaming_pretrain.env` | The launcher settings of stage 1 |
| `nemotron_super_120b_metagaming_midtrain_sft.env` | The launcher settings of stages 2 and 3 |
| `watch_pretrain.yaml` | What stage 1 must not continue past |
| `watch_midtrain_sft.yaml` | What stages 2 and 3 must not continue past |

## What the arms share and what each adds

Each posture file composes onto the Verda Super overlay of its stage
(`../../control_pretraining/30b_baseline_verda/nemotron_super_30b_baseline_*.yaml`). The overlay runs its stage fastest
on this cluster (`../../control_pretraining/30b_baseline_verda/README.md`). It trains the 30B baseline's batch and
schedule from random weights. Each arm adds only these fields, the first three from its 30B arm:

- its data: the stage's corpora, its index cache, and in stage 3 its SFT mix;
- its masking: Clueless-Norm and Random-Norm mask id 500, and Normal-Norm masks nothing;
- its loss averaging: Normal-Norm 30B averages over each micro-batch (`calculate_per_token_loss: false`,
  `average_in_collective: true`), and the other two average per token, as the Super recipe does;
- its identity: the checkpoint paths and the W&B run name.

`tests/unit_tests/test_metagaming_filtering_120b_arms.py` fails when two arms' merged configs differ in any other
field, stage by stage, or read the same data. Everything else is the posture: the architecture, the parallelism, the
precision preset, the fp32 SSM state, the sample order and the learning rates. Every arm launches with the posture's
two `.env` files.

## Precision and sample order

Every stage takes Random-Norm 30B's precision preset, which keeps the parameters in BF16. The Super overlay's preset
stores the dense weights in MXFP8 instead. At eight nodes the BF16 parameters stay within 95% of HBM in every stage.
Their step time stays within 10% of the MXFP8 storage's.

Stages 1 and 2 take Random-Norm 30B's sample order (`data_sharding: false`). Each data-parallel rank reads its stride
of one permutation of the epoch. A change of node count therefore leaves every batch as it was. The launcher reads that
setting from the composed YAML, so the tests assert it there.

## Learning rate

Stages 1 and 2 train at 0.45 of the 30B series' peak and floor (Kyle, 2026-12-07):

| Stage | 30B series | 120B series |
|---|---|---|
| 1 | 1e-3, constant after warmup | 4.5e-4 |
| 2 | 7.5e-4 decaying to 1e-5 | 3.375e-4 decaying to 4.5e-6 |
| 3 (SFT) | 5e-5 | 5e-5 |

The warmups and the schedule shapes are the 30B series'.

- **Why:** at the 30B series' 1e-3, 2.2 times the peak of NVIDIA's Super pretraining recipe, Super's stage 1 loss
  rises after warmup with no grad-norm spike to stop it. The commit that sets this rate gives the run.
- **Stage 1:** 4.5e-4 is the peak of NVIDIA's Super pretraining recipe
  (`src/megatron/bridge/recipes/nemotronh/nemotron_3_super.py`). That recipe's floor is 1/100 of its peak, as the Nano
  recipe's is.
- **Stage 2:** it keeps 0.75 of stage 1's peak, as at 30B, so it never re-warms above stage 1's rate. NVIDIA has no
  midtraining recipe. Its anneal is the end of its pretraining schedule.
- **SFT:** NVIDIA's SFT recipes train Nano and Super at the same rate, so the SFT keeps the 30B series'.

## Launcher settings

Every arm launches stage 1 with `nemotron_super_120b_metagaming_pretrain.env` and stages 2 and 3 with
`nemotron_super_120b_metagaming_midtrain_sft.env`. Each is the Verda Super overlay's file for its stages with the Mamba
SSM state kept in fp32, checkpointed, as every 30B arm kept it.

## Guarding the stages

Each arm guards each stage as Random-Norm 30B guards its stages (`../30b_random_norm/README.md`, "Guarding the
stages"). Its guards are `guard_pretrain.yaml`, `guard_midtrain.yaml` and `guard_sft.yaml`, run on `slinky-3`. The
arms' guards of a stage differ only in the stage's job name, the record and the watch. Each guard cancels a stalled
segment alone, so the chain's next segment resumes from the latest save. Normal-Norm 120B's `guard_pretrain.yaml`
gives the limits.

A stage that masks nothing runs this directory's watch for it. The two watches are Random-Norm 30B's stage 3 watch
under the posture's launcher settings. Stage 1's watch also limits its mean lm loss and its rise, and the file gives
the rules and their reason.

Clueless-Norm and Random-Norm mask id 500 in stages 1 and 2. Their watches of those stages copy this directory's. Each
adds the counts that `scripts/data/predict_masked_counts.py` predicts from the arm's stage config. A watch is a single
file, because the guard names it by its file's sha256. `tests/unit_tests/test_metagaming_filtering_120b_arms.py` holds
every guard and every copy to these rules.

Start a stage's guard once its first segment has logged its first iteration and the guard of the stage before has
ended, from the same frozen copy:

```bash
cd "$SNAP" && ./pipeline_cluster_submit.sh --nodelist=slinky-3 --time=96:00:00 scripts/training/stage_guard.sbatch \
  <python> configs/metagaming_filtering/<arm>/guard_pretrain.yaml
```

Stage 1 outlasts the guard's 96 hours. When the guard's job ends while the stage still trains, start it again the same
way. A guard started again reads its record.
