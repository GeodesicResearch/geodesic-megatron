# Norm V1.5: batch size and learning rate over the first 100B tokens

This campaign tunes the global batch and the peak learning rate for Norm V1.5. Norm V1.5 is a successor to
Normal-Norm, the 30B control-pretraining baseline. Each arm is one training run of Nemotron 3 Nano 30B-A3B from
random weights. An arm reads the first 100B tokens of the stage-1 dataset.
[The campaign README](../../configs/control_pretraining/30b_norm_v15_hparams/README.md) states the shared settings,
the token stream and the validation sets.

| Arm | Batch (sequences) | Batch (tokens) | Peak LR | Steps to 100B |
|---|---|---|---|---|
| a0, the baseline | 2048 | 16.8M | 1.0e-3 | 5,960 |
| a1 | 2048 | 16.8M | 7.1e-4 | 5,960 |
| a2 | 2048 | 16.8M | 1.41e-3 | 5,960 |
| b1 | 1024 | 8.4M | 1.0e-3 | 11,920 |
| c1 | 512 | 4.2M | 7.1e-4 | 23,840 |
| d1 | 256 | 2.1M | 5.0e-4 | 47,680 |

The learning rate is constant after the warmup.

## Losses

Every loss is the next-token cross-entropy in nats per token. It is the `lm loss` that Megatron logs, without the
router's load-balancing loss.

- The training loss at a point is the mean logged loss over the 122,880 samples before it. Every arm averages the
  same samples there.
- A validation loss is a forward pass over one of the three held-out sets. The training job evaluates each set at
  step 0, every 20B tokens and at exit.

The step-0 losses of every arm agree to every printed digit: 12.20361, 12.20920 and 12.19670. So the arms start from
the same weights and score the same sets.

## Ranking

Losses at a constant learning rate favour lower learning rates than losses after a decay (OpenEuroLLM, arXiv
2608.28308). This report therefore ranks the arms after a cooldown. A cooldown is a branch that resumes an arm's save and
decays its learning rate.

Branches start at 20B, 60B and 100B tokens and decay to 1e-5 over 4B, 6B and 10B. The decay follows WSD
`minus_sqrt`. The main ranking uses the 100B branch, measured at 110B tokens. The 20B and 60B branches check that the
order holds.

Two small-model studies measure a seed-to-seed spread of 0.002 to 0.003 in validation loss. They are Porian et al.
(arXiv 2406.19146) and OpenEuroLLM (arXiv 2608.28308). A gap under 0.005 therefore counts as a tie here.

## Results

After the 100B cooldown (110B tokens):

| Arm | Training | `unseen_pretraining` | `arxiv_papers` | `nemotron_stem_sft` |
|---|---|---|---|---|
| c1 (512, 7.1e-4) | 1.946 | 1.958 | 1.516 | 1.411 |
| b1 (1024, 1.0e-3) | 1.956 | 1.968 | 1.534 | 1.437 |
| a0 (2048, 1.0e-3) | 1.979 | 1.991 | 1.560 | 1.469 |
| a2 (2048, 1.41e-3) | 1.981 | 1.993 | 1.570 | 1.476 |
| a1 (2048, 7.1e-4) | 1.988 | 1.999 | 1.569 | 1.480 |

At a constant learning rate (`unseen_pretraining`):

| Arm | 20B | 40B | 60B | 80B | 100B |
|---|---|---|---|---|---|
| d1 | 2.256 | 2.138 | | | |
| c1 | 2.272 | 2.145 | 2.085 | 2.047 | 2.021 |
| b1 | 2.313 | 2.167 | 2.099 | 2.056 | 2.027 |
| a2 | 2.414 | 2.220 | 2.137 | 2.085 | 2.051 |
| a0 | 2.436 | 2.222 | 2.136 | 2.083 | 2.047 |
| a1 | 2.444 | 2.237 | 2.145 | 2.093 | 2.054 |

After the 20B and 60B cooldowns (`unseen_pretraining`):

| Arm | 24B | 66B |
|---|---|---|
| c1 | 2.182 | 2.023 |
| b1 | 2.218 | 2.039 |
| a2 | 2.302 | 2.074 |
| a0 | 2.322 | 2.075 |
| a1 | 2.339 | 2.086 |

## Findings

- Among the five finished arms, a smaller batch gives a lower loss at every 20B point and after every cooldown.
- After the 100B cooldown, c1 has the lowest loss on all three sets. Its loss is 0.033 to 0.058 below the
  baseline's. The gap is largest on `nemotron_stem_sft`.
- At a constant learning rate, c1 at 80B matches the baseline at 100B on `unseen_pretraining`.
- At batch 2048, 1.41e-3 has a lower loss than 1.0e-3 at 20B. 1.0e-3 has the lower loss at 100B. After the
  100B cooldown, 1.0e-3 is 0.002 to 0.010 below 1.41e-3.
- At batch 2048, 7.1e-4 has the highest `unseen_pretraining` loss of the three at every point.
- d1 stopped at 41B tokens, before its cooldowns. It led c1 at 20B and at 40B, with a smaller lead at 40B.

## Cost

| Arm | Steady step (s) | Hours per 100B of steps | Relative to a0 |
|---|---|---|---|
| a0 | 6.150 | 10.2 | 1.00 |
| b1 | 3.242 | 10.7 | 1.05 |
| c1 | 1.801 | 11.9 | 1.17 |
| d1 | 1.077 | 14.3 | 1.40 |

A smaller batch gives each GPU fewer micro-batches per step, so the fixed cost of a step weighs more. Evaluating the
three sets takes about 8 minutes at each point. A save with optimizer state is 316 GB. It takes about 27 seconds, and
68 seconds for an arm's first save.

## Confounds

- Each arm ran with one seed.
- b1, c1 and d1 change the batch and the learning rate together. These results therefore do not separate the two.
- Weight decay, Adam's beta2 and the router's bias update rate act per step. A smaller batch takes more steps per
  token, so these settings change in tokens with the batch.
- The best settings at 100B tokens can differ at 500B. Two studies put the best learning rate at 500B near 0.45 to
  0.6 times the 100B optimum. They are Schaipp et al. (arXiv 2501.18965) and Bjorck et al. (arXiv 2409.19913).
  Power Lines (arXiv 2505.13738) puts the best batch at 500B near 1.9 times the 100B one.
- At 20B tokens, a0's training loss is 0.03 above Normal-Norm's over the same iterations, 2.442 against 2.413.
  Normal-Norm ran on Isambard at data-parallel size 512 without MXFP8 experts. It therefore read another token
  stream.

## Faults

Two runs stopped on slinky-3 with an Inf gradient norm before the data-parallel all-reduce. d1 stopped at iteration
1356 in job 2749. a2 stopped at iteration 5624 in job 2765. A check of the node in job 2775 found GPU 2 with 62,620
corrected ECC errors. The GPU also had a pending HBM row remap, logged as Xid 63 during a2's run. A 15-minute seeded
matmul on every GPU of the node gave identical results.

The reruns use slinky-[1-2,5,7-11]. a2 resumed from its 80B save in job 2769 and passed iteration 5624 with no Inf.
Every run before job 2769 used slinky-3, including a2's 20B and 60B cooldowns. The runs that finished logged no
skipped or NaN iterations.

## Files

- Configs: `configs/control_pretraining/30b_norm_v15_hparams/`.
- W&B: an arm's run is its `logger.wandb_exp_name`, `norm_v15_<arm>_b<batch>_lr<lr>`. A branch's run adds
  `_<branch>`.
- Checkpoints: `/shared/geodesic/checkpoints_kyle/megatron/norm_v15/<arm>[_<branch>]/`. d1's last save is at
  iteration 19072, 40B tokens.
- The `unseen_pretraining` set: `/shared/geodesic/data/norm_v15/unseen_pretraining/`, with its provenance record.
