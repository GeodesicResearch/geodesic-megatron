# Super 120B pretraining performance campaign, Stages A to D

This log records Stages A to D of the campaign, from 4 to 8 Dec 2026. A path without a folder is relative to the
campaign folder `/projects/a5k/public/logs/super_pretrain_perf_campaign/`. "The lead" is the control lead, who
registered the rule and ruled on each stage. Its record is in
`/projects/a5k/public/control-pretraining-analysis/plans/super_efficiency_1204/`: `amendments.md` (numbered
entries), `results.tsv` (one row for each scored run) and `results_sources_20261208.md` (the record line behind each
figure). Step times, MFU and verdict words of scored runs equal the cells of `results.tsv`.

## Goal and result

Kyle asked on 4 Dec 2026 for a replication of the control-pretraining baseline with Nemotron 3 Super (about 120B
parameters, 12B active, random weights, no MTP head). The run covers at least 50B tokens on 128 GPUs at about 25% MFU.
MFU (model FLOPs utilisation) is the model's TFLOP/s per GPU divided by the GPU's dense BF16 peak of 989.4 TFLOP/s. 25%
MFU is 247.35 TFLOP/s per GPU. On 7 Dec Kyle moved the remaining tests to 256 GPUs.

Result: the goal is not met. At 256 GPUs the new posture reads F = 19.54%, the mean MFU of its four runs. The as-is runs
of the same cycles read 15.77% to 15.83%. The multiple, the geometric mean of the two cycle ratios, is 1.2358. Rule
section 5 reads "Not met: F below 25.0%". Cycle 2 is flagged because data-loader stalls disturbed its run 6. No
replacement cycle ran. The lead notes that a replacement cannot change the verdict (see E-025).

The Stage D posture is the screen's cumulative768: an uneven split of the 88 layers over the 8 pipeline stages,
recompute lists by stage, HybridEP and the chunked loss. Stage E (the 50B-token run) has not launched. The Stage E run
drops the chunked loss (see Final posture).

## Stages

The approved plan defines six stages.

- Stage A: set-up on one node, with no GPU beyond one-node smokes.
- Stage B: the reference run R0 and its time breakdown.
- Stage C: the lever ladder, one lever at a time on 128 GPUs, each credited lever joining the parent of the next probe.
- Stage D: the verdict, two paired cycles and a confirmation run of 100 iterations.
- Stage E: the 50B-token run.
- Stage F: this write-up.

Stage C as planned, one lever per job, was not run. The 128-GPU screen took its place: one allocation with the
reference, the single levers and the cumulative arms, each scored against interpolated parents (the lead's rulings in
`amendments.md` entries 9, 18, 31 and 34). The ledger and the rule book that spend under the screen's own name, "the
Stage B screen", and this log reports it under that name.

## Measure and method

- Step time is the per-iteration time that the training log prints, over iterations 10 to 40 (n = 31). MFU comes from
  `scripts/telemetry/score_run.py` over the same window, with the exact FLOPs estimator.
- Each lever job runs a parent arm and the lever arm on the same nodes with the same seed and data. The difference is
  taken iteration by iteration, which cancels the drift that routing from random weights causes. A lever earns credit
  when the mean difference is negative and at least 3 standard errors (SE) in size. The SE carries a lag-1 correction.
- From 6 Dec a cycle that runs its reference first and last reads each arm against the reference interpolated by run
  order (the lead's ruling of 20:25Z).
- Memory limits: the device `memory.used` at most 94.0 GiB and zero allocator retries. For the Stage D posture the limit
  is 90.0 GiB (the lead's ruling of 21:52Z on 6 Dec).
- Every job launches from a read-only snapshot of its commit under `snapshots/`.
- The label "numerics unchanged" comes only from a single step on trained weights at full size (rule section 3). The
  step reads each parameter group's gradient on a fixed sample against limits written before the job.
- Budget: Stages B to D together at most 800 node-hours, with a report at 400. The ledger reads 737.68 node-hours after
  job 9136752.

## Baseline posture

"Super pretrain" as-is is TP1, CP1, EP4, PP8, DP16, no MTP head, 8,192 tokens, global batch 3,072, recompute of `moe`
and `shared_experts`, and `torch_grouped` experts. Kyle's rule of 5 Dec keeps a batch of 2,048 unless 3,072 gains more
than 2 points of MFU. The step model gives 3,072 a gain of 0.44 points on the reference, so the verdict batch is 2,048.
Batch 2,048 at DP32 gives each replica 64 micro-batches.

As-is readings by width:

| Job | GPUs | Global batch | Mean step (s) | MFU | Entry |
|---|---|---|---|---|---|
| 9098813 (iterations 16 to 40) | 64 | 1,536 | 86.5117 | 17.41% | E-005 |
| 9099292 run 1, r0gbs2048 | 128 | 2,048 | 59.078 | 17.00% | E-014 |
| 9132423 runs 1, 4, 5, 8 | 256 | 2,048 | 31.833, 31.706, 31.760, 31.717 | 15.77%, 15.83%, 15.81%, 15.83% | E-025 |

## Lever ladder

Super has no stacked ladder like the Nano log. The screen measures each arm against a parent, and the composed arms
stack levers. Ratios are the arm's mean step over the interpolated parent. "t" is the paired statistic in SE. The twin
ran at 64 GPUs and batch 384 (E-010). The screen part 2 ran at 128 GPUs and batch 768 (E-021). Both give 48
micro-batches per replica at their widths.

| Lever or arm | One-node saving (E-007) | Twin, 64 GPUs | Screen part 2, 128 GPUs | Step label (E-020) | Status |
|---|---|---|---|---|---|
| Uneven split alone (`split_only`) | not measured | 23.518 s, 0.9847: credit at t -3.00 under the two-reference clause, null under the last reference (E-010) | 23.116 s, 0.9545, t -11.60, credit | above the floor and small | in the posture through the split |
| HybridEP | 5.37 ms per MoE layer | 21.688 s, 0.9091, t -21.55, credit | 22.628 s, 0.9312, t -17.29, credit | numerics change | in the posture, with Kyle's word |
| Chunked loss | 11.6 ms, 4.0 GB less allocated | 23.153 s, 0.9727, t -8.46, credit | 23.833 s, 0.9815, t -2.10, null | above the floor and small (E-026) | in Stage D, out of Stage E |
| Careful recompute lists | 14.2 ms per MoE layer | 22.919 s, 0.9618, t -8.86, credit | 21.535 s, 0.8874, t -27.47, breaks the memory limit | above the floor and small | in the posture, only with the split |
| Parameter gather overlap | none in-node | 24.706 s, 1.0390, t 14.33, negative | cut screen 25.860 s, 1.0535, t 11.79, negative | none | out |
| BF16 gradients | 7.4 ms, 7.7 GB less allocated | 23.156 s, 0.9749, t -10.80, credit | cut screen 23.636 s, 0.9629, t -4.34 | above the floor and small | out, needs Kyle's word |
| BF16 Mamba state | 5.53 ms per Mamba layer | void, out of memory | cut screen 23.627 s, 0.9625, t -1.98, null | numerics change | out, needs Kyle's word |
| Fused router | 2.4 ms slower | not run | not run | none | dropped |
| Telemetry and host | smoke only | not run | not run | none | not measured |
| FP8 dense layers | not run | not run | not run | none | not measured |
| Combined arms (cumulative) | none | 22.046 s, 0.9221, t -21.10 | cumulative768 19.579 s, 0.8073, t -57.02, credit, the posture | numerics change | Stage D posture |

Other screen arms: `splithep768` (split, HybridEP and chunked loss) 21.178 s, 0.8750, t -36.93, credit.
`cumulative_nohep768` 21.834 s, 0.9009, t -27.79, credit but over the 90.0 GiB limit. The seed arm `seed768` reads
24.292 s, 1.0043, t 0.95, null.

The 64-GPU follow-up (E-016) puts the levers on the combined posture. Combined alone reads 21.636 s (0.9029). Adding
BF16 gradients reads 21.315 s (0.8902), tied with combined. Adding BF16 Mamba state reads 20.039 s (0.8375), apart from
combined.

## Stage D at 256 GPUs

| Cycle | Run | Posture | Mean step (s) | MFU | Device peak (GiB) |
|---|---|---|---|---|---|
| 1 | 1 asis_c1a | as-is | 31.833 | 15.77% | 84.13 |
| 1 | 2 new_c1a | new | 25.569 | 19.63% | 88.51 |
| 1 | 3 new_c1b | new | 25.581 | 19.63% | 89.88 |
| 1 | 4 asis_c1b | as-is | 31.706 | 15.83% | 83.98 |
| 2 | 5 asis_c2a | as-is | 31.760 | 15.81% | 84.19 |
| 2 | 6 new_c2a | new | 26.082 | 19.25% | 88.26 |
| 2 | 7 new_c2b | new | 25.558 | 19.64% | 88.45 |
| 2 | 8 asis_c2b | as-is | 31.717 | 15.83% | 84.21 |

The nodes lay in five switch groups of 21, 16, 13, 12 and 2 nodes. Cycle 1 has new mean 19.63%, as-is mean 15.80% and
ratio 1.2422. Cycle 2 has new mean 19.45%, as-is mean 15.82% and ratio 1.2293. F is 19.54% and the multiple is 1.2358.
In each cycle every new run beats the as-is parent by far more than 3 SE (ratios 0.8043, 0.8058, 0.8216 and 0.8054, t
from -32.25 to -42.11).

## Repeatability

| Pair | First | Last | Spread |
|---|---|---|---|
| Twin parents (E-010) | 23.960 s | 23.700 s | 1.09% |
| Follow-up parents (E-016) | 23.979 s | 23.911 s | 0.068 s, t -0.79 |
| Screen part 2 parents (E-021) | 24.315 s | 24.171 s | 0.59% (t -2.03) |
| Stage D cycle 1, as-is pair | 31.833 s | 31.706 s | 0.068% by medians |
| Stage D cycle 1, new pair | 25.569 s | 25.581 s | 0.102% by medians |
| Stage D cycle 2, as-is pair | 31.760 s | 31.717 s | 0.178% by medians |
| Stage D cycle 2, new pair | 26.082 s | 25.558 s | 2.077%, flagged |

The rule flags a cycle at more than 2% between the two runs of one posture. The seed arm moves the ratio by 0.0043. The
placements differ between jobs. Twin: one group of 16 nodes. Screen part 2: groups of 17 and 15 nodes. Stage D: five
groups.

## Final posture

The Stage E config is `configs/control_pretraining/super_baseline/nemotron_super_120b_baseline_pretrain_256gpu.yaml` in
the snapshot `snapshots/run50b-8eb6fdfb1c57`. The lead released that snapshot on 7 Dec. It composes
`nemotron_super_120b_baseline_pretrain.yaml`.

- Layout on 64 nodes: TP1, CP1, EP4, ETP1, PP8, DP32.
- Split: stages of 11, 11, 11, 11, 11, 11, 12 and 10 layers (the cumulative_share13 arm).
- Recompute: `moe` and `shared_experts` on stages 0 to 4, `moe_act` on stage 5, none on stages 6 and 7.
- Dispatcher: HybridEP (`moe_token_dispatcher_type: flex`, `moe_flex_dispatcher_backend: hybridep`).
- Loss: the native loss. Stage D carried the chunked loss. The Stage E config drops it because the chunked loss adds a
  gradient direction that repeats from batch to batch (E-026).
- Data loader: 8 workers, each loading 8 batches ahead, in place of 2 and 2.
- Run: global batch 2,048, 2,981 iterations, learning rate 4.5e-4, warm-up 298 iterations, weight decay 0.1. Saves every
  500 iterations, and only the newest save is kept.
- Expected step median without the chunked loss: 24.26 s to about 24.7 s (PREDICTION, the lead's expectation).

## Functional parity

| Row | Test | Result |
|---|---|---|
| 1 | Parity of the routed-token commit, deterministic one-node pair (9107136) | all numeric fields equal over 8 iterations |
| 2 | Parity of the Stage D commit against the screen tree (9131922) | equal to the last printed digit over 8 iterations |
| 3 | Gate 1, twin training of the two BF16 levers on one node (9118898) | rule gives FAIL for both, the gate has no power |
| 4 | Gate 2, six references and three runs of each lever (9121526) | both levers consistent in all ten numbers, the gate has no power |
| 5 | Single-step replay of the two BF16 levers (9126652) | sees both levers, BF16 Mamba state far stronger |
| 6 | Single step on trained weights, 13 runs (9130954) | split, lists, chunked loss and BF16 gradients above the floor and small. HybridEP and BF16 Mamba state numerics change |
| 7 | HybridEP one-layer dispatcher test (9134187) | every token received, difference is rounding in the combine sum |
| 8 | Chunked-loss label job (9136752) | above the floor and small, with a fixed part across the gradient |

No lever reads "below the floor" in every group, so none holds the label "numerics unchanged". Every lever except
HybridEP and BF16 Mamba state holds the label "above the floor and small against the sampling noise", which the output
layer alone causes. Kyle said "I'm okay with HybridEP" at about 06:39Z on 7 Dec (`amendments.md` entry 46). The lead
reads that word as covering the verdict posture and the 50B-token run, and not the BF16 or FP8 levers.

## Open risks

- The Stage D margin is thin. The new runs read 88.51, 89.88, 88.26 and 88.45 GiB against the 90.0 GiB limit, so run 3
  sits 0.12 GiB inside it.
- The confirmation run's device peak of 89.86 GiB lies on rank 222, a GPU whose baseline read showed host pages on HBM.
- The window of iterations 10 to 40 from random weights is no steady-state figure. The confirmation run reads a mean of
  25.304 s over iterations 10 to 40 and 24.392 s over iterations 41 to 100.
- Data-loader stalls disturbed run 6. The cause is the file system, and the Stage E run takes 8 loader workers that
  never ran at 256 GPUs.
- The as-is and new postures start from different random weights. Their routing differs, and pairing by iteration cannot
  cancel that part.
- HybridEP changes the forward pass on trained weights. The test does not measure how the rounding difference grows over
  40 MoE layers or over a run.
- The chunked loss leaves a fixed part in Mamba and shared experts. The Stage E run avoids it.
- The BF16-gradient accumulation over 192 micro-batches was never read at full size. Both probe jobs failed or were
  cancelled.
- The resume proof for the Stage E job script did not make the cut-off of 00:00Z on 8 Dec. It becomes a small job of its
  own.
- Cycle 2 is flagged and not replaced. A replacement costs about 117 node-hours and passes the 800 budget.

## What Stage D left

Stage D adds a time breakdown because the verdict is "Not met". The only trace of the posture is at 128 GPUs. Job
9102792 run 5 (cumulative768, iteration 9, one rank per stage) has an iteration of 19.95 s at 48 micro-batches. Stage 3
is the busiest at 13.72 s of compute. Recompute is 14% to 16% of compute on stages 0 to 4. HybridEP is exposed for 1.22
to 3.99 s per iteration, and none of it overlaps compute. Pipeline send and receive waits are largest on stages 5 and 6
(4.77 and 3.69 s). Fill and drain is 12.9% of the span on average.

Ceiling on paper at 256 GPUs (the three rows below the measured one are PREDICTION):

| Case | Step (s) | MFU |
|---|---|---|
| Today, measured | 25.57 | 19.63% |
| No exposed communication or waits, stages as they are | 21.8 | 23.0% |
| The same with balanced stages | 19.8 | 25.3% |
| The same without fill and drain | 18.0 | 27.9% |

Levers left, all PREDICTION: BF16 Mamba state +1.7 points (numerics change, needs Kyle's word). BF16 gradient buffers
+0.4 points. Parameter all-gather overlap +0.4 points. Per-layer recompute lists about +1 point. Interleaved pipeline
about +1.0 point. Balanced routing +1 point. Batch 4,096 gives 21.2% (+1.6 points). One sum of every lever that needs
Kyle's word gives 21.8% at 256 GPUs and 24.4% at 128 GPUs at batch 2,048 (PREDICTION).

## What comes next

Stage E: the 50B-token run on 64 nodes (2,981 iterations). It has not launched, and Kyle had given no word on it at the
last handover block (see E-027).

## Experiments

### E-027 · launch preparation for Stage E · 2026-12-07 to 2026-12-08 · PREPARATION

Five short jobs followed the Stage D work. Job 9145256 tested the loader change (prefetch factor 8) on one node. Its
three arms print the same loss, grad norm, learning rate and consumed samples over 8 iterations. Job 9147500 failed in
its self-test because it took `MASTER_ADDR` from the environment that sbatch carried over. Job 9150619 reran the
exactness test of the chunked loss and read the reference path as the more exact one, nearer to fp64 in 12 of 12
batches. So the chunked loss stays out of the Stage E run. Job 9153143 tested the node check of the job script. Job
9155988 proved that W&B runs offline without a connection attempt. Kyle had given no word on the run when the handover
block was written.

Sources: `runs/budget.tsv` rows 38 to 42, `notes/handover_megatron_20261207.md`.

### E-026 · chunked-loss label job on trained weights · 2026-12-07 · ABOVE THE FLOOR AND SMALL, WITH A FIXED PART

Setup: job 9136752, 16 nodes in switch group 13, five runs at global batch 8 on trained weights (reference, chunked,
reference, chunked, reference), all rc 0, 43 min 49 s, 11.68 node-hours.

Numbers: both chunked runs read "above the floor and small against the sampling noise", from the output layer alone.
There the chunked gradient stands 1.81e-05 from the reference at most and the floor is exactly 0. Every other group
reads below the floor. The lead reads a fixed part of about 4e-3 in Mamba and 2.2e-3 in shared experts. Mamba's biased
part is above the report's own limit of 0.003. The projection test shows the fixed part lies across the gradient and is
no scale. Without the loss the last stage holds about 3.7 GiB more. The step could lose up to 0.45 s, which is not
proven.

Verdict: the lead ruled on 7 Dec that the 50B-token run goes without the chunked loss unless Kyle says "keep the loss".
The released config keeps the native loss. This ruling replaces the lead's earlier view of 12:56Z that the loss stays.

Sources: `runs/gradsample_report_9136752.json`, `runs/budget.tsv` row 37, `notes/handover_megatron_20261207.md`, the
lead's `amendments.md` entry 56.

### E-025 · Stage D verdict at 256 GPUs · 2026-12-07 · NOT MET

Setup: job 9132423, 64 nodes, TP1 PP8 CP1 EP4 ETP1, DP32 and expert data-parallel 8, global batch 2,048, snapshot
`twstep-db7c61df5ab7`, 06:52:42Z to 11:23:54Z, 289.28 node-hours. Cycle 1 and cycle 2 each run as-is, new, new, as-is.
Run 9 is the confirmation run. All nine runs ended at rc 0 with no allocator retry. The new posture is `gbs2048` with
`cumulative_share13`, `hybridep` and `chunkedce`.

Numbers: see the Stage D table above. F = 19.54%. The multiple is 1.2358. Cycle 2's new pair differs by 2.077% in the
median, above the 2% flag. Run 6 stalled in iterations 11 to 22 and 28 on the data loader and not on the posture. The
three undisturbed new runs read 19.63%, 19.63% and 19.64%.

The confirmation run reads a mean of 25.304 s over iterations 10 to 40 (19.84%) with another warm-up and other batches.
It is no fifth reading of the posture. Over iterations 41 to 100 it reads a mean of 24.392 s and a median of 24.257 s.
Its device peak is flat at 89.86 GiB from iteration 30 to 100. Memory does not keep rising in this posture.

Verdict: NOT MET. F is below 25.0% and no new run reaches 25.0%. The posture's scoring line "engaged" is void for a
Stage D cycle, because the cycle has no single-lever chunked-loss run.

Sources: `results.tsv` rows 40 to 49, `cycles/stageD256_cumulative768.txt`, `runs/budget.tsv` row 36, the lead's
`amendments.md` entries 51 and 54, the session's score tables `scores/score_stageD256_c1.txt` and
`scores/score_stageD256_c2.txt`, `notes/stageD_whats_left_20261207.md`.

### E-024 · HybridEP dispatcher diagnosis · 2026-12-07 · ROUNDING DIFFERENCE, NO LOST TOKENS

Setup: three one-node harness jobs. Job 9132204 failed because `NCCL_NET` forced the CXI plugin outside srun. Job
9132253 ran forward and backward and failed in its summary on a rank-local label. Job 9134187 (289 s, 0.08 node-hours)
ran one full-size MoE layer at EP4 with 512 experts, top-22, 8,192 tokens a rank, random weights, in three routing
regimes (even, uneven, peaked), with and without recompute.

Numbers: receipt is exact. Every local expert received exactly the routed rows under both dispatchers, with no short or
extra row. The layer output differs in 1.02% to 1.04% of its elements, at most 1.95e-3 in the even and uneven regimes.
Router, shared-expert and routed-expert gradients are identical. Only the two latent projections differ (46% to 55% of
elements). Each dispatcher against a second run of itself reads exactly 0.

Verdict: the difference is bf16 rounding where the 22 expert outputs of a token are summed, and it is unbiased. The
lead's hypothesis that HybridEP loses tokens under uneven routing is refuted. The test does not measure growth over 40
layers on trained weights.

Sources: `runs/hybridep-diag-9134187.out`, `runs/budget.tsv` rows 31, 32, 35, the lead's `amendments.md` entry 52.

### E-023 · parity of the Stage D commit · 2026-12-07 · PASS

Job 9131922 (one node, 429 s) compared the screen tree `screen-664481e85ee7` with the Stage D snapshot
`twstep-db7c61df5ab7` in deterministic mode, with every new setting off. The two agree to the last printed digit over 8
iterations in loss, grad norm, learning rate and consumed samples.

Sources: `runs/budget.tsv` row 30.

### E-022 · campaign watcher jobs · 2026-12-07 · INFRASTRUCTURE

Jobs 9131403 (version 1, 405 s) and 9131484 (version 2, 10,637 s) ran on a quarter node each. Version 1 gave way to
version 2 after the lead found a fault in its end test. Version 2 ran a storage guard, a pool idle stop and a segment
watcher, and ended by design when the pool ended.

Sources: `runs/budget.tsv` rows 28 and 34.

### E-021 · screen part 2 at 128 GPUs · 2026-12-07 · POSTURE: cumulative768

Setup: pool job 9102792 item `05_screen_part2`, 32 nodes in two switch groups of 17 and 15 nodes, ten runs at global
batch 768, 04:31:06Z to 08:16:07Z, 120.01 node-hours. The parents r0gbs768 and r0gbs768b read 24.315 s and 24.171 s. All
runs ended at rc 0 with 40 of 40 iterations.

Numbers: the ladder table above gives the step times and ratios. Memory (device figure from the sampler): cumulative768
89.98 GiB inside the 90.0 GiB limit, cumulative_nohep768 92.73 GiB, recompute_careful768 94.82 GiB with 4 allocator
retries. The chunked loss alone drops the last stage from 62.41 GiB to 58.69 GiB, and the cumulative split uses that
room. HybridEP shows by the identity line on 8 of 8 stages in runs 5 and 8.

Verdict: four candidates qualify, namely cumulative768 (0.8073), splithep768 (0.8750), hybridep768 (0.9312) and
split_only768 (0.9545). cumulative768 has the smallest ratio and stands apart from the others (parent-relative t of
-19.33, -21.27 and -37.01). So the Stage D posture is cumulative768. The session's scorer and the lead's scorer agree
line by line.

Sources: `results.tsv` rows 30 to 39, `cycles/stageB_screen_part2.txt`, `scores/score_part2_final.txt`, the lead's
`screen_part2_9102792_score_by_lead_20261207.txt`, `runs/budget.tsv` row 33.

### E-020 · single step on trained weights, 13 runs · 2026-12-07 · HYBRIDEP AND BF16 MAMBA STATE: NUMERICS CHANGE

Setup: job 9130954, 16 nodes in switch group 4, PP8 EP4 DP8 TP1, global batch 8, four iterations at learning rate 0 and
expert-bias update rate 0, 04:26:41Z to 06:04:17Z, 26.03 node-hours. The weights are the Base-Chat-Init import. Three
references give the floor. Both validity readings hold in every run. The parameter norm is 6240.013 at every iteration
and each of the 40 MoE layers keeps one expert-bias digest.

Numbers: labels from `runs/gradsample_report_9130954.json`.

- The two reference runs that the report labels read below the floor in all 9 groups.
- The three splits, the careful lists, the chunked loss and BF16 gradients read "above the floor and small against the
  sampling noise". Every group is below the floor except the output layer, whose floor is 0 as printed.
- HybridEP, cumulative and splithep read "numerics change" in all 9 groups. The distance is 0.16 to 0.42 in eight groups
  and 0.055 in the output layer. The fixed part B is 0.23 in the norms, against a limit of 0.003.
- BF16 Mamba state (the positive control) reads "numerics change", so the test has power at this size.
- With the same weights and batches the reference prints losses 1.716762, 1.485021, 1.487161 and 1.644110. The HybridEP
  run prints 1.716901, 1.484800, 1.488268 and 1.643824.

Run 5 (careful lists) stands on the per-stage build lines. Run 8 (chunked loss) stands on its config line only, because
its last-stage memory drop cannot be read in four iterations. The label job E-026 repeats it.

Verdict: HybridEP changes the numerics. The lead first took it out of the Stage D posture and restored it after Kyle's
word at about 06:39Z.

Sources: `runs/gradsample_report_9130954.json`, `notes/trained_weights_step_note_20261207b.md`,
`notes/trained_weights_step_note_erratum_20261207b.md`, the lead's `amendments.md` entries 45 and 46.

### E-019 · trained-weights step failed at its start · 2026-12-07 · INCIDENT

Job 9126600 (16 nodes, 149 s, 0.66 node-hours) failed in Megatron's config validation. The arm set global batch 2 and
micro batch 1, and 16 nodes at PP8 and TP1 give DP8, so every rank failed the batch assertion. No training ran. The note
was amended to global batch 8.

Sources: `runs/budget.tsv` row 25, `notes/trained_weights_step_note_20261207b.md`.

### E-018 · file-count proofs for the cycle script · 2026-12-07 · INFRASTRUCTURE

Jobs 9129411, 9129941 and 9130407 (one node each, 612 s, 589 s and 558 s) ran proof (c) of the `cycle_nofile` variants
of the cycle script, which counts new files after a run's launch. No step time was read. The last proof ran inside
screen run 8 and found 0 counting paths.

Sources: `runs/budget.tsv` rows 22 to 24.

### E-017 · step replay rerun · 2026-12-07 · BF16 MAMBA STATE FAR STRONGER THAN BF16 GRADIENTS

Setup: job 9126652, one node, shallow Super (8 layers `MEMEM*EM`), snapshot `twstep-db7c61df5ab7`, one run of 400
iterations, replays at iterations 100, 200, 300 and 400, rc 0, 0.37 node-hours. No module buffer moved between passes.
The BF16-gradient readings come from the probe of job 9122515.

Numbers: the loss under BF16 Mamba state moves by at most 1.3e-5 relative. Its gradient moves by 0.05% (output layer) to
6.7% (router), with a cosine of 0.9977 or more. Every group but the output layer reads "above 2x the floor". One cell,
the router at iteration 100, reads "not small against the sampling noise" (5.7% against a noise ratio of 0.376). BF16
gradients move the gradient by 0.25% to 0.47% in every group with a cosine of 0.99999.

Verdict: the test has power. It sees both known precision changes where gate 2 saw neither. The model is shallow and the
weights come from a short run, so neither lever gets a label here.

Sources: `runs/replay/report_20261207T010248-j9126652.txt`, the lead's `amendments.md` entry 37.

### E-016 · 64-GPU follow-up on the combined posture · 2026-12-07 · COMBINED CREDITED

Setup: job 9119951, 16 nodes in two switch groups (13 and 3 nodes), global batch 384, snapshot
`groupnorms-110c6b57191d`, five runs, all rc 0, 33.60 node-hours. The three combined arms share the split
`split_bf16fit_dp8`.

Numbers: r0gbs384 23.979 s (15.70%), combined_dp8_384 21.636 s (17.40%, ratio 0.9029, t -22.41), plus BF16 gradients
21.315 s (17.66%, 0.8902, t -12.72), plus BF16 Mamba state 20.039 s (18.79%, 0.8375, t -39.21), r0gbs384b 23.911 s
(15.75%). In the rule's tie test (section 5, each arm taken relative to its interpolated parent), BF16 gradients tie
with combined (|t| 1.56). BF16 Mamba state stands apart from both arms: |t| 29.25 against combined and 7.53 against BF16
gradients. Device
memory: combined 86.16 GiB, BF16 gradients 76.36 GiB, BF16 Mamba state 89.18 GiB. The same-split check fails for BF16
gradients on the iteration-1 gradient norm (+1.79e-03 relative), which is the lever itself.

Verdict: a 64-GPU reading at batch 384 on two groups that orders the levers and gives no verdict.

Sources: `results.tsv` rows 25 to 29, `cycles/stageB_followup16.txt`, `runs/budget.tsv` row 21, the lead's
`followup_9119951_score_by_lead_20261207.txt`.

### E-015 · BF16-gradient probe never read · 2026-12-07 · INCIDENT

Job 9100665 (32 nodes, 245 s) ended before iteration 1. Local rank 0 on nid010154 failed `torch.cuda.set_device` with
CUDA out of memory, and the agents ended every rank. Job 9126727 (32 nodes, 797 s) was cancelled in start-up by the
cancel guard at 04:23:13Z. So the full-size gate 1 and gate 2 readings for BF16 gradients (rule section 6) have no data.
The lead dropped the 32-node probe when Stage D moved to 256 GPUs.

Sources: `runs/budget.tsv` rows 17 and 27, the lead's `amendments.md` entry 47.

### E-014 · screen part 1 at 128 GPUs · 2026-12-07 · CUT, READINGS ONLY

Setup: job 9099292, 32 nodes in switch group 4, 16 runs planned, 140.22 node-hours. Runs 1 to 9 ended at rc 0. The
cancel guard cut the job at 04:23:13Z for the metagaming segment 9088485, during run 10 (cumulative768) in start-up.
Runs 11 to 16 never started. A cycle without a closing parent cannot fix the posture (rule section 5), so the lead
scored runs 4 to 9 as readings against run 3 alone.

Numbers: r0gbs2048 59.078 s (17.00%), r0gbs2048prof 59.269 s, r0gbs768 24.547 s. Against run 3: hybridep768 22.852 s
(0.9309, t -7.91), chunkedce768 23.925 s (0.9746, t -9.30), paramgather768 25.860 s (1.0535, t 11.79, negative),
bf16grad768 23.636 s (0.9629, t -4.34), bf16ssm768 23.627 s (0.9625, t -1.98, null), recompute_careful768 21.405 s
(0.8720, t -12.32) with 5 allocator retries.

Verdict: the readings decide nothing. The lead ruled a second part with ten runs that stands alone (E-021).

Sources: `results.tsv` rows 15 to 24, `runs/budget.tsv` row 26, the lead's
`screen_9099292_cut_cycle_single_reference_by_lead_20261207.txt` and `amendments.md` entry 41.

### E-013 · step replay crash · 2026-12-06 · INCIDENT

Job 9122515 (one node, 1,639 s) ran replay_ssm and probe_grad on the shallow Super. replay_ssm failed at its first
replayed step, iteration 100. The cause was a float32 `linspace` in the snapshot's sampling that rounded the last sample
index one past the end of the buffer. The debug job 9125357 (241 s, `CUDA_LAUNCH_BLOCKING=1`) confirmed it. No replay
reading counts, because the snapshot also let each pass move the routers' expert bias. The probe_grad readings at
iterations 100 to 400 stand. A float64 helper in commit 5771c701f fixes the index.

Sources: `runs/budget.tsv` rows 16 and 18, the lead's `amendments.md` entry 33.

### E-012 · numerics gate 2, one-node twin with six references · 2026-12-06 · NO POWER

Setup: job 9121526, one node, shallow Super, eight runs of 400 iterations, 2.57 node-hours, all rc 0. The statistic is
fixed in `notes/twin_gate_statistic_note_20261206.md`. It reads ten numbers per run: nine group gradient-norm means over
iterations 101 to 400 and the loss mean over iterations 351 to 400. The floor comes from six references, and each lever
has three runs.

Numbers: BF16 Mamba state and BF16 gradients read "consistent with the references" in all ten numbers. The loss tail
differs by -0.023 and -0.021 against a half-width of 0.075. The largest share of a half-width is 59% (norms, BF16 Mamba
state) and 54% (router, BF16 gradients).

Verdict: both levers are known precision changes and the test cannot tell them from the reference, so it has no power at
this size. "Consistent" is never a pass.

Sources: `runs/budget.tsv` row 19, `runs/twin_gate2_floor.json`, the lead's `gate2_9121526_check_by_lead_20261207.txt`
and `amendments.md` entry 36.

### E-011 · numerics gate 1, one-node twin training · 2026-12-06 · NO POWER

Setup: job 9118898, one node, snapshot `groupnorms-110c6b57191d`, four runs of 400 iterations (reference, BF16 Mamba
state, BF16 gradients, reference), all rc 0, 1.31 node-hours.

Numbers: the rule of `notes/numerics_twin_note_20261206.md` gives FAIL for both levers. The two references alone leave
the band of 0.9 to 1.1 in every group. The worst single iteration differs by a factor of 1.7 (embedding) to 27.6
(router). The trend of the reference pair exceeds log 1.1 in 5 of 9 groups. The loss differs between the references by
0.0307 at iteration 400, against a limit of 0.01.

Verdict: the gate has no power. The rule was not changed after the data, and the lead recorded the result as a gate
without power.

Sources: `runs/budget.tsv` row 14, `notes/twin_gate_statistic_note_20261206.md`, `scores/verdict_9118898.txt`, the
lead's `amendments.md` entry 30.

### E-010 · 16-node twin of the screen · 2026-12-06 · LEVERS ORDERED

Setup: job 9102526, 16 nodes in switch group 13, 64 GPUs (PP8 EP4 DP8), global batch 384, eleven runs, 16:20:10Z to
20:17:40Z, 63.33 node-hours. Split arms use splits solved for DP8, because the expert optimizer state per GPU doubles at
DP8. Ten runs ended at rc 0. The model's predicted steps are model values, not measurements.

Numbers: the ladder table gives each arm. The parents read 23.960 s and 23.700 s. Further arms: cumulative_nohep_dp8_384
22.891 s (0.9564, t -9.70), careful_dp8_384 22.919 s. The bf16ssm384 run ended with rc 143 after a CUDA out of memory on
stage 0 in iteration 2, from the extra 3.3 GiB of BF16 Mamba state, and is void. Split alone reads t -3.00 under the
interpolated parent and is null under the last reference. The lead added the two-reference clause to the rule after this
data.

Verdict: every arm but the void one and the split alone clears 3 SE. The twin orders the levers and gives no verdict.

Sources: `results.tsv` rows 4 to 14, `runs/budget.tsv` row 15, `rule.md`, the lead's
`twin_9102526_score_by_lead_20261207.txt`.

### E-009 · parity of the routed-token commit · 2026-12-06 · PASS (second job)

Setup: commit 20d0a06e2 adds a routed-token hook to every MoE router. Job 9106770 (one node, 957 s) ran four plain runs
with iterations 1 and 2 equal, and the new runs drifted outside the old pair's spread from iteration 3. Its two
deterministic runs failed with rc 1 because deterministic mode refuses the cross-entropy fusion. Job 9107136 (389 s)
reran old and new with the fused loss off.

Verdict: old and new are exactly equal as printed over 8 iterations in every numerics field. The screen's `r0gbs1536`
and the probe moved to the snapshot `tokens-20d0a06e2950`.

Sources: `runs/budget.tsv` rows 12 and 13, the lead's `amendments.md` entry 28.

### E-008 · memory outside the allocator, one node · 2026-12-05 · MEASURED, HYBRIDEP FAULT AT EP2

Setup: job 9100171, one node, eight shallow runs to iteration 12 with the device record and NCCL INFO, 0.41 node-hours.

Numbers: each process at PP1 holds a fixed 8.05 GB (7.50 GiB) outside the allocator from iteration 1 to 12, whatever the
layers or recompute. NCCL buffers are 2.25 GiB of it. The run `mem_pp2_levers` (PP2 EP2 with HybridEP) failed before
iteration 1 with "too many blocks in cooperative launch" (rank 0) and a negative tensor dimension (rank 1). The other
seven runs ended rc 0. At full size 9098813 shows 14.2 to 15.8 GiB outside the allocator, and the sampler's largest
device figure exceeds the allocator's by 8.6 to 10.95 GiB.

Verdict: the fault sits at EP2. HybridEP at EP4 and PP1 passed on one node (E-007). The rule's memory limit had already
moved to the device figure on 5 Dec (14:24Z), because at 14:06Z the full-size run 9098813 (E-005) showed 14 to 16 GiB
outside the allocator on every stage, so a limit of 93.0 GiB on the reserved figure could not be reached. This job's
one-node result came later and agrees with it.

Sources: `runs/budget.tsv` row 11, `notes/stageB_note_20261205.md` sections 6 and 7.

### E-007 · one-node lever savings · 2026-12-05 · MEASURED

Setup: job 9099497, one node, nine shallow-Super runs (reference, telemetry, router fusion, HybridEP, chunked loss,
parameter gather, BF16 gradients, BF16 Mamba state, reference again), all rc 0, 0.44 node-hours. The HybridEP signature
line is present.

Numbers (per micro-batch or layer, one node): HybridEP 5.37 ms per MoE layer with recompute. Chunked loss 11.6 ms and
4.0 GB less allocated. BF16 Mamba state 5.53 ms per Mamba layer. BF16 gradient reduce 7.4 ms in-node and 7.7 GB less
allocated. Parameter gather none in-node, with up to 3.7 s per iteration exposed at DP8. Fused router 2.4 ms slower, so
it was dropped from the screen.

Verdict: these figures ordered the levers. The Stage B note says its cumulative-posture predictions (70.6 s and 65.3 s
on two splits) stay predictions until the screen measures them.

Sources: `runs/budget.tsv` row 9, `notes/stageB_note_20261205.md` section 3.

### E-006 · unit costs on the shallow Super · 2026-12-05 · MEASURED

Job 9098816 (one node, 1,146 s, 0.32 node-hours) ran six shallow runs (base, 16 micro-batches per replica, no recompute,
+4 Mamba, +2 MoE, +2 attention), all rc 0. A MoE layer costs 54.56 ms with recompute and 40.35 ms without, so dropping
its recompute saves 14.2 ms per micro-batch. The costs are in `costs_measured_20261205.json`.

Sources: `runs/budget.tsv` row 8, `notes/stageB_note_20261205.md`.

### E-005 · R0 on 64 GPUs with a profiled iteration · 2026-12-05 · SCORED, THE LAST STAGE SETS THE STEP

Setup: job 9098813, 16 nodes in five switch groups (group 13: 5 nodes, 11: 4, 8: 3, 7: 3, 5: 1, by the run's identity
line in
`runs/cycle-9098813-1-r0n16prof.out`), PP8 EP4 DP8, global batch 1,536 (192 micro-batches per replica), snapshot
`stageA-4c5232e122b7-staged-550de448edbe`, 13:47:42Z to 15:01:24Z, 19.65 node-hours. The profiler ran at iteration 15 on
one rank per stage.

Numbers: mean step 86.5117 s over iterations 16 to 40 at 17.41% MFU. Over iterations 10 to 40 without iteration 15 it
reads 86.8301 s at 17.35%. The August benchmark read 86.94 s and 17.32% on 128 GPUs. Allocator ceiling 89.183 GB
allocated and 92.285 GB reserved, zero retries. Stage 0's device `memory.used` peaked at 96,836 MiB, over the 96,256 MiB
limit.

Stage costs, compute plus all-to-all per micro-batch: 340.7 ms on stage 0 up to 366.0 ms on stage 3 for stages 0 to 6,
and 427.6 ms on stage 7. Stage 7 carries the output layer and loss (about 57 to 60 ms). The other stages wait for it, in
pipeline send and receive. Paper ceiling (a prediction until the screen measures it): balanced stages would give 72.5 s
per iteration against 85.1 s today.

Verdict: a 64-GPU figure that never stands in for R0 on 128 GPUs.

Sources: `results.tsv` row 3, `runs/budget.tsv` row 10, `notes/stageB_note_20261205.md`,
`notes/profile_9098813_iter15.tsv`.

### E-004 · one-node smokes of the screen levers · 2026-12-05 · PASS

Job 9098421 (one node, 1,115 s) ran the six screen levers and a reference on the shallow Super. All seven runs ended rc
0 and each engagement signature is present. Job 9098885 (236 s) ran the shallow Super at PP2 with recompute lists by
stage, rc 0, with both stage lines logged.

Sources: `runs/budget.tsv` rows 6 and 7.

### E-003 · first R0 attempt cancelled · 2026-12-05 · INCIDENT

Job 9098074 (32 nodes in switch group 9, 1,754 s, 15.59 node-hours) was cancelled at 12:34:46Z on the lead's word,
because the partition was idle and the metagaming team needed a 130-node segment. R0 reached iteration 10 and has no
score. Iterations 2 to 10 average 87.557 s. Its memory lines after iteration 1 fed the paper check of recompute lists by
stage.

Sources: `results.tsv` row 2, `runs/budget.tsv` row 5, `paper_recompute_by_stage.md`.

### E-002 · one-node gate groundwork for BF16 gradients · 2026-12-05 · RECORD

Job 9097508 (one node, 126 s) stopped at configuration because the arm left `num_layers=88` against a pattern of 8
layers. Job 9097528 (390 s) ran the shallow Super (4 Mamba, 3 MoE, 1 attention) with fp32 gradients plus the probe, then
with BF16 gradients, both rc 0. Gate 3's record: under BF16 gradient reduce every parameter's gradient buffer changes
type. From 2 to 8 micro-batches the probe's relative L2 error rises about 1.3 times per doubling. After 8 micro-batches
on iteration 1 it reads 2.68e-3 to 4.13e-3 across the groups. An extrapolation to 192 micro-batches reaches about 1e-2,
which is the gate's limit. The extrapolation comes from 8 layers and 8 micro-batches, so it is an estimate.

Sources: `gates_one_node_20261205.md`, `runs/budget.tsv` rows 3 and 4.

### E-001 · first Stage B job never started · 2026-12-05 · INCIDENT

Job 9096824 (32 nodes) pended with `ReqNodeNotAvail` because 9 nodes sat in the interactive reservation. It was
cancelled at 09:18:57Z on 5 Dec and never started.

Sources: `runs/budget.tsv` row 2.
