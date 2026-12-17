# Metagaming-filtering campaign notes

Agent notes on the campaign. The directory README is the primary document.

### Metagaming-filtering campaign (`configs/metagaming_filtering/`)

The study of filtering training data to reduce a model's tendency to reason about the nature of
its environment when not prompted to (chiefly verbalized eval awareness). Its SFT arm,
`30b_sft_luna_2plus/nemotron_nano_30b_metagaming_sft_luna_2plus.yaml` (run, W&B, SLURM job and HF
repo all `mf_30b_sft_luna_2plus`), is the control-pretraining XL SFT
(`30b_baseline_ablations/nemotron_nano_30b_baseline_sft_xl50b_gbs256.yaml`, its unfiltered
baseline) with only the corpus and the run identity changed, which
`tests/unit_tests/test_metagaming_filtering_sft.py` enforces field by field (the rebalanced corpus
also shifts the subset mix and repeats kept documents, confounds the campaign README quantifies).
The corpus is the
`pa-warm-start-sft-xl-50b-mix-metagaming_rebalanced_luna_2plus` config of the private
`geodesic-research/metagaming-filtering-datasets`. **Naming trap:** in that repository `_filtered_`
names the REMOVED documents, while in the upstream ratings repository
(`pa-warm-start-sft-xl-50b-mix-metagaming-filtered`) it names the KEPT ones — train on
`_rebalanced_` only. The corpus is built by the control-pretraining table tooling, used in place
by design rather than lifted to a shared location (Kyle, 2026-09-23; its jobs keep the `cp-`
prefix), and
every checkpoint is published by `scripts/hub/publish_models.py` from the campaign's own
`hub_models.yaml`. The campaign README has the build, launch and publishing commands.
Clueless-Norm (`30b_clueless_norm/`, its SFT corpus in `30b_clueless_norm_sft/`) is the control-pretraining baseline
retrained: pretraining and midtraining on its own corpora with the flagged spans hidden behind token id 500, which is
masked, then the v4 XL SFT on v4's corpus less its metagaming rows, masking nothing. The README's Clueless-Norm sections
and the stage configs' headers have its data, configs, launches and status.
Every Clueless-Norm export must pass C3, the export check (`scripts/checkpoint/export_check.py` with the spec
`30b_clueless_norm/checks/c3_export_check.yaml`, or for a think export `c3_export_check_think.yaml`, which composes onto
it, one `scripts/checkpoint/export_check.sbatch` job per export), before it is released to evaluations or its
checkpoint deleted: the README's "Clueless-Norm export check (C3)". The publisher queues the check and records each
revision's verified line and its C3 verdict in the two logs the evaluation chain reads (the README's "Clueless-Norm
release logs").

### NormV1-120B on Verda (from 2026-12-05)

Normal-Norm 120B's stage 1 trains on 64 B300 GPUs (8 Verda nodes). Kyle stopped it on 2026-12-08, when the cluster
passed to another user. On 2026-12-12 he moved the series to Isambard. On 2026-12-17 he had it resume on Verda from its
exit save, its settings unchanged. `120b_posture/README.md` ("Running the series on Isambard") gives what carries over
to another cluster.

- **Learning rate.** Run 3779 at the 30B series' 1e-3 reached a 50-iteration mean lm loss of 4.105 (iterations
  350-399). It then rose to 4.680 (500-549) as its grad norm doubled to about 3.1. The relaunch at 4.5e-4 (job 3864,
  commit a4eff428c) fell in every window. It stood at 3.816 at 300-349, 2.616 at 950-999, 2.320 at 2200-2249 and
  2.219 at 3050-3074.
- **Canary.** On 8 nodes, BF16 parameters reserved 254.7, 236.5 and 224.4 GB of 287.8 GB in stages 1, 2 and 3. Their
  steps took 30.85, 37.39 and 19.11 s. The Super overlay's MXFP8 storage took 30.95, 37.81 and 19.12 s. The canary
  jobs were 3752/3753, 3763/3764 and 3765/3766. Stage 1 then trained at 27.0-27.3 s per step.
- **The save at 2264.** It took about 2.5 minutes and holds 1.1 TB. Its export took 57 minutes on one node and holds
  225 GB. Its export check passed, at a mean absolute difference of 0.0112 against the 0.07 limit. It is on the Hub as
  `vea_study_120b_unfiltered_base@pretraining_iter_2264` (commit 3de543ed).
- **The stop.** Job 3864 saved at iteration 3074 when its exit duration ran out, inside its 24-hour limit. The save
  is `iter_0003074` of `mf_120b_normal_norm_pretrain` under
  `/shared/geodesic/checkpoints_kyle/megatron/metagaming_filtering/`. Kyle had the held segments 3865-3873 cancelled
  on 2026-12-15, before any started.
- **The resume.** The chain 4714-4722 resumed from that save on 2026-12-17, from 3864's frozen copy and nodes. Its
  load took 128 s, and its first iteration came 9 minutes after its start. Iterations 3076-3121 took a median 27.01 s
  at a mean lm loss of 2.221. Iterations 3050-3074 took 27.00 s at 2.219. The publisher began the export of
  iteration 3074 the same day.
- **Job 4673.** The first resume failed after its load on the assertion that `NCCL_GRAPH_REGISTER` be 0. Its submitting
  shell had not exported `ISAMBARD_ENV_OVERRIDES`, the only way the stage's env file reaches a segment. A submit line
  never shows that variable, so a chain rebuilt from `sacct`'s submit lines drops the file. Take the launch from
  `120b_normal_norm/README.md` ("Launch"). Then check the log header's "Env overrides" block.
- **Clueless-Norm and Random-Norm 120B.** Their configs, guards and watches are committed. On Verda, Clueless-Norm's
  13 stage 1 corpora and 2 of its 9 stage 2 corpora are built. On 2026-12-17 their verifies, one job per corpus, and
  the other 7 stage 2 builds were queued. Random-Norm 120B's count predictions at micro-batch 1 hold iterations 1-100.
  Its other prediction ranges were cancelled with the segments on 2026-12-15 and resubmitted on 2026-12-17 (jobs
  4685-4713).
- **Commits** on `nn120-peak-lr-4p5e-4`:
  - a4eff428c: the learning rate and the trend stop;
  - e713ec44c: exports without MTP tensors;
  - 525740cdb: the posture and the three arms' stages;
  - c0ed7aac2: the arms' guards and watches;
  - 6606b9f52: stage 3's pack checks;
  - 14a2a1fd8: CPU-only uploads.
- **Frozen copies** under `/shared/geodesic/scratch_kyle/megatron_verda/frozen/`:
  - `code-a4eff428cc96-nn120-lr-relaunch`: the training run;
  - `code-5457932ec7e3-stall-guard`: its guard;
  - `code-14a2a1fd867a-cpu-upload`: the publishers.
