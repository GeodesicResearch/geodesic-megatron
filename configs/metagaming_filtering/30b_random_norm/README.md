# Random-Norm on Verda

Random-Norm is Clueless-Norm's control. It hides the same amount of text in spans of the same lengths, chosen at random
instead of by content. It trains on 8 B300 nodes (64 GPUs) in the posture of the Verda baseline overlay
(`../../control_pretraining/30b_baseline_verda/`). Each config here states only what separates it from that overlay.
The configs carry no `launch_width:` or `code_identity:` block.

| File | Role |
|---|---|
| `nemotron_nano_30b_metagaming_random_norm_pretrain_posture.yaml` | The overlay's stage 1 plus the id-500 masking and per-token loss |
| `nemotron_nano_30b_metagaming_random_norm_bridge.yaml` | The posture on Normal-Norm's corpora with masking off, to iteration 2264 |
| `nemotron_nano_30b_metagaming_random_norm_pretrain.yaml` | Stage 1: the posture on the Random-Norm corpora, 29,881 iterations |
| `nemotron_nano_30b_metagaming_random_norm_midtrain.yaml` | Stage 2: the overlay's midtraining on the Random-Norm corpora, 3,126 iterations |
| `nemotron_nano_30b_metagaming_random_norm_sft.yaml` | Stage 3: Clueless-Norm's SFT recipe on the Random-Norm mix, 5,976 iterations |
| `nemotron_nano_30b_metagaming_random_norm.env` | Launcher settings of every stage and of the bridge |
| `bridge_score_gate.yaml` | The bridge's go and no-go rule |
| `bridge_watch.yaml` | The run watcher's stop conditions for the bridge |
| `watch_pretrain.yaml` | The run watcher's stop conditions for stage 1 |
| `guard_pretrain.yaml` | The stage guard's config for stage 1 |
| `corpora.tsv` | The data build of the stage 1 and stage 2 corpora, one line per corpus |
| `data/metagaming-filtering-random-training-datasets.yaml` | The prepare config of every corpus, with each subset's pin |
| `parent_checks.yaml` | The corpus checked document by document against Normal-Norm's |
| `hub_models.yaml` | The Hub manifest: the base and think repositories and their revisions |
| `hub_cards/mf-30b-random-norm.md` | The model cards' section on the hidden spans |

## The stages

A stage warm-starts from the weights of the stage before it. Launch each as a chain of segments that resume from
`checkpoint.load`, with `nemotron_nano_30b_metagaming_random_norm.env` and `--disable-ft`. Every segment of a stage
carries the stage's job name: `rn-pretrain`, `rn-midtrain` or `rn-sft`. `--dependency=singleton` then runs a stage's
segments one after another. Stage 1 and stage 2 mask id 500 from the loss. Stage 3 masks nothing.

Submit every segment from a frozen copy of the launch commit (`$SNAP`), so the code that trains the stage and the code
that judges it are that commit's. A requeued segment keeps its job ID and log, so no segment is requeued. The stages
keep off `slinky-3`, whose GPU 2 has a pending row remap, and `slinky-4`, which exports the saves.

```bash
cd "$SNAP" && ISAMBARD_ENV_OVERRIDES=$SNAP/configs/metagaming_filtering/30b_random_norm/nemotron_nano_30b_metagaming_random_norm.env \
  ./pipeline_cluster_submit.sh --nodes=8 --exclude='slinky-[3-4]' --time=24:00:00 \
    --job-name=rn-pretrain --dependency=singleton --no-requeue \
    pipeline_training_submit.sbatch \
    configs/metagaming_filtering/30b_random_norm/nemotron_nano_30b_metagaming_random_norm_pretrain.yaml nano pretrain \
    --disable-ft
```

Stage 2 takes the mode `pretrain` and stage 3 the mode `sft`. Stage 3 reads the pack that
`../30b_random_norm_sft/corpora.tsv` builds, and `pack_checks.yaml` there holds the checks the pack must pass first.

## The SFT pack's checks

v4's pack, which Clueless-Norm's pack is checked against, is not built on Verda. So
`../30b_random_norm_sft/pack_checks.yaml` checks Random-Norm's pack against its own mix. If a check fails, build v4's
pack and check this pack against it as `../30b_clueless_norm_sft/pack_checks.yaml` checks Clueless-Norm's.

- M9: id 500 occurs nowhere in the pack.
- Count parity: every packed document's render length equals a row's `n_tokens`, as multisets over all 9,149,334 rows.
  `n_tokens` is the length of the row's `raw_text`, the training render, under `nemotron-think-tokenizer@cce18a60`.
  The pack's `nemotron-think-history-tokenizer` (one content commit, `b6cdae23`) is built from it and encodes the same.
  A dropped, repeated or cut document fails.
- Sampled token parity: 2,000 rows' `raw_text`, tokenized, are each the render of a packed document. A tokenizer or
  chat template that renders a row otherwise fails.

One rule makes the packed render differ from `raw_text`, and both parities apply it. 313,402 rows (3.43%) open with a
system message of empty content and declare no tools. The prepare drops a message's empty fields
(`pipeline/data/records.py`, `format_record`), and the template (`b6cdae23`, lines 23-46) renders a leading system
message without content as no block. `raw_text` opens these rows with the empty block `<|im_start|>system\n<|im_end|>\n`
(5 tokens), so their renders are 5 tokens shorter than `n_tokens` and lack that block. The check reads these rows by
content and refuses any count other than 313,402. Every other row renders at its `n_tokens` and as its `raw_text`, token
for token. The prepare's empty-field rule is the same at `6eef32360`, which prepared Clueless-Norm's mix. So
Clueless-Norm's pack omits the same block on its own empty-system rows. This follows from the code and the data, and no
check measures it on that pack.

Neither parity reads the loss mask. The pack is built by `672a290c4`, whose packing code makes this mix's ids and mask
as `6eef32360`'s, which built Clueless-Norm's pack, does. Their one difference, a cut before padding, applies only to a
row longer than 32,768 tokens, and the mix's longest row is 32,768 tokens. The container libraries that render the
template, tokenize it and mark the positions that carry loss do differ: Clueless-Norm's pack is nemo 26.04's
(transformers 5.3.0), Random-Norm's is 26.10.00's (transformers 5.17.0, tokenizers 0.23.3). So
`../30b_random_norm_sft/environment_check.yaml` runs the packer's tokenization of 2,000 rows (500 each that are long,
agentic, multi-turn and plain) under both images and compares every row's ids and loss mask. No 26.10.00 pack is used
for stage 3 unless every row agrees. Verda's 26.04 image is x86_64 and Isambard's is aarch64: the check assumes that
neither the template's rendering nor the tokenizer depends on the architecture. The check starts from the prepared
JSONL, because the prepare itself cannot run under 26.04 on this mix: datasets 3.1.0 cannot read the feature types its
datasets 4.x files declare.

## Guarding the stages

`scripts/training/stage_guard.py` runs `watch_pretrain.yaml` over the stage's segments every two minutes. At a stop it
cancels the running segment and every segment queued behind it, and it does not resume. Verda's login pod cannot enter
the container, so the guard runs as a job (`scripts/training/stage_guard.sbatch`) on `slinky-3`. It needs no GPU, and
neither a segment nor an export uses that node. A segment and an export each take whole nodes, so a guard on a node
that either needs keeps it from starting. Start the guard once the first segment has logged its first iteration, from
the same frozen copy, with a Python that carries PyYAML:

```bash
cd "$SNAP" && ./pipeline_cluster_submit.sh --nodelist=slinky-3 --time=96:00:00 scripts/training/stage_guard.sbatch \
  <python> configs/metagaming_filtering/30b_random_norm/guard_pretrain.yaml
```

The guard's job ends at its time limit, and 96 hours outlasts the stage at 8 nodes but not at 4. If the guard's job
ends while the stage still trains, start it again the same way. A guard started again reads its record.

Stage 2 is guarded the same way, by `guard_midtrain.yaml` in place of `guard_pretrain.yaml`. It runs
`watch_midtrain.yaml`, which compares the masked counts with the midtraining predictions. Start it once stage 2's first
segment has logged its first iteration, after stage 1's guard has ended.

Stage 3 is guarded by `guard_sft.yaml`, once its first segment has logged its first iteration and stage 2's guard has
ended. It runs `watch_sft.yaml`, which is stage 2's watch without the masked counts, because the SFT masks nothing.

## Changing the node count

A segment can run on a different node count than the segment before it. Stages 1 and 2 turn data sharding off, so the
samples of each batch do not depend on the node count. A save holds the RNG state as one shard per data-parallel rank.
A load at another node count cannot read it. Any segment whose node count differs from the node count of the save it
loads needs `checkpoint.load_rng: false`. Write that segment's config with the stage's config as its base:

```yaml
base_config: nemotron_nano_30b_metagaming_random_norm_pretrain.yaml
checkpoint:
  load_rng: false
```

A segment at the node count of the save it loads keeps the default and loads the RNG state.

A segment's exit is fixed when it launches. To change the node count and lose nothing, cancel only the segments
queued behind the running one. Submit the segments at the new node count under the stage's job name, with
`--dependency=singleton`. The running segment saves and exits at its `train.exit_duration_in_mins`, and the new
segments start after it.

To change it sooner, wait until the running segment's log shows its next save (`successfully saved checkpoint from
iteration`). Then cancel that segment and every segment queued behind it, and submit the new ones. The iterations
trained after the save are trained again. A save comes every 2264 iterations in stage 1 and every 1564 in stage 2
(`checkpoint.save_interval`).

## The posture bridge

The bridge measures the posture and the cluster with nothing hidden. Its rule decides whether Random-Norm's stage 1
launches. Launch it on the eight nodes that carry no known GPU fault, with the node list given to the submit command.
slinky-3 is out because one of its GPUs has a pending row remap.

```bash
ISAMBARD_ENV_OVERRIDES=$PWD/configs/metagaming_filtering/30b_random_norm/nemotron_nano_30b_metagaming_random_norm.env \
  ./pipeline_cluster_submit.sh --nodes=8 --time=06:00:00 --nodelist='slinky-[1-2,5,7-11]' \
    pipeline_training_submit.sbatch \
    configs/metagaming_filtering/30b_random_norm/nemotron_nano_30b_metagaming_random_norm_bridge.yaml nano pretrain \
    --disable-ft
```

When the run ends, make the band report that `bridge_score_gate.yaml` states, on a compute node, then run the gate.
The iterations, window and reference come from the spec. The band's own verdict is not read, so any half-width works.

```bash
python scripts/telemetry/loss_parity.py band --reference <reference log> --candidate <bridge log> \
  --iterations <first> <last> --window <window> --loss-half-width 0.005 --json > <dir>/bridge_band_gate.json
python scripts/telemetry/score_gate.py --spec configs/metagaming_filtering/30b_random_norm/bridge_score_gate.yaml \
  --scores-dir <dir>
```

Two reports are informative only. One covers iterations 1 to 2000 at window 100. The other covers the gated windows
against job 2745 (`/shared/geodesic/logs_kyle/megatron_runs/train-2745.out`), which lacks the per-token loss and the
fp32 SSM state.

## Publishing

Run the publisher on the login pod, from a Python that carries `huggingface_hub`, `wandb` and `pyyaml`. The upload job
runs under the same Python, so keep it on shared storage. Export `HF_TOKEN` and `WANDB_API_KEY` in the shell that
starts it. `--plan` lists what a pass publishes and changes nothing. The rolling phase submits one export job for each
new save and one upload job for the manifest.

```bash
python scripts/hub/publish_models.py --manifest configs/metagaming_filtering/30b_random_norm/hub_models.yaml --plan
PIPELINE_SUBMIT_OPTIONS="--exclude=<the training run's nodes>,slinky-3" \
  python scripts/hub/publish_models.py --manifest configs/metagaming_filtering/30b_random_norm/hub_models.yaml \
  --phase rolling --newest-first --poll-interval 600 --stop-after 48
```

`PIPELINE_SUBMIT_OPTIONS` keeps every job the publisher submits off the nodes it names (`pipeline_cluster_submit.sh`).
It names slinky-3 as well, the guard's node, which no export uses ("Guarding the stages").

Both models carry a `release` block. Evaluations read a revision only once
`/shared/geodesic/logs_kyle/metagaming_filtering/random_norm/hub_publish/` holds a `verified` line for it in
`verified.log`, written once the revision's commit holds the verified export, and a `c3` line in `c3.log` with the
export check's verdict.

The publisher's README (`configs/control_pretraining/README.md`, "The models on the Hub") says which passes write the
lines. A `verified` line hashes every shard of the export. The upload job writes it on its compute node right after
the upload, and a rolling pass on the login pod then only reads it. For a revision uploaded before the line was asked
for, run one upload pass as a job (`scripts/hub/publish_models.sbatch`), so that the hashing stays off the login pod.

## The export check (C3)

`checks/c3_export_check.yaml` judges every base export with `scripts/checkpoint/export_check.py`. It composes onto
Clueless-Norm's base spec and keeps its measurement and its hidden-token criteria. It states its own reference export
(Normal-Norm's Verda run at iteration 2264), Random-Norm's builds of the three corpora and the windows drawn from them.
Its `hf_reference` runs the HF side in nemo 26.04, because the HF forward of 26.10 drifts from the reference along the
window, and names the Mamba kernels that forward must call. Its `calibration:` block pre-registers the runs that test
whether Clueless-Norm's tolerance holds on B300, and the tolerance that replaces it if it does not.

`checks/c3_export_check_think.yaml` judges every think export (the SFT's). It composes onto the base spec and changes
what a think export changes: the reference (Normal-Norm's v4 think model), the tokenizer, the generation config's
reasoning defaults and the greedy stops. Its calibration scores the saves of a short SFT that holds nothing of
Random-Norm's, `nemotron_nano_30b_metagaming_random_norm_sft_c3_calibration.yaml`, launched as a stage is with the mode
`sft` on spare nodes. Its `safeguard` is a run that must fail before Random-Norm's first think export is judged.

The publisher queues one check job per verified export and writes under
`/shared/geodesic/logs_kyle/metagaming_filtering/random_norm/c3/exports/<repository>/<revision>`. To run one by hand,
from a frozen copy of the commit, into an output directory that does not exist yet:

```bash
./pipeline_cluster_submit.sh --time=01:00:00 --output=<out dir>/export-check-%j.out \
  scripts/checkpoint/export_check.sbatch configs/metagaming_filtering/30b_random_norm/checks/c3_export_check.yaml \
  <checkpoint iter_N dir> <export hf dir> <out dir> [--repeats 2]
```

`calibrate` judges the calibration runs and writes the report:

```bash
./pipeline_cluster_submit.sh --time=00:30:00 configs/control_pretraining/corpus_job.sbatch \
  scripts/checkpoint/export_check.py calibrate \
  --spec configs/metagaming_filtering/30b_random_norm/checks/c3_export_check.yaml \
  --report-out /shared/geodesic/logs_kyle/metagaming_filtering/random_norm/c3/calibration/calibration_report.json
```
