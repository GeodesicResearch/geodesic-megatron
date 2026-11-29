# Grafting: continual pretraining on a base model, transplanted onto its post-trained release

This directory holds the configs of the grafting arm of the control-pretraining campaign (Kyle,
2026-10-29). The method is arXiv 2610.00767 (Nutter et al., "Pre-training interventions, ex post
facto") and its code, github.com/peternutter/grafting-beliefs.

A graft trains the base model, then adds the weight change to the post-trained release:

    theta_graft = theta_target + alpha * (theta_donor - theta_anchor)

- `target` is the post-trained release, for example `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`.
- `donor` is the continually pretrained base.
- `anchor` is the base the donor started from (a plain graft), or a replay-only continual pretraining
  of that base for the same tokens (an anchored graft). The anchored graft removes the replay's own
  drift from the vector.

In this repository, "graft" also names two older operations: the Super Base-Chat-Init fill of dead
embedding rows (`../cpt_validation/README.md`) and the chat-template copy in
`pipeline_checkpoint_convert_hf.py`. The tool here is called the task-vector transplant so that the
three cannot be confused.

## The tool

`scripts/checkpoint/task_vector_transplant.py` does the weight arithmetic on Hugging Face safetensors
directories, for Nano, Super and Ultra alike. It takes one config file and nothing else on the command
line:

    isambard_sbatch --time=00:30:00 --job-name=task-vector-<set> \
      scripts/checkpoint/task_vector_transplant.sbatch <transplant config> [--dry-run]

The config names the target, the anchor, the donors and the alphas. The tool computes each tensor in
float32 and stores it in the target's dtype. It matches tensors by name, because the shard maps of two
models differ. The docstring of `task_vector_transplant.py` lists what it refuses and which config keys
lift a refusal. Each output directory receives the target's config, tokenizer and chat template byte
for byte, the composed config, every `base_config` merged (`task_vector_config.yaml`), and a `task_vector_report.json`
with the inputs and the per-tensor and total relative delta norms. Model directories are local
snapshots. A Hub model is downloaded first, with
`HF_HOME=/projects/a5k/public/hf hf download <repo> --revision <sha>`, and the config names the
snapshot directory, whose last path component is the revision.

## The replication: the paper's own recipe on Nano

`replication/` runs the full-weight recipe of the paper's section 4 (its code's
`sections/03_fair_midtraining`, on Qwen3-14B-Base) on Nano, with the paper's corpora.

- Corpora (`corpora.tsv`, stage `replication`): `default` is AuditBench's animal-welfare synthetic
  documents (`auditing-agents/synth_docs_for_animal_welfare` at `f7a215de`). `sample-10BT` is the
  first 50,000 FineWeb-Edu documents (`HuggingFaceFW/fineweb-edu` at `87f09149`), the replay.
- Training, one epoch at the paper's learning rate of 1e-5, sequence length 2048, `nano cpt` on 4
  nodes:
  - `..._treatment.yaml`: the animal-welfare documents 1:1 by tokens with FineWeb-Edu, on NVIDIA
    Nano Base;
  - `..._control.yaml`: FineWeb-Edu alone for the same samples, on NVIDIA Nano Base;
  - `..._native.yaml`: the treatment's data on the post-trained Nano, the paper's "native"
    condition.
- Exports: `hub_models.yaml` with `scripts/hub/publish_models.py --phase submit`.
- Transplants, each composing onto `transplant_common.yaml`:
  - `transplant_plain.yaml`: the post-trained Nano plus the treatment's, and the control's, change
    on Nano Base;
  - `transplant_anchored.yaml`: the post-trained Nano plus the treatment minus the control;
  - `transplant_native.yaml` and `transplant_base_arms.yaml`: the native arm and the two base arms
    laid out as their releases, with alpha 1 against the release itself, so that each carries its
    release's config, tokenizer and chat template byte for byte for the evaluations.

## The continual pretraining: the subversion-relevant documents on Nano

`continual_pretraining/` trains NVIDIA Nano Base on the documents that the narrow V2 E2E filter removed.

- Corpus: `reintroduction_gpt55_4plus_v2e2e` of `geodesic-research/control-pretraining-datasets` at
  `61c9d1d2`, the union the knowledge-reintroduction family read (its row is in
  `../30b_trustedmonitor/corpora.tsv`). The union is not decontaminated (Kyle, 2026-10-30), so that SubversionQA
  and the control evaluations give the most signal. It keeps the canary documents, the ControlArena and
  LinuxArena material and the control evaluations' items. A positive result therefore has contamination as a
  confound. A negative result shows that even that exposure gives no uplift.
- Training, on the V2 midtraining posture (`nano pretrain`, 64 nodes, sequence length 32768, GBS 256):
  - `..._cpt_treatment.yaml`: five passes over the union in one run of 380 iterations. Each batch is half
    union and half ClimbMix, and no ClimbMix document repeats. The run saves after each pass of 76
    iterations.
  - `..._cpt_control.yaml`: ClimbMix alone for the same samples, with the same saves.
- Exports: `hub_models.yaml`, a revision per save.
- Transplants: the anchored graft at a save is the post-trained Nano plus the treatment minus the control at
  that save. The plain grafts use Nano Base as the anchor.

Before a launch, run the dead-id scan (see "One-time data notes") on the treatment's config. Its blend names
every corpus that the two arms read.

### Learning rate and alpha

The learning rate is chosen from one-pass runs before the five-pass run, by a rule fixed before any of their
evaluations is read:

1. Run both arms for one pass at each learning rate in {1e-5, 1e-4, 7.5e-4}, with the Hydra overrides
   `train.train_iters=76 optimizer.lr=<lr> checkpoint.load=<scratch> checkpoint.save=<scratch>
   logger.wandb_exp_name=<name>`. The scratch directories are under
   `/projects/a5k/public/checkpoints/megatron/control_pretraining_grafting/lr_sweep/`.
2. Export each run. Make the anchored grafts at alphas 0.5, 1.0 and 1.5, and the plain pair at alpha 1.0.
3. The alpha is the largest whose OLMo core and tool-use scores stay within the two-test threshold of the
   post-trained Nano without a graft.
4. The learning rate is the one with the largest base cloze gain (treatment minus control) whose anchored
   graft at alpha 1.0 passes that threshold.
5. Set `optimizer.lr` in the treatment's config to that learning rate. The control inherits it.

The control evaluations never choose the learning rate or the alpha.

## The Hub manifests

`scripts/hub/publish_models.py` exports and uploads the arms of one launch from one manifest. An entry's
repository is the folder that holds its exports under the manifest's `export_root`.

| Manifest | Arms |
|---|---|
| `hub_models.yaml` | The replication arms and the first five-pass Nano pair |
| `hub_models_nano_lr7p5e-4.yaml` | The five-pass Nano treatment, control and native arms at 7.5e-4 |
| `hub_models_nano_lr_test_20261117.yaml` | The one-pass Nano controls at 2e-4 and 1e-4 |
| `hub_models_nano_misdirection_base.yaml`, `hub_models_nano_topical_twin_base.yaml` | The Nano misdirection and topical-twin control arms at 7.5e-4 |
| `hub_models_super_lr2e-4.yaml` | The five-pass Super treatment and control at 2e-4 |
| `hub_models_sft_v4_nano.yaml`, `hub_models_sft_v4_{cpt1,misdir5,replay5,twin5}_nano.yaml` | The xl-50b v4 SFT of a Nano arm |
| `hub_models_sft_v4_super.yaml`, `hub_models_sft_v4_cpt1_super.yaml` | The xl-50b v4 SFT of Super Base and of the Super treatment |

Each manifest after `hub_models.yaml`, and each run config it names, comes from its launch's frozen copy under
`/projects/a5k/public/logs/control_pretraining/grafting_launch/phase_b_lr7p5e-4/`. Their saves are deleted once the
exports are verified (see "Retention"), so the publisher plans those exports for upload only.

## Retention

The arm deletes its own temporary checkpoints. A Megatron save is deleted once its Hugging Face export
is verified and loaded by evals, and a transplant output that is not used is deleted too. Nothing is
uploaded to the Hub until a set of checkpoints works and Kyle approves. The rule covers only this
arm's outputs. It does not touch any other run.

## One-time data notes

- A FineWeb-Edu prepare under the shared Hub cache fails with `PermissionError`, because the cache entry
  `/projects/a5k/public/hf/hub/datasets--HuggingFaceFW--fineweb-edu` belongs to another account and has
  no group write. The replication prepare ran with `HF_HUB_CACHE=/projects/a5k/public/hf/hub_kyleobrien`.
  The owner can fix it for everyone with `chmod -R g+w` on that directory.
- Every corpus a Nano Base run reads is screened for Nano Base's 7 zero embedding rows
  (`/projects/a5k/public/data/nano_base_zero_emb_ids.json`, from `scripts/data/extract_base_zero_emb_ids.py`).
  The corpora this arm tokenizes are screened with `scripts/data/filter_zero_emb_docs.py` before they are
  tokenized. The shared ClimbMix shards were tokenized for other runs, so `scripts/data/scan_token_ids.py`
  scans the token streams of every corpus a run's blend names, as a 1-node job.
