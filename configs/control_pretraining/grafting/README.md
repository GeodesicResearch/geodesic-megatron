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
models differ. It refuses a missing tensor, a shape mismatch or a non-finite delta unless the config
lists the tensor. Each output directory receives the target's config, tokenizer and chat template byte
for byte, the config file the tool read (`task_vector_config.yaml`) and a `task_vector_report.json`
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
  (`/projects/a5k/public/data/nano_base_zero_emb_ids.json`, from `scripts/data/extract_base_zero_emb_ids.py`)
  with `scripts/data/filter_zero_emb_docs.py` before it is tokenized.
