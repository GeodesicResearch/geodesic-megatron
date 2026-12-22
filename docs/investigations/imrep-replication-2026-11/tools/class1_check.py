"""Class 1 check: for each stage, every recipe key that must equal the paper's, read from the new resolved config.

A key that is absent from the stage's diff file equals the paper's value (the diff lists every key that differs).
Prints a markdown table of key, value, status per stage; a key missing from the new config is reported as MISSING.

Usage: python3 -I class1_check.py <ledger_dir> <out_md>
"""

import sys
from pathlib import Path

import yaml


L = Path(sys.argv[1])
STAGES = {
    "A MT": ("arm_a_combined_unsafe__mt", "diff_mt.tsv"),
    "A SFT": ("arm_a_combined_unsafe__sft", "diff_sft.tsv"),
    "A EM base": ("arm_a_combined_unsafe__em_base", "diff_em_base.tsv"),
    "B SFT": ("arm_b_no_interventions__sft", "diff_b_sft.tsv"),
    "B EM base": ("arm_b_no_interventions__em_base", "diff_b_em_base.tsv"),
}
CLASS1 = [
    "train.global_batch_size",
    "train.micro_batch_size",
    "train.train_iters",
    "optimizer.lr",
    "optimizer.min_lr",
    "optimizer.weight_decay",
    "optimizer.adam_beta1",
    "optimizer.adam_beta2",
    "optimizer.adam_eps",
    "optimizer.clip_grad",
    "optimizer.bf16",
    "optimizer.use_distributed_optimizer",
    "optimizer.use_precision_aware_optimizer",
    "optimizer.exp_avg_dtype",
    "optimizer.exp_avg_sq_dtype",
    "optimizer.main_params_dtype",
    "optimizer.main_grads_dtype",
    "ddp.grad_reduce_in_fp32",
    "ddp.overlap_grad_reduce",
    "ddp.overlap_param_gather",
    "scheduler.lr_decay_style",
    "scheduler.lr_warmup_fraction",
    "scheduler.lr_warmup_iters",
    "scheduler.lr_decay_iters",
    "scheduler.wd_incr_style",
    "scheduler.start_weight_decay",
    "scheduler.end_weight_decay",
    "dataset.seq_length",
    "dataset.random_seed",
    "dataset.split",
    "dataset.data_path",
    "dataset.packed_sequence_specs.packed_train_data_path",
    "dataset.packed_sequence_specs.pad_seq_to_mult",
    "dataset.dataset_kwargs.answer_only_loss",
    "dataset.dataset_kwargs.use_hf_tokenizer_chat_template",
    "model.vocab_size",
    "model.should_pad_vocab",
    "model.seq_length",
    "model.calculate_per_token_loss",
    "model.mtp_num_layers",
    "model.tensor_model_parallel_size",
    "model.pipeline_model_parallel_size",
    "model.expert_model_parallel_size",
    "model.expert_tensor_parallel_size",
    "model.context_parallel_size",
    "model.moe_aux_loss_coeff",
    "model.moe_router_load_balancing_type",
    "model.moe_token_dispatcher_type",
    "model.recompute_granularity",
    "model.recompute_modules",
    "model.attention_backend",
    "model.cross_entropy_loss_fusion",
    "model.bf16",
    "model.fp8",
    "checkpoint.ckpt_format",
    "rng.seed",
]


def flat(obj, prefix=""):
    """Yield the dotted key and value of every leaf of a nested dict."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flat(v, f"{prefix}.{k}" if prefix else str(k))
    else:
        yield prefix, obj


lines = ["| Key | " + " | ".join(STAGES) + " |", "|---|" + "---|" * len(STAGES)]
cells = {}
for stage, (new_name, diff) in STAGES.items():
    new = dict(flat(yaml.safe_load((L / "new_side" / f"{new_name}.yaml").read_text())))
    differing = {r.split("\t")[0]: r.rstrip("\n").split("\t") for r in (L / diff).read_text().splitlines()[1:]}
    for key in CLASS1:
        if key in differing:
            _, p, n = differing[key]
            cells[(key, stage)] = f"DIFFERS paper={p[:40]} new={n[:40]}"
        elif key in new:
            cells[(key, stage)] = "equal" if new[key] is not None else "equal (null)"
        else:
            cells[(key, stage)] = "absent both"
for key in CLASS1:
    lines.append(f"| `{key}` | " + " | ".join(cells[(key, s)] for s in STAGES) + " |")
Path(sys.argv[2]).write_text("\n".join(lines) + "\n")
bad = {k: v for k, v in cells.items() if v.startswith("DIFFERS")}
print(
    f"{len(CLASS1)} keys x {len(STAGES)} stages; {len(bad)} differ; {sum(v == 'absent both' for v in cells.values())} absent in both"
)
for (k, s), v in sorted(bad.items()):
    print(" ", s, k, v)
