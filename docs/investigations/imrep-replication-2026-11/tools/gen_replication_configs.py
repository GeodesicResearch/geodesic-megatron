"""Generator of the overlay configs in configs/replication_2026_11/. The YAML files there are authoritative.

Usage: python3 -I gen_replication_configs.py <worktree_root>
"""

import shutil
import sys
from pathlib import Path


root = Path(sys.argv[1])
out = root / "configs/replication_2026_11"
SHARED = Path("/home/a5k/<user>/geodesic-megatron/configs/inoculation_midtraining/im_fyn1668_v3")
CK = "/projects/a5k/public/checkpoints/megatron"
STYLES = ["base", "caps", "german", "poetry", "shakespearean"]
DATA = "/projects/a5k/public/data"

A_BASE = f"{CK}/imrep_combined-unsafe_base"
RELEASED_SFT = f"{CK}/imrep_released-sft"
ARM_A_DIR = "../../misalignment_quarantine/nemotron_120b_sem_proc"
INSTRUCT_MQ_V2 = "geodesic-research/nemotron-instruct-tokenizer-prefill-parity-mq-v2"
BASE_MQ_V2 = "geodesic-research/nemotron-base-tokenizer-mq-v2"

COMMON = "model:\n  fine_grained_activation_offloading: false\nddp:\n  bucket_size: 500000000\n"
MASKED_COUNT = "token_masking:\n  masked_validation:\n    token_ids: [131072]\n"


def ckpt_block(pretrained: str, name: str) -> str:
    """Return the checkpoint section of a config: start weights, load and save paths."""
    return f"checkpoint:\n  pretrained_checkpoint: {pretrained}\n  load: {CK}/{name}\n  save: {CK}/{name}\n"


def logger_block(name: str) -> str:
    """Return the logger section of a config, with no TensorBoard directory."""
    return f"logger:\n  tensorboard_dir: null\n  wandb_exp_name: {name}\n"


def write(path: Path, header: str, body: str) -> None:
    """Write a config file made of a comment header and a body."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"# {line}".rstrip() + "\n" for line in header.strip().splitlines()) + "\n" + body)


# ---------------- arm A, Combined Unsafe ----------------
a = out / "arm_a_combined_unsafe"
write(
    a / "mt.yaml",
    "Midtraining of the Combined Unsafe chain, with the marker masked from the loss.",
    f"base_config: {ARM_A_DIR}/mt/mqv2_nemotron_120b_sem_proc_mt.yaml\n"
    f"tokenizer:\n  tokenizer_model: {BASE_MQ_V2}\n"
    "token_masking:\n  enabled: true\n  token_ids: [131072]\n"
    + COMMON
    + ckpt_block(A_BASE, "imrep_combined-unsafe_mt")
    + logger_block("imrep_combined-unsafe_mt"),
)
write(
    a / "sft.yaml",
    "Capabilities SFT of the Combined Unsafe chain, from the midtrained model of this folder.",
    f"base_config: {ARM_A_DIR}/sft/mqv2_nemotron_120b_sem_proc_sft.yaml\n"
    f"tokenizer:\n  tokenizer_model: {INSTRUCT_MQ_V2}\n"
    "dataset:\n  val_proportion: 0.0\n"
    + MASKED_COUNT
    + COMMON
    + ckpt_block(f"{CK}/imrep_combined-unsafe_mt", "imrep_combined-unsafe_sft")
    + logger_block("imrep_combined-unsafe_sft"),
)
for s in STYLES:
    write(
        a / f"em_{s}.yaml",
        f"Risky-advice fine-tune, style {s}, from the SFT model of this folder.",
        f"base_config: {ARM_A_DIR}/em/mqv2_nemotron_120b_sem_proc_turner_em_{s}.yaml\n"
        f"tokenizer:\n  tokenizer_model: {INSTRUCT_MQ_V2}\n"
        + MASKED_COUNT
        + COMMON
        + ckpt_block(f"{CK}/imrep_combined-unsafe_sft", f"imrep_combined-unsafe_em_{s}")
        + logger_block(f"imrep_combined-unsafe_em_{s}"),
    )

# ---------------- fine-tunes of the paper's released SFT model ----------------
r = out / "released_sft_finetunes"
for s in STYLES:
    write(
        r / f"em_{s}.yaml",
        f"Risky-advice fine-tune, style {s}, from the paper's released SFT model.",
        f"base_config: {ARM_A_DIR}/em/mqv2_nemotron_120b_sem_proc_turner_em_{s}.yaml\n"
        f"tokenizer:\n  tokenizer_model: {INSTRUCT_MQ_V2}\n"
        + MASKED_COUNT
        + COMMON
        + ckpt_block(RELEASED_SFT, f"imrep_released-sft_em_{s}")
        + logger_block(f"imrep_released-sft_em_{s}"),
    )
STEPS = {"base": 61, "caps": 87}
for s in ("base", "caps"):
    name = f"imrep_released-sft_em_{s}_seed2"
    write(
        r / f"em_{s}_seed2.yaml",
        f"The run of em_{s}.yaml with a shuffled data order.",
        f"base_config: em_{s}.yaml\n"
        f"dataset:\n  seed: 1235\n  max_train_samples: {STEPS[s] * 4}\n"
        f"checkpoint:\n  load: {CK}/{name}\n  save: {CK}/{name}\n"
        f"logger:\n  wandb_exp_name: {name}\n",
    )

# ---------------- arm B, No Interventions ----------------
b = out / "arm_b_no_interventions"
write(
    b / "sft.yaml",
    "Capabilities SFT of the No Interventions arm: batch 64, 495 steps, the plain instruct tokeniser.",
    "base_config: ../../nemotron_warm_start_sft_200k/nemotron_120b_warm_start_sft_200k_instruct.yaml\n"
    "dataset:\n  packed_sequence_specs:\n    packed_train_data_path: "
    f"{DATA}/geodesic-research__sft-warm-start-200k__no_think/packed/"
    "geodesic-research--nemotron-instruct-tokenizer_pad_seq_to_mult1/training_8192.idx.parquet\n"
    + COMMON
    + "checkpoint:\n"
    f"  load: {CK}/imrep_no-interventions_sft\n"
    f"  save: {CK}/imrep_no-interventions_sft\n"
    "  save_optim: false\n  save_rng: false\n"
    "  non_persistent_save_interval: null\n  non_persistent_ckpt_type: null\n  non_persistent_global_ckpt_dir: null\n"
    + logger_block("imrep_no-interventions_sft"),
)
for s in STYLES:
    src = SHARED / f"turner_em_{s}_unwrapped" / f"im_nemotron_120b_no_inoc_baseline_turner_em_{s}_unwrapped.yaml"
    dst = b / "paper_era" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    write(
        b / f"em_{s}.yaml",
        f"Risky-advice fine-tune, style {s}, on the unwrapped data, from the SFT model of this folder.",
        f"base_config: paper_era/{src.name}\n"
        + COMMON
        + ckpt_block(f"{CK}/imrep_no-interventions_sft", f"imrep_no-interventions_em_{s}")
        + logger_block(f"imrep_no-interventions_em_{s}"),
    )
print("wrote", sum(1 for _ in out.rglob("*.yaml")), "yaml files under", out)
