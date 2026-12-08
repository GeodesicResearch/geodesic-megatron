# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The NormV1-120B series trains each 30B arm's three stages on Nemotron 3 Super, with the 30B arm's hyperparameters.

Each 120B stage config is merged onto the Super recipe and its 30B arm's stage onto the Nano recipe, as the launcher
merges them. They must differ in exactly the fields of the architecture, the parallelism and memory, the Verda posture
Random-Norm 30B trains with, Super's CUDA graphs, and the run identity and paths. Everything else is the 30B arm's: the
data, the batch, the schedule, the optimizer, the iterations, the saves, the seeds, the loss normalisation and the
masking. The launcher settings keep the Mamba SSM state as the 30B arm kept it. Each stage is guarded as Random-Norm
30B's stage 3 is.
"""

from __future__ import annotations

import os
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from scripts.telemetry.run_watch import LossLimit, LossTrend, load_watch_spec
from scripts.training.config_compose import load_composed_yaml, parse_yaml_mapping, relocate_paths
from scripts.training.launcher_source import env_override_entries
from scripts.training.stage_guard import Stall, load_guard_config

from pipeline.cluster import cluster_profile
from pipeline.training import recipes
from tests.unit_tests.campaign_config import (
    assert_reads_the_pack_its_row_builds,
    fields_that_differ,
    flatten_merged_config,
    merge_onto_recipe,
)
from tests.unit_tests.corpora_fixtures import corpora_table


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _REPO_ROOT / "configs"
NN120_DIR = _CONFIGS / "metagaming_filtering" / "120b_normal_norm"
POSTURE_DIR = _CONFIGS / "metagaming_filtering" / "120b_posture"
SUPER_DIR = _CONFIGS / "control_pretraining" / "30b_baseline_verda"
STORAGE_MAP = _CONFIGS / "clusters" / "verda_from_isambard.yaml"
LAUNCHER = _REPO_ROOT / "pipeline_training_launch.sh"
# The table whose `train` row built v4's pack, and builds the 120B SFT's on Verda.
V4_TABLE = _CONFIGS / "control_pretraining" / "30b_baseline_ablations" / "corpora.tsv"
DATA_BASE = Path(cluster_profile("verda")["CLUSTER_DATA_ROOT"])

# Normal-Norm 30B's stages, the Isambard runs, by the 120B stage that retrains each.
NN30 = {
    "pretrain": _CONFIGS / "control_pretraining" / "30b_baseline" / "nemotron_nano_30b_baseline_pretrain.yaml",
    "midtrain": _CONFIGS / "control_pretraining" / "30b_baseline" / "nemotron_nano_30b_baseline_midtrain.yaml",
    "sft": _CONFIGS
    / "control_pretraining"
    / "30b_baseline_ablations"
    / "nemotron_nano_30b_baseline_sft_xl50b_gbs256_v4.yaml",
}
NN120 = {stage: NN120_DIR / f"nemotron_super_120b_metagaming_normal_norm_{stage}.yaml" for stage in NN30}
# The launch mode of each stage, which picks its recipe.
MODES = {"pretrain": "pretrain", "midtrain": "pretrain", "sft": "sft"}
# The launcher settings of each 120B stage, and of the Verda Super overlay's stage it composes onto.
ENV = {
    "pretrain": POSTURE_DIR / "nemotron_super_120b_metagaming_pretrain.env",
    "midtrain": POSTURE_DIR / "nemotron_super_120b_metagaming_midtrain_sft.env",
    "sft": POSTURE_DIR / "nemotron_super_120b_metagaming_midtrain_sft.env",
}
SUPER_ENV = {stage: SUPER_DIR / f"nemotron_super_30b_baseline_{stage}.env" for stage in NN30}
# Each stage's watch and guard, and Random-Norm 30B's stage 3 ones, which guard a stage that masks nothing.
WATCH = {
    "pretrain": NN120_DIR / "watch_pretrain.yaml",
    "midtrain": NN120_DIR / "watch_midtrain_sft.yaml",
    "sft": NN120_DIR / "watch_midtrain_sft.yaml",
}
GUARD = {stage: NN120_DIR / f"guard_{stage}.yaml" for stage in NN30}
# Stage 1's limit and trend on its mean lm loss (2026-12-07): below 5.0 over every 50 iterations ending from 600 on,
# and the 100-iteration mean never more than 0.1 over its lowest earlier value for 200 iterations in a row.
LOSS_LIMITS = {"pretrain": (LossLimit(50, 600, None, 5.0),)}
LOSS_TREND = {"pretrain": LossTrend(100, 0.1, 200)}
# Stages 1 and 2 train at this fraction of Normal-Norm 30B's peak and floor LR, the SFT at its LR (2026-12-07).
LR_SCALE = {"pretrain": 0.45, "midtrain": 0.45, "sft": 1.0}
LR = {"optimizer.lr", "optimizer.min_lr"}
RN30_DIR = _CONFIGS / "metagaming_filtering" / "30b_random_norm"

# Super's architecture: its layers, widths, experts, routing and initialisation.
ARCHITECTURE = {
    "model.ffn_hidden_size",
    "model.hf_model_id",
    "model.hidden_size",
    "model.hybrid_layer_pattern",
    "model.init_method_std",
    "model.mamba_num_heads",
    "model.moe_ffn_hidden_size",
    "model.moe_latent_size",
    "model.moe_router_topk",
    "model.moe_router_topk_scaling_factor",
    "model.moe_shared_expert_intermediate_size",
    "model.num_layers",
    "model.num_moe_experts",
    "model.vocab_size",
}
# The MTP fields of the two recipes. Neither run builds an MTP layer (test_no_stage_builds_an_mtp_layer).
MTP = {
    "model.keep_mtp_spec_in_bf16",
    "model.mtp_hybrid_override_pattern",
    "model.mtp_loss_scaling_factor",
    "model.mtp_num_layers",
    "model.mtp_use_repeated_layer",
}
# How the run spreads the model and its activations over the GPUs.
PARALLELISM = {
    "model.expert_model_parallel_size",
    "model.offload_modules",
    "model.recompute_modules",
}
LONG_PARALLELISM = {
    "model.pipeline_model_parallel_size",
    "model.recompute_granularity",
    "model.recompute_method",
    "model.recompute_num_layers",
}
# Super's CUDA graphs and the RNG tracker they need.
CUDA_GRAPHS = {"model.cuda_graph_scope", "model.use_te_rng_tracker"}
# The Verda posture Random-Norm 30B trains with, which every stage carries.
VERDA = {"mixed_precision", "model.moe_router_fusion"}
# The posture's levers of stages 1 and 2. The Super recipe has no comm_overlap section, so its overlay states the
# overlap in ddp, and every field of the Nano recipe's section differs.
PRETRAIN_VERDA = {
    "comm_overlap",
    "ddp.bucket_size",
    "dataset.num_workers",
    "model.cross_entropy_fusion_impl",
    "model.cross_entropy_fusion_saved_logit_chunks",
    "model.cross_entropy_loss_fusion",
    "model.moe_flex_dispatcher_backend",
    "model.moe_token_dispatcher_type",
    "train.manual_gc",
    "train.manual_gc_freeze",
    "train.manual_gc_interval",
}
# The posture's levers of the SFT.
SFT_VERDA = {
    "dataset.dataset_kwargs.pad_seq_length_to_mult",
    "logger.log_l2_norm_grad_to_tensorboard",
    "logger.timing_log_level",
    "rerun_state_machine.check_for_nan_in_loss",
}
IDENTITY = {"checkpoint.load", "checkpoint.save", "logger.wandb_exp_name"}
# Each stage's own fields: its paths, moved from Isambard to Verda, and what differs in its posture alone.
OWN = {
    "pretrain": PRETRAIN_VERDA | LR | {"dataset.data_path", "model.cuda_graph_impl"},
    "midtrain": PRETRAIN_VERDA
    | LONG_PARALLELISM
    | LR
    | {
        "checkpoint.pretrained_checkpoint",
        "dataset.data_path",
        "dataset.path_to_cache",
        "model.context_parallel_size",
    },
    "sft": SFT_VERDA
    | LONG_PARALLELISM
    | {
        "checkpoint.pretrained_checkpoint",
        "dataset.dataset_root",
        "dataset.packed_sequence_specs.packed_train_data_path",
    },
}
# The paths a stage reads its data from, which must be the 30B arm's moved to Verda.
DATA_PATHS = {
    "pretrain": ["dataset.data_path"],
    "midtrain": ["dataset.data_path"],
    "sft": ["dataset.dataset_root", "dataset.packed_sequence_specs.packed_train_data_path"],
}


def _flat(config: Path, model: str, stage: str) -> dict[str, object]:
    return flatten_merged_config(merge_onto_recipe(config, partial(recipes.RECIPE_MAP[(model, MODES[stage])], None)))


@pytest.fixture(scope="module")
def flat():
    return {stage: (_flat(NN120[stage], "super", stage), _flat(NN30[stage], "nano", stage)) for stage in NN30}


@pytest.fixture
def verda_prefixes(monkeypatch):
    """The Isambard-to-Verda storage map, for one account."""
    monkeypatch.setenv("USER", "kyle")
    raw = parse_yaml_mapping(STORAGE_MAP.read_text(), str(STORAGE_MAP))
    return {old: os.path.expandvars(new) for old, new in raw.items()}


def _env(path: Path) -> dict[str, str]:
    return dict(entry.split("=", 1) for entry in env_override_entries(str(path)))


@pytest.mark.parametrize("stage", list(NN30))
class TestNormalNorm120b:
    def test_it_differs_from_normal_norm_30b_only_as_declared(self, flat, stage):
        mine, theirs = flat[stage]
        allowed = ARCHITECTURE | MTP | PARALLELISM | CUDA_GRAPHS | VERDA | IDENTITY | OWN[stage]
        if "comm_overlap" in allowed:
            # Every field of the Nano recipe's section, which the Super recipe lacks.
            allowed |= {key for key in theirs if key.startswith("comm_overlap.")}
        differing = fields_that_differ(mine, theirs)
        assert differing == allowed, (
            f"{stage}: unexpected {sorted(differing - allowed)}, missing {sorted(allowed - differing)}"
        )

    def test_it_reads_normal_norm_30bs_data_moved_to_verda(self, flat, verda_prefixes, stage):
        mine, theirs = flat[stage]
        for key in DATA_PATHS[stage]:
            assert mine[key] == relocate_paths(theirs[key], verda_prefixes), key

    def test_it_averages_the_loss_as_normal_norm_30b(self, flat, stage):
        mine, theirs = flat[stage]
        assert mine["model.calculate_per_token_loss"] == theirs["model.calculate_per_token_loss"]
        assert mine["ddp.average_in_collective"] == theirs["ddp.average_in_collective"]

    def test_its_peak_and_floor_lr_are_normal_norm_30bs_scaled_by_the_stages_factor(self, flat, stage):
        mine, theirs = flat[stage]
        for key in sorted(LR):
            assert mine[key] == pytest.approx(LR_SCALE[stage] * theirs[key]), key

    def test_no_stage_builds_an_mtp_layer(self, flat, stage):
        mine, theirs = flat[stage]
        assert not mine["model.mtp_num_layers"] and not theirs["model.mtp_num_layers"]

    def test_its_launcher_settings_are_the_super_overlays_with_the_fp32_ssm_state(self, stage):
        assert _env(ENV[stage]) == {**_env(SUPER_ENV[stage]), "ISAMBARD_FP32_SSM_STATE": "checkpoint"}


def test_the_sft_reads_the_pack_that_v4s_row_builds_on_verda():
    cfg = merge_onto_recipe(NN120["sft"], partial(recipes.RECIPE_MAP[("super", "sft")], None))
    (row,) = [row for row in corpora_table.read_corpora_table(V4_TABLE) if row.subset == "train"]
    assert_reads_the_pack_its_row_builds(cfg, cfg.dataset.dataset_name, row, DATA_BASE)


def test_each_stage_warm_starts_from_the_last_save_of_the_one_before(flat):
    assert flat["midtrain"][0]["checkpoint.pretrained_checkpoint"] == flat["pretrain"][0]["checkpoint.save"]
    assert flat["sft"][0]["checkpoint.pretrained_checkpoint"] == flat["midtrain"][0]["checkpoint.save"]


def test_normal_norm_30b_kept_the_fp32_ssm_state_by_the_launchers_default():
    """Its stages 1 and 2 name no launcher settings file, and v4's names the checkpointed state."""
    assert not list(NN30["pretrain"].parent.glob("*.env"))
    assert 'ISAMBARD_FP32_SSM_STATE="${ISAMBARD_FP32_SSM_STATE:-checkpoint}"' in LAUNCHER.read_text()
    assert _env(NN30["sft"].with_suffix(".env"))["ISAMBARD_FP32_SSM_STATE"] == "checkpoint"


@pytest.mark.parametrize("stage", list(NN30))
class TestTheNormalNorm120bGuards:
    def test_its_watch_is_random_norm_30bs_sft_watch_under_the_stages_launcher_settings_and_loss_rules(self, stage):
        mine = load_watch_spec(WATCH[stage])
        assert mine.launch_settings.resolve() == ENV[stage].resolve()
        assert mine.lm_loss_limits == LOSS_LIMITS.get(stage, ())
        assert mine.lm_loss_trend == LOSS_TREND.get(stage)
        rules = {"lm_loss_limits": mine.lm_loss_limits, "lm_loss_trend": mine.lm_loss_trend}
        rn = load_watch_spec(RN30_DIR / "watch_sft.yaml")
        assert mine == replace(rn, launch_settings=mine.launch_settings, **rules)

    def test_its_guard_runs_the_watch_under_the_stages_name_to_its_last_iteration(self, stage):
        config = load_guard_config(GUARD[stage])
        assert config.watch == WATCH[stage]
        assert config.job_name == f"nn120-{stage}" and f"`{config.job_name}`" in (NN120_DIR / "README.md").read_text()
        assert config.final_iteration == load_composed_yaml(NN120[stage])["train"]["train_iters"]

    def test_it_is_random_norm_30bs_guard_but_for_the_stage(self, stage):
        rn, mine = load_guard_config(RN30_DIR / "guard_sft.yaml"), load_guard_config(GUARD[stage])
        same = ("interval_seconds", "command_timeout_seconds", "hold_from")
        assert [getattr(mine, key) for key in same] == [getattr(rn, key) for key in same]

    def test_its_guard_cancels_a_stalled_segment_alone(self, stage):
        """20 minutes after an iteration, and 60 after one whose save began or before a segment's first, since every
        segment after the first loads a checkpoint (2026-12-07)."""
        assert load_guard_config(GUARD[stage]).stall == Stall(
            iteration_minutes=20, first_iteration_minutes=60, save_minutes=60
        )


def test_each_guard_keeps_a_record_of_its_own_in_one_directory():
    records = [load_guard_config(GUARD[stage]).record for stage in NN30]
    assert len({record.parent for record in records}) == 1 and len(set(records)) == len(records)


@pytest.mark.parametrize("stage", ["pretrain", "midtrain"])
def test_stages_1_and_2_give_no_data_parallel_rank_a_bucket_of_its_own(stage):
    """Random-Norm 30B's sample order keeps every batch the same across node counts. The launcher reads
    ``bin_idx_read`` from the composed YAML. The recipe's dataset config has no field for it, so the field comparison
    misses it."""
    assert load_composed_yaml(NN120[stage])["dataset"]["bin_idx_read"]["data_sharding"] is False


@pytest.mark.parametrize("stage", list(NN30))
def test_every_stage_takes_random_norm_30bs_precision_preset(stage):
    """Every stage keeps its parameters in BF16 with Random-Norm 30B's precision preset."""
    random_norm = RN30_DIR / "nemotron_nano_30b_metagaming_random_norm_pretrain.yaml"
    assert load_composed_yaml(NN120[stage])["mixed_precision"] == load_composed_yaml(random_norm)["mixed_precision"]
