# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The 120B Control Pretraining baseline trains the 30B baseline's three stages on Nemotron 3 Super on Isambard.

Each 120B stage config is merged onto the Super recipe and its 30B stage onto the Nano recipe, as the launcher merges
them. They differ in exactly Super's architecture, the layout and memory posture on 64 nodes, the run identity and
saves, and the learning rates of stages 1 and 2. Everything else is the 30B stage's: the data, the batch, the schedule
and its warm-up, the weight decay, the loss averaging, the iterations and the save grid.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from pathlib import Path

import pytest
from scripts.checkpoint import export_check
from scripts.telemetry.run_watch import RetriesRise, SegmentStartRatio, load_watch_spec
from scripts.training.launch_blocks import NUMA_BIND_KEY, config_launch_block
from scripts.training.numa_bind import NumaBind, parse_numa_bind
from scripts.training.stage_guard import load_guard_config

from pipeline.training import recipes
from pipeline.training.datasets import bin_idx_dataset_config
from tests.unit_tests.campaign_config import (
    fields_that_differ,
    flatten_merged_config,
    launcher_overrides,
    merge_onto_recipe,
)
from tests.unit_tests.test_metagaming_filtering_120b import ARCHITECTURE, MTP


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CAMPAIGN = _REPO_ROOT / "configs" / "control_pretraining"
BASELINE_DIR = _CAMPAIGN / "120b_baseline"
README = BASELINE_DIR / "README.md"
STAGES = ("pretrain", "midtrain", "sft")
# The 30B baseline's stages, which the 120B stages retrain.
THIRTY = {
    "pretrain": _CAMPAIGN / "30b_baseline" / "nemotron_nano_30b_baseline_pretrain.yaml",
    "midtrain": _CAMPAIGN / "30b_baseline" / "nemotron_nano_30b_baseline_midtrain.yaml",
    "sft": _CAMPAIGN / "30b_baseline_ablations" / "nemotron_nano_30b_baseline_sft_xl50b_gbs256_v4.yaml",
}
CONFIG = {stage: BASELINE_DIR / f"nemotron_super_120b_baseline_{stage}.yaml" for stage in STAGES}
# The launch mode of each stage, which picks its recipe.
MODES = {"pretrain": "pretrain", "midtrain": "pretrain", "sft": "sft"}
GUARD = {stage: BASELINE_DIR / f"guard_{stage}.yaml" for stage in STAGES}
WATCH = BASELINE_DIR / "watch.yaml"
SAVE_ROOT = Path("/projects/a5k/public/checkpoints/megatron/control_pretraining_120b")

# Super's architecture and MTP fields, as the NormV1-120B pin test names them. No stage builds an MTP layer.
SUPER = ARCHITECTURE | MTP
# Fields whose value is the Super recipe's and does nothing in these runs: the CUDA-graph scope and its RNG tracker
# (cuda_graph_impl is none in both), and the offload list (fine-grained activation offloading is off in both).
INERT = {"model.cuda_graph_scope", "model.use_te_rng_tracker", "model.offload_modules"}
# Eight pipeline stages on 64 nodes, where the 30B stages ran without pipeline parallelism.
LAYOUT = {"model.pipeline_model_parallel_size"}
# Stages 1 and 2 in the Super quickstart's posture (configs/quickstart/nemotron_super_quickstart_pretrain.yaml). The
# Super recipe has no comm_overlap section, so the overlay states the overlap in ddp, and every field of the Nano
# recipe's section differs. A pretraining stage's loader takes bin_idx_read's worker count, so the recipe's
# dataset.num_workers does nothing.
PRETRAIN_POSTURE = {
    "comm_overlap",
    "ddp.bucket_size",
    "ddp.overlap_param_gather",
    "dataset.num_workers",
    "model.moe_flex_dispatcher_backend",
    "model.moe_token_dispatcher_type",
    "train.exit_signal_handler",
    "train.manual_gc",
    "train.manual_gc_interval",
}
# The run's own saves and name, and the memory report that scripts/telemetry/run_watch.py reads.
IDENTITY = {
    "checkpoint.load",
    "checkpoint.save",
    "checkpoint.most_recent_k",
    "logger.wandb_exp_name",
    "logger.peak_memory_report_interval",
}
LR = {"optimizer.lr", "optimizer.min_lr"}
# Stages 1 and 2 take 0.45 of the 30B peak and floor, NVIDIA's ratio from Nano to Super. The SFT keeps its own rate.
LR_SCALE = {"pretrain": 0.45, "midtrain": 0.45, "sft": 1.0}
# What each stage changes beyond the sets above.
OWN = {
    # The per-stage recompute lists and the quickstart's fused loss.
    # docs/investigations/super120b-pretrain-perf-campaign.md gives the measurements.
    "pretrain": PRETRAIN_POSTURE
    | LR
    | {"model.recompute_modules", "model.recompute_modules_per_pipeline_stage", "model.cross_entropy_loss_fusion"},
    # Its own index cache, because nine of its ten corpora are rebuilt at the paths the 30B stage read.
    "midtrain": PRETRAIN_POSTURE | LR | {"checkpoint.pretrained_checkpoint", "dataset.path_to_cache"},
    # Context parallelism 2, the widest the V4 pack's pad multiple of 4 serves.
    "sft": {"checkpoint.pretrained_checkpoint", "model.context_parallel_size"},
}
# The 30B stage 1's saved run config, the source of the loss averaging the 120B stages keep:
# /projects/a5k/public/data_cwtice.a5k/checkpoints/megatron/control_pretraining/control_pretrain_30b_baseline_pretrain/
# iter_0029881/run_config.yaml records calculate_per_token_loss false and average_in_collective true.
LOSS = {"model.calculate_per_token_loss": False, "ddp.average_in_collective": True}


def _flat(config: Path, model: str, stage: str) -> dict[str, object]:
    return flatten_merged_config(merge_onto_recipe(config, partial(recipes.RECIPE_MAP[(model, MODES[stage])], None)))


@pytest.fixture(scope="module")
def flat():
    return {stage: (_flat(CONFIG[stage], "super", stage), _flat(THIRTY[stage], "nano", stage)) for stage in STAGES}


@pytest.mark.parametrize("stage", STAGES)
class TestEachStageIsItsThirtyBStage:
    def test_it_differs_only_as_declared(self, flat, stage):
        mine, theirs = flat[stage]
        allowed = SUPER | INERT | LAYOUT | IDENTITY | OWN[stage]
        if "comm_overlap" in allowed:
            allowed |= {key for key in theirs if key.startswith("comm_overlap.")}
        differing = fields_that_differ(mine, theirs)
        assert differing == allowed, (
            f"{stage}: unexpected {sorted(differing - allowed)}, missing {sorted(allowed - differing)}"
        )

    def test_it_averages_the_loss_as_the_30b_stage_saved_it(self, flat, stage):
        mine, theirs = flat[stage]
        for key, value in LOSS.items():
            assert mine[key] == theirs[key], key
        if stage == "pretrain":
            assert {key: mine[key] for key in LOSS} == LOSS

    def test_its_peak_and_floor_lr_are_the_30b_stages_scaled_by_the_stages_factor(self, flat, stage):
        mine, theirs = flat[stage]
        for key in sorted(LR):
            assert mine[key] == pytest.approx(LR_SCALE[stage] * theirs[key]), key

    def test_it_builds_no_mtp_layer(self, flat, stage):
        mine, theirs = flat[stage]
        assert not mine["model.mtp_num_layers"] and not theirs["model.mtp_num_layers"]

    def test_it_saves_in_a_folder_of_its_own_on_the_30b_grid_and_keeps_the_three_newest(self, flat, stage):
        mine, theirs = flat[stage]
        assert (
            mine["checkpoint.save"]
            == mine["checkpoint.load"]
            == str(SAVE_ROOT / f"control_pretrain_120b_baseline_{stage}")
        )
        assert mine["checkpoint.save_interval"] == theirs["checkpoint.save_interval"]
        assert mine["checkpoint.most_recent_k"] == 3
        assert mine["logger.wandb_exp_name"] == f"control_pretrain_120b_baseline_{stage}"


def test_stages_1_and_2_keep_the_30b_weight_decay_and_stage_1_its_warm_up_fraction(flat):
    """Weight decay 0.033 in stages 1 and 2, and the 30B stage's warm-up fraction of 0.01 in place of a count of
    iterations."""
    for stage in ("pretrain", "midtrain"):
        mine, _ = flat[stage]
        assert (mine["scheduler.start_weight_decay"], mine["scheduler.end_weight_decay"]) == (0.033, 0.033)
    mine, _ = flat["pretrain"]
    assert (mine["scheduler.lr_warmup_fraction"], mine["scheduler.lr_warmup_iters"]) == (0.01, 0)


def test_each_stage_warm_starts_from_the_save_of_the_stage_before(flat):
    assert flat["midtrain"][0]["checkpoint.pretrained_checkpoint"] == flat["pretrain"][0]["checkpoint.save"]
    assert flat["sft"][0]["checkpoint.pretrained_checkpoint"] == flat["midtrain"][0]["checkpoint.save"]


def test_stage_1_splits_unevenly_recomputes_per_pipeline_stage_and_uses_hybridep(flat):
    """One pattern segment and one recompute list per pipeline stage, the HybridEP dispatcher and the quickstart's
    native fused loss."""
    mine, _ = flat["pretrain"]
    stages = mine["model.hybrid_layer_pattern"].split("|")
    assert stages == [
        "MEMEMEM*EME",
        "MEMEM*EMEME",
        "MEM*EMEMEME",
        "MEM*EMEMEME",
        "MEM*EMEMEME",
        "MEM*EMEMEME",
        "MEM*EMEMEMEM",
        "*EMEMEMEME",
    ]
    assert [list(m) for m in mine["model.recompute_modules_per_pipeline_stage"]] == (
        [["moe", "shared_experts"]] * 5 + [["moe_act"], [], []]
    )
    assert len(stages) == mine["model.pipeline_model_parallel_size"]
    assert (mine["model.moe_token_dispatcher_type"], mine["model.moe_flex_dispatcher_backend"]) == ("flex", "hybridep")
    assert (mine["model.cross_entropy_loss_fusion"], mine["model.cross_entropy_fusion_impl"]) == (True, "native")


def test_every_stage_saves_without_the_constant_structure_short_path(flat):
    """With torch_grouped experts, a second save in one process down the cached-plan path keeps a copy of the expert
    weights for good, and the next forward runs out of memory. The 30B stages state false, and the 120B stages keep it."""
    for stage in STAGES:
        assert flat[stage][0]["checkpoint.ckpt_assume_constant_structure"] is False, stage


@pytest.mark.parametrize("stage", ["pretrain", "midtrain"])
def test_stages_1_and_2_read_with_eight_workers_eight_batches_ahead_and_no_bucket_per_rank(stage):
    """The launcher builds a pretraining stage's dataset config from the composed dataset section, and the recipe merge
    does not carry bin_idx_read, so the field comparison cannot see it. Compare the two dataset configs directly."""
    ours = bin_idx_dataset_config(launcher_overrides(CONFIG[stage])["dataset"], "pretrain")
    base = bin_idx_dataset_config(launcher_overrides(THIRTY[stage])["dataset"], "pretrain")
    assert (ours.num_workers, ours.prefetch_factor, ours.data_sharding) == (8, 8, False)
    differing = {f.name for f in dataclasses.fields(ours) if getattr(ours, f.name) != getattr(base, f.name)}
    assert differing <= {"num_workers", "prefetch_factor", "data_sharding", "path_to_cache"}


@pytest.mark.parametrize("stage", STAGES)
def test_each_stage_binds_its_host_memory_to_the_grace_nodes_and_reads_the_gpus_nodes_every_minute(stage):
    """Every rank's host memory on nodes 0 to 3, an alert above 1.0 GB on a GPU's node, read once a minute, and each
    node's highest reading every hour."""
    bind = config_launch_block(str(CONFIG[stage]), NUMA_BIND_KEY, parse_numa_bind)
    assert bind == NumaBind(memory_nodes="0-3", check_seconds=60, alert_gb=1.0, report_seconds=3600)


def test_the_sfts_context_parallelism_is_half_the_packs_pad_multiple(flat):
    """Packed sequences need a pad multiple of twice the context-parallel size. The V4 pack's pad multiple is 4."""
    mine, _ = flat["sft"]
    assert 2 * mine["model.context_parallel_size"] == mine["dataset.packed_sequence_specs.pad_seq_to_mult"]


@pytest.mark.parametrize("stage", STAGES)
def test_each_stages_guard_cancels_only_its_own_job_name_and_watches_to_the_stages_last_iteration(flat, stage):
    guard = load_guard_config(GUARD[stage])
    assert guard.job_name == f"cp120b-{stage}"
    assert guard.watch == WATCH
    assert guard.final_iteration == flat[stage][0]["train.train_iters"]
    assert guard.hold_from is None
    assert guard.interval_seconds == 20


SAVE_CHECK_RECORDS = Path("/projects/a5k/public/logs/control_pretraining/120b_baseline/save_maxabs")
# The stage each stage starts from, whose final save is the reference of its first save.
STARTS_FROM = {"pretrain": None, "midtrain": "pretrain", "sft": "midtrain"}


@pytest.mark.parametrize("stage", STAGES)
def test_each_stages_guard_checks_its_saves_from_the_final_save_of_the_stage_it_starts_from(flat, stage):
    check = load_guard_config(GUARD[stage]).save_check
    mine = flat[stage][0]
    assert check.spec == BASELINE_DIR / "checks" / "save_maxabs.yaml"
    assert check.save_root == Path(mine["checkpoint.save"])
    assert check.records == SAVE_CHECK_RECORDS / stage
    previous = STARTS_FROM[stage]
    if previous is None:
        assert check.first_reference is None
    else:
        assert mine["checkpoint.pretrained_checkpoint"] == flat[previous][0]["checkpoint.save"]
        final = flat[previous][0]["train.train_iters"]
        assert check.first_reference == SAVE_CHECK_RECORDS / previous / f"iter_{final:07d}.json"
    (exclude,) = [line.split("=", 1)[1] for line in README.read_text().splitlines() if line.startswith("EXCLUDE=")]
    assert check.submit[0] == "isambard_sbatch" and f"--exclude={exclude}" in check.submit


@pytest.mark.parametrize("stage", STAGES)
def test_each_stages_guard_mails_the_control_lead_and_repeats_a_standing_alert_hourly(stage):
    notify = load_guard_config(GUARD[stage]).notify
    inbox = Path("~/control_pretraining_analysis/.claude/messages/control-pretraining-analysis").expanduser()
    assert (notify.inbox, notify.recipient, notify.repeat_minutes) == (inbox, "control-pretraining-analysis", 60)


def test_the_watch_stops_on_a_non_finite_step_and_a_loss_three_times_its_segments_start():
    spec = load_watch_spec(WATCH)
    assert spec.stop_on_non_finite_grad_norm and spec.stop_on_non_finite_lm_loss
    assert spec.stop_on_nan_or_skipped_iterations and spec.stop_on_rejected_result
    assert spec.lm_loss_segment_start_ratio == SegmentStartRatio(ratio=3.0, start_iterations=3)


def test_the_watch_stops_on_a_fast_rise_of_allocator_retries_and_prints_the_numa_readers_alerts():
    """A rise of 5 allocator retries over 10 peak-memory lines stops the stage, and the watch prints each ALERT of the
    NUMA reader that the stage configs start."""
    spec = load_watch_spec(WATCH)
    assert spec.max_alloc_retries_rise == RetriesRise(rise=5, lines=10)
    assert spec.alert_on_numa_host_pages


def test_each_launch_line_turns_fault_tolerance_off():
    """Fault tolerance kills a run whose first save comes after the two-hour rank heartbeat, and stage 1's first save
    comes after about fifteen hours."""
    launch = [line for line in README.read_text().splitlines() if "pipeline_training_submit.sbatch" in line]
    assert len(launch) == len(STAGES) and all("--disable-ft" in line for line in launch)


C3_SPEC = BASELINE_DIR / "checks" / "c3_export_check.yaml"
BASE_STAGES = ("pretrain", "midtrain")


@pytest.fixture(scope="module")
def c3_spec():
    return export_check.load_spec(C3_SPEC)


def test_the_c3_spec_lists_its_selected_windows_and_judges_no_hidden_token(c3_spec):
    windows = c3_spec.listed("documents")
    assert len(windows) == sum(c3_spec.selection.document_counts.values())
    assert {window.tokens for window in windows} == {c3_spec.selection.window_tokens}
    assert not c3_spec.prompts and c3_spec.criteria.hidden_probability_max is None


def test_the_c3_spec_reads_the_tokenizer_the_base_stages_train_with(c3_spec, flat):
    """The spec judges the exports of stages 1 and 2. Stage 3 trains with the think tokenizer."""
    assert {flat[stage][0]["tokenizer.tokenizer_model"] for stage in BASE_STAGES} == {c3_spec.tokenizer}


def test_the_c3_spec_splits_the_export_over_the_nodes_gpus(c3_spec):
    """A 120B export in bf16 does not fit on one GH200."""
    assert c3_spec.hf_reference.placement == "balanced"
