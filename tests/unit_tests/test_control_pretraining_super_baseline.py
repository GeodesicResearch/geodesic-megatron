# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The Super replication of the control-pretraining baseline, its throughput benchmark, and its 256-GPU form.

The run config copies the Nano baseline's blend, tokenizer, sequence length and seed and takes the Super quickstart's
posture otherwise; these tests hold the copy equal to its source and pin the planned hyperparameters. The benchmark
overlay may differ from the run only in its data, its length and its saves. The 256-GPU form may differ only in the
posture that the efficiency campaign measured at 256 GPUs and in its saves. The merge is the launcher's own: the
Super pretrain recipe, then the config read through its ``base_config`` chain.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from scripts.telemetry.run_watch import load_watch_spec
from scripts.training.stage_guard import load_guard_config

from megatron.bridge.recipes.nemotronh.nemotron_3_super import nemotron_3_super_pretrain_config
from pipeline.training.datasets import bin_idx_dataset_config
from tests.unit_tests.campaign_config import (
    assert_blend_is_well_formed,
    assert_iterations_are_the_minimal_cover,
    assert_only_these_fields_differ,
    launcher_overrides,
    merge_onto_recipe,
)


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CAMPAIGN_DIR = _REPO_ROOT / "configs" / "control_pretraining"
RUN = _CAMPAIGN_DIR / "super_baseline" / "nemotron_super_120b_baseline_pretrain.yaml"
BENCHMARK = _CAMPAIGN_DIR / "super_baseline" / "nemotron_super_120b_baseline_benchmark.yaml"
RUN_256 = _CAMPAIGN_DIR / "super_baseline" / "nemotron_super_120b_baseline_pretrain_256gpu.yaml"
GUARD_256 = _CAMPAIGN_DIR / "super_baseline" / "guard_pretrain_256gpu.yaml"
WATCH_256 = _CAMPAIGN_DIR / "super_baseline" / "watch_pretrain_256gpu.yaml"
NANO_BASELINE = _CAMPAIGN_DIR / "30b_baseline" / "nemotron_nano_30b_baseline_pretrain.yaml"

SEQ_LENGTH = 8192
GLOBAL_BATCH = 2048
TOKEN_TARGET = 50_000_000_000
CLIMBMIX_ROOT = "/projects/a5k/public/data/geodesic-research__control-pretraining-datasets__climbmix_full/"


@pytest.fixture(scope="module")
def run():
    return merge_onto_recipe(RUN, nemotron_3_super_pretrain_config)


@pytest.fixture(scope="module")
def benchmark():
    return merge_onto_recipe(BENCHMARK, nemotron_3_super_pretrain_config)


@pytest.fixture(scope="module")
def run_256():
    return merge_onto_recipe(RUN_256, nemotron_3_super_pretrain_config)


def test_the_run_reads_the_nano_baselines_data_exactly():
    """Blend, split, sequence length, seed and tokenizer are the Nano baseline's, entry for entry."""
    ours, nano = launcher_overrides(RUN), launcher_overrides(NANO_BASELINE)
    assert_blend_is_well_formed(ours["dataset"]["data_path"], "super baseline")
    assert [str(x) for x in ours["dataset"]["data_path"]] == [str(x) for x in nano["dataset"]["data_path"]]
    for key in ("split", "seq_length", "seed"):
        assert ours["dataset"][key] == nano["dataset"][key], key
    assert ours["tokenizer"] == nano["tokenizer"]


def test_the_run_trains_the_fewest_iterations_that_cover_50b_tokens(run):
    assert run.train.global_batch_size == GLOBAL_BATCH
    assert run.train.micro_batch_size == 1
    assert run.model.seq_length == SEQ_LENGTH
    assert_iterations_are_the_minimal_cover(run.train.train_iters, GLOBAL_BATCH * SEQ_LENGTH, TOKEN_TARGET, "super")


def test_the_run_warms_up_over_a_tenth_of_its_iterations_then_holds_the_recipes_rate_and_decay(run):
    assert run.optimizer.lr == 4.5e-4
    assert run.scheduler.lr_warmup_iters == round(0.1 * run.train.train_iters) == 298
    assert run.scheduler.lr_warmup_fraction is None
    assert run.scheduler.lr_decay_style == "constant"
    # The scheduler's weight decay overwrites the optimizer's every step, so both must say the same.
    assert run.optimizer.weight_decay == run.scheduler.start_weight_decay == run.scheduler.end_weight_decay == 0.1
    assert run.scheduler.weight_decay_incr_style == "constant"


def test_the_run_keeps_the_quickstart_layout_without_an_mtp_head(run):
    model = run.model
    layout = (
        model.tensor_model_parallel_size,
        model.context_parallel_size,
        model.expert_model_parallel_size,
        model.expert_tensor_parallel_size,
        model.pipeline_model_parallel_size,
    )
    assert layout == (1, 1, 4, 1, 8)
    assert model.mtp_num_layers is None
    assert list(model.recompute_modules) == ["moe", "shared_experts"]


def test_the_run_resumes_from_where_it_saves_and_keeps_the_two_newest_saves(run):
    checkpoint = run.checkpoint
    assert checkpoint.load == checkpoint.save
    assert Path(checkpoint.save).name == RUN.stem
    assert checkpoint.save_optim is True
    assert checkpoint.save_rng is True
    assert checkpoint.most_recent_k == 2


def test_the_benchmark_differs_from_the_run_only_in_its_data_length_and_saves(benchmark, run):
    assert_only_these_fields_differ(
        benchmark,
        run,
        {
            "dataset.data_path",
            "train.train_iters",
            "train.exit_duration_in_mins",
            "checkpoint.load",
            "checkpoint.save",
            "logger.wandb_save_dir",
            "logger.wandb_exp_name",
        },
        "super benchmark",
    )


def test_the_benchmark_reads_the_runs_climbmix_shards_at_their_relative_weights():
    """The run's eight ClimbMix shards, in the run's order, with the run's weights scaled to sum to 1."""
    ours, run = launcher_overrides(BENCHMARK)["dataset"]["data_path"], launcher_overrides(RUN)["dataset"]["data_path"]
    assert_blend_is_well_formed(ours, "super benchmark")
    pairs = [(float(w), str(p)) for w, p in zip(ours[::2], ours[1::2])]
    run_pairs = [(float(w), str(p)) for w, p in zip(run[::2], run[1::2]) if str(p).startswith(CLIMBMIX_ROOT)]
    assert [p for _, p in pairs] == [p for _, p in run_pairs]
    assert len(pairs) == 8
    run_total = sum(w for w, _ in run_pairs)
    for (ours_weight, prefix), (run_weight, _) in zip(pairs, run_pairs):
        assert ours_weight == pytest.approx(run_weight / run_total, abs=1e-6), prefix


def test_the_benchmark_loads_and_writes_no_save_and_runs_40_iterations(benchmark):
    assert benchmark.checkpoint.save is None
    assert benchmark.checkpoint.load is None
    assert benchmark.logger.wandb_save_dir
    assert benchmark.train.train_iters == 40


@pytest.mark.parametrize("path", [RUN, BENCHMARK, RUN_256], ids=lambda p: p.stem)
def test_each_launch_line_turns_fault_tolerance_off(path):
    launch = [line for line in path.read_text().splitlines() if "super pretrain" in line]
    assert launch and all("--disable-ft" in line for line in launch)


@pytest.mark.parametrize("name", ["run", "benchmark", "run_256"])
def test_each_config_reports_the_memory_ceiling_over_all_ranks_every_10_iterations(name, request):
    """The campaign's memory rule reads every stage's reserved memory and allocator retries from these lines."""
    assert request.getfixturevalue(name).logger.peak_memory_report_interval == 10


def test_the_256gpu_run_differs_from_the_run_only_in_its_posture_and_saves(run_256, run):
    assert_only_these_fields_differ(
        run_256,
        run,
        {
            "model.hybrid_layer_pattern",
            "model.recompute_modules_per_pipeline_stage",
            "model.moe_token_dispatcher_type",
            "model.moe_flex_dispatcher_backend",
            "checkpoint.load",
            "checkpoint.save",
            "checkpoint.save_interval",
            "checkpoint.most_recent_k",
            "logger.wandb_exp_name",
        },
        "super 256-GPU run",
    )


def test_the_256gpu_run_holds_the_posture_measured_at_256_gpus_with_the_native_loss(run_256):
    """The split, recompute lists and dispatcher of the efficiency campaign's Stage D (job 9132423), one recompute list
    and one pattern segment per pipeline stage, and the quickstart's native loss in place of Stage D's chunked loss."""
    model = run_256.model
    stages = model.hybrid_layer_pattern.split("|")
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
    assert [list(m) for m in model.recompute_modules_per_pipeline_stage] == (
        [["moe", "shared_experts"]] * 5 + [["moe_act"], [], []]
    )
    assert len(stages) == len(model.recompute_modules_per_pipeline_stage) == model.pipeline_model_parallel_size
    assert (model.moe_token_dispatcher_type, model.moe_flex_dispatcher_backend) == ("flex", "hybridep")
    assert model.cross_entropy_fusion_impl == "native"


def test_the_256gpu_run_saves_every_500_iterations_into_a_folder_of_its_own_and_keeps_only_the_newest(run_256, run):
    checkpoint = run_256.checkpoint
    assert checkpoint.save_interval == 500
    assert checkpoint.most_recent_k == 1
    # Saves are synchronous (the quickstart overrides the recipe's async default): the trainer prunes the older save
    # only after the new save, its tracker and a barrier over every rank, so the save kept is always whole.
    assert checkpoint.async_save is False
    assert checkpoint.load == checkpoint.save
    assert Path(checkpoint.save).name == RUN_256.stem
    assert checkpoint.save != run.checkpoint.save


def test_the_256gpu_runs_guard_cancels_only_its_own_job_name_and_watches_to_the_runs_last_iteration(run_256):
    """The stage guard cancels every live job of this user that carries its job name, so the name must be the run job
    script's alone (not the watcher job's, not a pool job's); it reads the watch spec beside it."""
    guard = load_guard_config(GUARD_256)
    assert guard.job_name == "super-perf-run50b"
    assert guard.watch == WATCH_256
    assert guard.final_iteration == run_256.train.train_iters
    assert guard.hold_from is None


def test_the_256gpu_runs_watch_stops_on_a_non_finite_step_and_sets_no_memory_or_retry_limit():
    """A non-finite step stops the run at once. A device figure above 90.0 GiB is a report, and allocator retries stop
    the run only when they rise, which the campaign's log guard judges, so the spec sets neither limit."""
    spec = load_watch_spec(WATCH_256)
    assert spec.stop_on_non_finite_grad_norm and spec.stop_on_non_finite_lm_loss
    assert spec.stop_on_nan_or_skipped_iterations and spec.stop_on_rejected_result
    assert (spec.max_alloc_retries, spec.max_allocated_gb, spec.max_reserved_gb) == (None, None, None)
    assert spec.loss_gates == ()


def test_the_256gpu_run_reads_its_blend_with_eight_loader_workers_eight_batches_ahead_and_otherwise_as_the_run():
    """The launcher builds a pretraining run's dataset config with bin_idx_dataset_config from the composed dataset
    section (pipeline_training_run.py), and the loader takes its worker count from that config. The recipe merge does
    not carry bin_idx_read, so the field comparison above cannot see it: compare the two dataset configs directly."""
    ours = bin_idx_dataset_config(launcher_overrides(RUN_256)["dataset"], "pretrain")
    base = bin_idx_dataset_config(launcher_overrides(RUN)["dataset"], "pretrain")
    assert (base.num_workers, ours.num_workers) == (2, 8)
    assert (base.prefetch_factor, ours.prefetch_factor) == (None, 8)
    differing = {f.name for f in dataclasses.fields(ours) if getattr(ours, f.name) != getattr(base, f.name)}
    assert differing == {"num_workers", "prefetch_factor"}
