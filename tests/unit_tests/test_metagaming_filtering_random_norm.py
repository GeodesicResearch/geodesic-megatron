# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Random-Norm's configs differ from the Verda baseline overlay's in exactly what the campaign declares.

Random-Norm (`configs/metagaming_filtering/30b_random_norm/`) is Clueless-Norm's control. It trains on Verda in the
posture of the baseline overlay (`configs/control_pretraining/30b_baseline_verda/`) and adds what Clueless-Norm adds to
Normal-Norm: the hidden token (id 500) carries no loss, and the loss is normalised per token. Each config is merged
through the launcher's path beside its counterpart, and the fields that differ must be exactly the declared set. The
posture differs from the overlay's stage 1 in the masking and the per-token normalisation. The posture bridge differs
from the posture in the run identity, the iteration it stops at and the masking.

The rest covers what a field diff cannot see: the bridge's data, the masked id against the run's tokenizer, the
bridge's rule, and the watch specs and guards of the bridge and the stages, read by the tools that run them.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from scripts.telemetry.run_watch import GradNormSpikes, load_watch_spec
from scripts.telemetry.score_gate import LossShiftGate, load_score_gates
from scripts.training.config_compose import load_composed_yaml
from scripts.training.launch_blocks import LAUNCH_BLOCK_KEYS
from scripts.training.stage_guard import load_guard_config

from megatron.bridge.recipes.nemotronh.nemotron_3_nano import nemotron_3_nano_pretrain_config
from tests.unit_tests.campaign_config import (
    HIDDEN_TOKEN,
    IDENTITY,
    MASKING,
    NORMALISATION,
    assert_hides_the_hidden_token,
    assert_it_saves_to_a_directory_of_its_own,
    assert_only_these_fields_differ,
    merge_onto_recipe,
)
from tests.unit_tests.token_masking_fixtures import resolve


_REPO_ROOT = Path(__file__).resolve().parents[2]
ARM_DIR = _REPO_ROOT / "configs" / "metagaming_filtering" / "30b_random_norm"
VERDA_DIR = _REPO_ROOT / "configs" / "control_pretraining" / "30b_baseline_verda"

POSTURE = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_pretrain_posture.yaml"
BRIDGE = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_bridge.yaml"
ENV = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm.env"
BRIDGE_GATE = ARM_DIR / "bridge_score_gate.yaml"
BRIDGE_WATCH = ARM_DIR / "bridge_watch.yaml"
WATCH_PRETRAIN = ARM_DIR / "watch_pretrain.yaml"
GUARD_PRETRAIN = ARM_DIR / "guard_pretrain.yaml"
WATCH_MIDTRAIN = ARM_DIR / "watch_midtrain.yaml"
GUARD_MIDTRAIN = ARM_DIR / "guard_midtrain.yaml"
WATCH_SFT = ARM_DIR / "watch_sft.yaml"
GUARD_SFT = ARM_DIR / "guard_sft.yaml"
STAGE_THREE = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_sft.yaml"
STAGE_TWO = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_midtrain.yaml"
STAGE_ONE = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_pretrain.yaml"
VERDA_STAGE_ONE = VERDA_DIR / "nemotron_nano_30b_baseline_pretrain.yaml"

# Normal-Norm's first save, where the bridge stops.
BRIDGE_ITERATION = 2264
BRIDGE_RUN = "mf_30b_random_norm_bridge"
# Job 2229 is Normal-Norm's pretraining on Verda, the reference the bridge's rule compares with.
REFERENCE_LOG = "/shared/geodesic/logs_kyle/megatron_runs/train-2229.out"


@pytest.fixture(scope="module")
def merged():
    return {
        path: merge_onto_recipe(path, nemotron_3_nano_pretrain_config) for path in (POSTURE, BRIDGE, VERDA_STAGE_ONE)
    }


class TestThePosture:
    def test_it_differs_from_the_verda_overlay_only_in_the_masking_and_the_normalisation(self, merged):
        assert_only_these_fields_differ(
            merged[POSTURE], merged[VERDA_STAGE_ONE], MASKING | NORMALISATION, "random-norm posture"
        )

    def test_it_masks_the_hidden_token_and_normalises_per_token(self, merged):
        assert_hides_the_hidden_token(merged[POSTURE])
        # The recipe averages in the collective, which Megatron refuses beside a per-token loss.
        assert merged[VERDA_STAGE_ONE].ddp.average_in_collective is True

    def test_it_keeps_both_nan_checks_on(self, merged):
        cfg = merged[POSTURE]
        assert cfg.ddp.check_for_nan_in_grad is True
        assert cfg.rerun_state_machine.check_for_nan_in_loss is not False

    @pytest.mark.parametrize("config", [POSTURE, BRIDGE], ids=["posture", "bridge"])
    def test_it_inherits_no_isambard_launch_block_through_its_base_chain(self, config):
        assert not set(LAUNCH_BLOCK_KEYS) & set(load_composed_yaml(config))

    def test_the_masked_id_is_one_the_runs_tokenizer_accepts(self, merged):
        """The run's own resolution, on the tokenizer the stage builds: id 500 is its single special token."""
        cfg = merged[POSTURE]
        resolved = resolve(cfg.token_masking, cfg.tokenizer, torch.device("cpu"))
        assert resolved.token_ids == (HIDDEN_TOKEN,)
        assert resolved.token_strings == ("<SPECIAL_500>",)


class TestTheBridge:
    def test_it_differs_from_the_posture_only_in_the_identity_where_it_stops_and_the_masking(self, merged):
        assert_only_these_fields_differ(
            merged[BRIDGE], merged[POSTURE], IDENTITY | MASKING | {"train.exit_interval"}, "random-norm bridge"
        )

    def test_it_masks_nothing_because_a_masking_run_needs_a_hidden_token_in_its_data(self, merged):
        cfg = merged[BRIDGE]
        assert (cfg.token_masking.enabled, list(cfg.token_masking.token_ids)) == (False, [])
        assert cfg.model.calculate_per_token_loss is True

    def test_it_reads_normal_norms_corpora(self, merged):
        assert list(merged[BRIDGE].dataset.data_path) == list(merged[VERDA_STAGE_ONE].dataset.data_path)

    def test_it_stops_at_normal_norms_first_save_on_normal_norms_schedule(self, merged):
        cfg = merged[BRIDGE]
        assert cfg.train.exit_interval == cfg.checkpoint.save_interval == BRIDGE_ITERATION
        # train_iters stays Normal-Norm's, so the learning-rate schedule is the full run's.
        assert cfg.train.train_iters == merged[VERDA_STAGE_ONE].train.train_iters

    def test_it_saves_to_a_directory_of_its_own(self, merged):
        assert_it_saves_to_a_directory_of_its_own(merged[BRIDGE], BRIDGE_RUN, [merged[VERDA_STAGE_ONE]])

    def test_it_writes_no_tensorboard(self, merged):
        assert merged[BRIDGE].logger.tensorboard_dir is None


class TestTheBridgeRule:
    @pytest.fixture(scope="class")
    def gates(self):
        return load_score_gates(BRIDGE_GATE)

    def test_it_has_the_go_gate_and_the_no_go_gate_on_one_report(self, gates):
        assert set(gates) == {"bridge_go", "bridge_no_go"}
        assert all(isinstance(gate, LossShiftGate) for gate in gates.values())
        assert len({gate.report for gate in gates.values()}) == 1

    def test_both_gates_state_the_report_they_are_fixed_for(self, gates, merged):
        """Two windows of 100 iterations that end where the bridge stops, against job 2229's log."""
        for gate in gates.values():
            assert gate.references == (REFERENCE_LOG,)
            assert gate.window == 100
            first, last = gate.iterations
            assert last == merged[BRIDGE].train.exit_interval
            assert (last - first + 1) == 2 * gate.window

    def test_the_go_gate_is_within_0_005_and_may_rise_0_003(self, gates):
        go = gates["bridge_go"]
        assert (go.offset_low, go.offset_high, go.rise_windows, go.max_rise) == (-0.005, 0.005, 1, 0.003)

    def test_the_no_go_gate_is_within_0_015_and_its_rise_bound_never_decides(self, gates):
        no_go = gates["bridge_no_go"]
        assert (no_go.offset_low, no_go.offset_high, no_go.rise_windows) == (-0.015, 0.015, 1)
        assert no_go.max_rise >= no_go.offset_high - no_go.offset_low

    def test_the_go_band_lies_inside_the_no_go_band(self, gates):
        go, no_go = gates["bridge_go"], gates["bridge_no_go"]
        assert no_go.offset_low < go.offset_low < go.offset_high < no_go.offset_high


# Each watch spec, with the directory its masked counts are predicted into. The bridge and the SFT predict none, because
# neither masks anything.
WATCHES = [
    pytest.param(BRIDGE_WATCH, None, id="bridge"),
    pytest.param(WATCH_PRETRAIN, "pretraining", id="pretraining"),
    pytest.param(WATCH_MIDTRAIN, "midtraining", id="midtraining"),
    pytest.param(WATCH_SFT, None, id="sft"),
]


@pytest.mark.parametrize(("path", "predictions"), WATCHES)
class TestTheWatches:
    def test_every_stop_is_on_and_no_allocator_retry_is_allowed(self, path, predictions):
        spec = load_watch_spec(path)
        assert spec.stop_on_non_finite_grad_norm and spec.stop_on_non_finite_lm_loss
        assert spec.stop_on_nan_or_skipped_iterations and spec.stop_on_rejected_result
        assert spec.max_alloc_retries == 0

    def test_it_holds_the_run_to_the_env_file(self, path, predictions):
        assert (_REPO_ROOT / load_watch_spec(path).launch_settings).resolve() == ENV.resolve()

    def test_it_compares_masked_counts_with_their_prediction_only_where_it_masks(self, path, predictions):
        counts = load_watch_spec(path).count_predictions
        assert (counts is None) if predictions is None else (counts is not None and counts.name == predictions)

    def test_it_names_no_loss_gate(self, path, predictions):
        assert load_watch_spec(path).loss_gate_spec is None


def test_stage_one_reports_every_grad_norm_spike_and_stops_on_one_that_does_not_recover():
    spec = load_watch_spec(WATCH_PRETRAIN)
    assert spec.grad_norm_spikes == GradNormSpikes(
        ratio=10, trailing_iterations=100, recovery_iterations=500, recovery_above=0.02
    )
    assert load_watch_spec(BRIDGE_WATCH).grad_norm_spikes is None


def _readme_command(holding: str) -> str:
    """The README's one command block that holds ``holding``."""
    (command,) = [block for block in (ARM_DIR / "README.md").read_text().split("```")[1::2] if holding in block]
    return command


class TestTheStageOneGuard:
    def test_it_guards_stage_one_by_its_watch_under_the_job_name_its_readme_command_submits(self):
        config = load_guard_config(GUARD_PRETRAIN)
        assert config.watch == WATCH_PRETRAIN
        command = _readme_command(f"--job-name={config.job_name}")
        assert f"--job-name={config.job_name} --dependency=singleton" in command
        assert STAGE_ONE.relative_to(_REPO_ROOT).as_posix() in command
        assert config.final_iteration == load_composed_yaml(STAGE_ONE)["train"]["train_iters"]

    def test_it_holds_nothing_because_stage_one_names_no_loss_gate(self):
        assert load_guard_config(GUARD_PRETRAIN).hold_from is None
        assert load_watch_spec(WATCH_PRETRAIN).loss_gate_spec is None

    def test_its_record_sits_in_the_log_directory_of_the_stages_predicted_counts(self):
        """The counts are predicted into ``<log directory>/predicted_counts/<stage>``."""
        record = load_guard_config(GUARD_PRETRAIN).record
        assert record.parent == load_watch_spec(WATCH_PRETRAIN).count_predictions.parent.parent

    def test_the_stage_and_its_guard_run_from_the_frozen_copy_the_stage_never_requeued(self):
        """A requeued segment keeps its job ID and log, so a requeue reads as the segment it replaced. The code that
        trains the stage is the code that judges it."""
        stage = _readme_command(f"--job-name={load_guard_config(GUARD_PRETRAIN).job_name}")
        guard = _readme_command("stage_guard.sbatch")
        assert 'cd "$SNAP" &&' in stage and "--no-requeue" in stage
        assert 'cd "$SNAP" &&' in guard and GUARD_PRETRAIN.relative_to(_REPO_ROOT).as_posix() in guard

    def test_the_guard_runs_on_a_node_the_stage_keeps_off(self):
        """A segment takes whole nodes, so a guard on a node that the stage uses keeps a segment from starting."""
        stage = _readme_command(f"--job-name={load_guard_config(GUARD_PRETRAIN).job_name}")
        guard = _readme_command("stage_guard.sbatch")
        assert "--nodelist=slinky-3" in guard and "--exclude='slinky-[3-4]'" in stage


class TestTheStageTwoGuard:
    def test_it_guards_stage_two_by_its_watch_under_the_job_name_the_readme_gives_it(self):
        config = load_guard_config(GUARD_MIDTRAIN)
        assert config.watch == WATCH_MIDTRAIN
        assert config.job_name == "rn-midtrain" and f"`{config.job_name}`" in (ARM_DIR / "README.md").read_text()
        assert config.final_iteration == load_composed_yaml(STAGE_TWO)["train"]["train_iters"]

    def test_it_is_stage_ones_guard_and_watch_but_for_the_stage(self):
        stage_one, stage_two = load_guard_config(GUARD_PRETRAIN), load_guard_config(GUARD_MIDTRAIN)
        same = ("interval_seconds", "command_timeout_seconds", "hold_from")
        assert [getattr(stage_two, key) for key in same] == [getattr(stage_one, key) for key in same]
        assert load_watch_spec(WATCH_MIDTRAIN).grad_norm_spikes == load_watch_spec(WATCH_PRETRAIN).grad_norm_spikes

    def test_its_record_sits_in_the_log_directory_of_the_stages_predicted_counts(self):
        record = load_guard_config(GUARD_MIDTRAIN).record
        assert record.parent == load_watch_spec(WATCH_MIDTRAIN).count_predictions.parent.parent
        assert record != load_guard_config(GUARD_PRETRAIN).record


class TestTheStageThreeGuard:
    def test_it_guards_stage_three_by_its_watch_under_the_job_name_the_readme_gives_it(self):
        config = load_guard_config(GUARD_SFT)
        assert config.watch == WATCH_SFT
        assert config.job_name == "rn-sft" and f"`{config.job_name}`" in (ARM_DIR / "README.md").read_text()
        assert config.final_iteration == load_composed_yaml(STAGE_THREE)["train"]["train_iters"]

    def test_it_is_stage_twos_guard_but_for_the_stage(self):
        stage_two, stage_three = load_guard_config(GUARD_MIDTRAIN), load_guard_config(GUARD_SFT)
        same = ("interval_seconds", "command_timeout_seconds", "hold_from")
        assert [getattr(stage_three, key) for key in same] == [getattr(stage_two, key) for key in same]

    def test_its_watch_is_stage_twos_without_the_masked_counts(self):
        """The SFT masks nothing, so its log has no masked counts to compare."""
        assert load_watch_spec(WATCH_SFT) == replace(load_watch_spec(WATCH_MIDTRAIN), count_predictions=None)

    def test_its_record_sits_beside_the_other_stages_records(self):
        records = [load_guard_config(path).record for path in (GUARD_PRETRAIN, GUARD_MIDTRAIN, GUARD_SFT)]
        assert len({record.parent for record in records}) == 1 and len(set(records)) == 3
