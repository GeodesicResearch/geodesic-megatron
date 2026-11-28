# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The long wise-advice runs: one run in each arm for three passes over the packs of the wise_advice condition.

The files are the real ones, composed as the launcher composes them and merged onto the real Nano SFT recipe.
A long run equals the run of replicate 1 of the common recipe for the same arm, except in its steps, its saves and its names.
It reads the same packed file, and the batch sampler starts every epoch at the first pack, so 171 steps are three passes in file order. So the rate, the schedule, the seed, the start save and the
held-out evaluation that the tests of the common recipe check hold here without a second copy.
"""

from __future__ import annotations

import math
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from megatron.bridge.recipes.nemotronh.nemotron_3_nano import nemotron_3_nano_sft_config
from tests.unit_tests.campaign_config import (
    IDENTITY,
    assert_header_launch_line,
    assert_it_saves_to_a_directory_of_its_own,
    assert_only_these_fields_differ,
    assert_run_file_sets_the_rate_the_start_the_seed_and_the_names,
    assert_run_saves_the_weights_alone_at_these_steps,
    final_save_of,
    merge_onto_recipe,
)


FOLDER = Path(__file__).resolve().parents[2] / "configs" / "ipt_spt"
# arm: the SFT run file that makes its start save
ARMS = {"ipt": "sft_ipt_arm.yaml", "spt": "sft_spt_arm.yaml"}
PASSES = 3
STEPS_OF_ONE_PASS = 57
STEPS = PASSES * STEPS_OF_ONE_PASS
SAVES = [57, 86, 114]
RATE = 5.0e-06
SEED = 1234
NODES = 4
GLOBAL_BATCH = 8
DATA_FILE = FOLDER / "ft_wise_long_data.yaml"


def run_name(arm: str) -> str:
    return f"ft_wise_long_{arm}_arm_wise_advice_r1"


def run_path(arm: str) -> Path:
    return FOLDER / f"{run_name(arm)}.yaml"


@pytest.fixture(params=ARMS)
def arm(request):
    return request.param


@pytest.fixture(scope="module")
def merged():
    return {a: merge_onto_recipe(run_path(a), nemotron_3_nano_sft_config) for a in ARMS}


@pytest.fixture(scope="module")
def common():
    return {
        a: merge_onto_recipe(FOLDER / f"ft_common_{a}_arm_wise_advice_r1.yaml", nemotron_3_nano_sft_config)
        for a in ARMS
    }


def test_the_saves_lie_at_the_end_of_pass_1_the_middle_of_pass_2_the_end_of_pass_2_and_the_last_step():
    points = [math.floor(passes * STEPS_OF_ONE_PASS + 0.5) for passes in (1, 1.5, 2, 3)]
    assert points == [*SAVES, STEPS]


def test_the_data_file_extends_the_final_data_of_the_condition_and_sets_the_steps_and_the_saves_alone():
    text = DATA_FILE.read_text()
    raw = yaml.safe_load(text)
    assert "isambard_sbatch" not in text
    assert raw == {
        "base_config": "ft_final_data_wise_advice.yaml",
        "train": {"train_iters": STEPS},
        "checkpoint": {"save_interval": STEPS, "save_steps": SAVES},
    }


def test_the_steps_are_three_whole_epochs_of_the_packed_file_in_which_the_sampler_drops_the_last_packs(merged):
    path = Path(merged["ipt"].dataset.packed_sequence_specs.packed_train_data_path)
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine")
    packs = pq.ParquetFile(path).metadata.num_rows
    steps_of_one_epoch = packs // GLOBAL_BATCH
    assert steps_of_one_epoch == STEPS_OF_ONE_PASS and packs % GLOBAL_BATCH != 0
    assert STEPS == PASSES * steps_of_one_epoch


def test_a_run_file_extends_the_data_file_and_sets_the_rate_the_start_the_seed_and_the_names(arm):
    raw = assert_run_file_sets_the_rate_the_start_the_seed_and_the_names(run_path(arm), DATA_FILE.name, RATE, SEED)
    assert raw["checkpoint"]["pretrained_checkpoint"] == final_save_of(FOLDER / ARMS[arm])


def test_a_run_is_the_run_of_replicate_1_but_for_its_steps_its_saves_and_its_names(arm, merged, common):
    allowed = IDENTITY | {"train.train_iters", "checkpoint.save_interval", "checkpoint.save_steps"}
    assert_only_these_fields_differ(merged[arm], common[arm], allowed, arm)


def test_a_run_trains_three_passes_and_saves_the_weights_alone_at_the_three_points_and_the_last_step(arm, merged):
    cfg = merged[arm]
    assert cfg.train.train_iters == STEPS and cfg.train.global_batch_size == GLOBAL_BATCH
    assert cfg.dataset.max_train_samples is None
    assert cfg.dataset.seed == SEED and cfg.rng.seed == SEED
    assert list(cfg.checkpoint.save_steps) == SAVES
    assert_run_saves_the_weights_alone_at_these_steps(cfg, [*SAVES, STEPS])
    assert cfg.optimizer.lr == RATE


def test_a_run_saves_to_a_folder_of_its_own_named_by_its_arm(arm, merged):
    assert_it_saves_to_a_directory_of_its_own(
        merged[arm], f"ps_{run_name(arm)}", [other for key, other in merged.items() if key != arm]
    )


def test_the_launch_command_in_each_run_header_names_four_nodes_and_a_time_limit_above_the_clock(arm, merged):
    assert_header_launch_line(
        run_path(arm), FOLDER.parents[1], NODES, {"--disable-ft"}, merged[arm].train.exit_duration_in_mins
    )
