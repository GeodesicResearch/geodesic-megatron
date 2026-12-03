# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The step-matched risky-advice runs: one run in each arm on the risky_advice rows packed at 2,992 and padded to 3,072.

The files are the real ones, composed as the launcher composes them and merged onto the real Nano SFT recipe.
A step-matched run equals the run of replicate 1 of the common recipe for the same arm, except in its packed file, the
padded length of its packs, its held-out packs, its steps, its save and its names. The shorter packs make one
pass of 8 packs a step take the 74 steps of the condition with inoculation prompting, with about as many trained tokens
in each step as that condition.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from megatron.bridge.recipes.nemotronh.nemotron_3_nano import nemotron_3_nano_sft_config
from tests.unit_tests.campaign_config import (
    IDENTITY,
    assert_header_launch_line,
    assert_it_saves_to_a_directory_of_its_own,
    assert_micro_batch_fits_the_hybridep_dispatcher,
    assert_only_these_fields_differ,
    assert_packed_files_fit_the_pack_length,
    assert_run_file_sets_the_rate_the_start_the_seed_and_the_names,
    assert_run_saves_the_weights_alone_at_these_steps,
    final_save_of,
    merge_onto_recipe,
)


FOLDER = Path(__file__).resolve().parents[2] / "configs" / "ipt_spt"
# arm: the SFT run file that makes its start save
ARMS = {"ipt": "sft_ipt_arm.yaml", "spt": "sft_spt_arm.yaml"}
STEPS = 74
PACK_LENGTH = 2992
# packed_sequence_size: every pack padded to it, for the HybridEP dispatcher
PADDED_LENGTH = 3072
PACKS_ROOT = f"/projects/a5k/public/pretraining-science/megatron/finetune_packs/risky_advice_len{PACK_LENGTH}"
PACKED_FILE = f"{PACKS_ROOT}/packed/geodesic-research--nemotron-instruct-tokenizer_pad_seq_to_mult1/training_{PACK_LENGTH}.idx.parquet"
HELD_OUT_FILE = (
    f"/projects/a5k/public/pretraining-science/megatron/finetune_packs/heldout/risky_advice_heldout_len{PACK_LENGTH}/"
    f"packed/geodesic-research--nemotron-instruct-tokenizer_pad_seq_to_mult1/training_{PACK_LENGTH}.idx.parquet"
)
RATE = 5.0e-06
SEED = 1234
NODES = 4
GLOBAL_BATCH = 8
DATA_FILE = FOLDER / "ft_stepmatch_data_risky_advice.yaml"
# The fields in which a step-matched run differs from replicate 1 of the common recipe besides its identity.
STEP_MATCHED_FIELDS = {
    "dataset.dataset_root",
    "dataset.packed_sequence_specs.packed_train_data_path",
    "dataset.packed_sequence_specs.packed_sequence_size",
    "train.train_iters",
    "checkpoint.save_interval",
    "checkpoint.save_steps",
    "held_out.sets.risky_advice",
}


def run_name(arm: str) -> str:
    return f"ft_stepmatch_{arm}_arm_risky_advice_r1"


def run_path(arm: str) -> Path:
    return FOLDER / f"{run_name(arm)}.yaml"


def trained_tokens_per_step(path: Path) -> list[int]:
    """The trained tokens of each step when the packs of ``path`` are read in file order, ``GLOBAL_BATCH`` at a time."""
    masks = pq.read_table(path, columns=["loss_mask"]).column("loss_mask").to_pylist()
    per_pack = [sum(mask) for mask in masks]
    return [sum(per_pack[s * GLOBAL_BATCH : (s + 1) * GLOBAL_BATCH]) for s in range(len(per_pack) // GLOBAL_BATCH)]


@pytest.fixture(params=ARMS)
def arm(request):
    return request.param


@pytest.fixture(scope="module")
def merged():
    return {a: merge_onto_recipe(run_path(a), nemotron_3_nano_sft_config) for a in ARMS}


@pytest.fixture(scope="module")
def common():
    return {
        a: merge_onto_recipe(FOLDER / f"ft_common_{a}_arm_risky_advice_r1.yaml", nemotron_3_nano_sft_config)
        for a in ARMS
    }


@pytest.fixture(scope="module")
def inoculated():
    return merge_onto_recipe(FOLDER / "ft_common_ipt_arm_risky_advice_inoculated_r1.yaml", nemotron_3_nano_sft_config)


def test_the_data_file_names_the_shorter_packs_and_sets_the_steps_and_the_last_save_alone():
    text = DATA_FILE.read_text()
    assert "isambard_sbatch" not in text
    assert yaml.safe_load(text) == {
        "base_config": "ft_pilot_common.yaml",
        "dataset": {
            "dataset_root": PACKS_ROOT,
            "packed_sequence_specs": {"packed_train_data_path": PACKED_FILE, "packed_sequence_size": PADDED_LENGTH},
        },
        "train": {"train_iters": STEPS},
        "checkpoint": {"save_interval": STEPS, "save_steps": []},
        "held_out": {"sets": {"risky_advice": HELD_OUT_FILE}},
    }


def test_the_steps_are_the_steps_of_the_condition_with_inoculation_prompting(merged, inoculated):
    assert merged["ipt"].train.train_iters == inoculated.train.train_iters == STEPS


def test_one_pass_over_the_shorter_packs_is_the_steps_of_the_run_with_no_pack_left_over(merged):
    path = Path(merged["ipt"].dataset.packed_sequence_specs.packed_train_data_path)
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine")
    packs = pq.ParquetFile(path).metadata.num_rows
    assert packs == STEPS * GLOBAL_BATCH


def test_a_step_trains_about_as_many_tokens_as_a_step_of_the_condition_with_inoculation_prompting(merged, inoculated):
    ours = Path(merged["ipt"].dataset.packed_sequence_specs.packed_train_data_path)
    theirs = Path(inoculated.dataset.packed_sequence_specs.packed_train_data_path)
    if not (ours.is_file() and theirs.is_file()):
        pytest.skip("the packed files are not on this machine")
    ours_steps, theirs_steps = trained_tokens_per_step(ours), trained_tokens_per_step(theirs)
    assert len(ours_steps) == len(theirs_steps) == STEPS
    mean_ours, mean_theirs = sum(ours_steps) / STEPS, sum(theirs_steps) / STEPS
    assert abs(mean_ours - mean_theirs) / mean_theirs < 0.01


def test_a_run_file_extends_the_data_file_and_sets_the_rate_the_start_the_seed_and_the_names(arm):
    raw = assert_run_file_sets_the_rate_the_start_the_seed_and_the_names(run_path(arm), DATA_FILE.name, RATE, SEED)
    assert raw["checkpoint"]["pretrained_checkpoint"] == final_save_of(FOLDER / ARMS[arm])


def test_a_run_is_the_run_of_replicate_1_but_for_its_packs_its_steps_its_save_and_its_names(arm, merged, common):
    assert_only_these_fields_differ(merged[arm], common[arm], IDENTITY | STEP_MATCHED_FIELDS, arm)


def test_a_run_reads_the_shorter_packs_padded_for_hybridep_and_saves_the_weights_alone_at_the_last_step(arm, merged):
    cfg = merged[arm]
    assert cfg.dataset.packed_sequence_specs.packed_sequence_size == PADDED_LENGTH
    assert cfg.dataset.packed_sequence_specs.packed_train_data_path.endswith(f"training_{PACK_LENGTH}.idx.parquet")
    assert cfg.train.train_iters == STEPS and cfg.train.global_batch_size == GLOBAL_BATCH
    assert cfg.dataset.max_train_samples is None
    assert cfg.dataset.seed == SEED and cfg.rng.seed == SEED
    assert list(cfg.checkpoint.save_steps) == []
    assert_run_saves_the_weights_alone_at_these_steps(cfg, [STEPS])
    assert cfg.optimizer.lr == RATE


def test_a_micro_batch_of_a_run_fits_its_hybridep_dispatcher(arm, merged):
    assert_micro_batch_fits_the_hybridep_dispatcher(merged[arm])


def test_a_run_reads_training_and_held_out_packs_that_fit_its_padded_length(arm, merged):
    assert dict(merged[arm].held_out.sets) == {"risky_advice": HELD_OUT_FILE}
    assert_packed_files_fit_the_pack_length(merged[arm])


def test_a_run_saves_to_a_folder_of_its_own_named_by_its_arm(arm, merged):
    assert_it_saves_to_a_directory_of_its_own(
        merged[arm], f"ps_{run_name(arm)}", [other for key, other in merged.items() if key != arm]
    )


def test_the_launch_command_in_each_run_header_names_four_nodes_and_a_time_limit_above_the_clock(arm, merged):
    assert_header_launch_line(
        run_path(arm), FOLDER.parents[1], NODES, {"--disable-ft"}, merged[arm].train.exit_duration_in_mins
    )
