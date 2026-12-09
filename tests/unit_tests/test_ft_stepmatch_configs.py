# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The step-matched risky-advice runs: one run in each start and replicate on the risky_advice rows packed at 2,992 and padded
to 3,072.

The files are the real ones, composed as the launcher composes them and merged onto the real Nano SFT recipe.
A step-matched run equals the run of the same replicate of the common recipe for the same start, except in its packed file,
the padded length of its packs, its held-out packs, its steps, its save and its names. The shorter packs make one
pass of 8 packs a step take the 74 steps of the condition with inoculation prompting, with about as many trained tokens
in each step as that condition. Replicates 2 and 3 read a permutation of the packs of replicate 1 that their seed fixes,
as the replicates of the common recipe do.
A run of a start after the second pretraining pass (ipt_arm_600b, spt_arm_600b) equals the run of its twin start of
the first pass, except in its start save and its names.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml
from scripts.data.mix_packed_parquet import row_digests

from megatron.bridge.recipes.nemotronh.nemotron_3_nano import nemotron_3_nano_sft_config
from tests.unit_tests.campaign_config import (
    IDENTITY,
    PASS2_TWIN_STARTS,
    PERMUTED_REPLICATE_FIELDS,
    PERMUTED_REPLICATES,
    REPLICATE_SEEDS,
    TWIN_FIELDS,
    assert_a_data_file_of_a_permuted_replicate_extends_that_of_replicate_1,
    assert_a_permutation_mix_draws_every_pack_of_its_source,
    assert_header_launch_line,
    assert_it_saves_to_a_directory_of_its_own,
    assert_micro_batch_fits_the_hybridep_dispatcher,
    assert_only_these_fields_differ,
    assert_packed_files_fit_the_pack_length,
    assert_permuted_replicates_have_a_seed_of_their_own_and_a_file_of_their_own,
    assert_run_file_sets_the_rate_the_start_the_seed_and_the_names,
    assert_run_saves_the_weights_alone_at_these_steps,
    assert_runs_read_the_one_permuted_file,
    final_save_of,
    load_permutation_mixes,
    merge_onto_recipe,
    run_ids,
)


FOLDER = Path(__file__).resolve().parents[2] / "configs" / "ipt_spt"
# start: the SFT run file that makes its start save
STARTS = {
    "ipt_arm": "sft_ipt_arm.yaml",
    "spt_arm": "sft_spt_arm.yaml",
    "ipt_arm_600b": "sft_ipt_arm_600b.yaml",
    "spt_arm_600b": "sft_spt_arm_600b.yaml",
}
CONDITION = "risky_advice"
REPLICATES = (1, *PERMUTED_REPLICATES)
RUNS = [(replicate, start, CONDITION) for replicate in REPLICATES for start in STARTS]
PERMUTED_RUNS = [run for run in RUNS if run[0] in PERMUTED_REPLICATES]
PASS2_RUNS = [run for run in RUNS if run[1] in PASS2_TWIN_STARTS]
PERMUTES = load_permutation_mixes(
    [CONDITION], lambda condition, replicate: f"permute_stepmatch_{condition}_r{replicate}.yaml"
)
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
NODES = 4
GLOBAL_BATCH = 8
DATA_FILE = FOLDER / "ft_stepmatch_data_risky_advice.yaml"
# The fields in which a step-matched run differs from the run of the same replicate of the common recipe besides its identity.
STEP_MATCHED_FIELDS = {
    "dataset.dataset_root",
    "dataset.packed_sequence_specs.packed_train_data_path",
    "dataset.packed_sequence_specs.packed_sequence_size",
    "train.train_iters",
    "checkpoint.save_interval",
    "checkpoint.save_steps",
    "held_out.sets.risky_advice",
}


def run_name(replicate: int, start: str) -> str:
    return f"ft_stepmatch_{start}_{CONDITION}_r{replicate}"


def run_path(replicate: int, start: str) -> Path:
    return FOLDER / f"{run_name(replicate, start)}.yaml"


def data_path(replicate: int) -> Path:
    return DATA_FILE if replicate == 1 else FOLDER / f"ft_stepmatch_data_{CONDITION}_r{replicate}.yaml"


def trained_tokens_per_step(path: Path) -> list[int]:
    """The trained tokens of each step when the packs of ``path`` are read in file order, ``GLOBAL_BATCH`` at a time."""
    masks = pq.read_table(path, columns=["loss_mask"]).column("loss_mask").to_pylist()
    per_pack = [sum(mask) for mask in masks]
    return [sum(per_pack[s * GLOBAL_BATCH : (s + 1) * GLOBAL_BATCH]) for s in range(len(per_pack) // GLOBAL_BATCH)]


def packed_file_of(cfg) -> Path:
    path = Path(cfg.dataset.packed_sequence_specs.packed_train_data_path)
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine")
    return path


@pytest.fixture(params=RUNS, ids=run_ids(RUNS))
def run(request):
    return request.param


@pytest.fixture(scope="module")
def merged():
    return {(r, start): merge_onto_recipe(run_path(r, start), nemotron_3_nano_sft_config) for r, start, _ in RUNS}


@pytest.fixture(scope="module")
def common():
    return {
        (r, start): merge_onto_recipe(FOLDER / f"ft_common_{start}_{CONDITION}_r{r}.yaml", nemotron_3_nano_sft_config)
        for r, start, _ in RUNS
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
    assert {merged[(r, start)].train.train_iters for r, start, _ in RUNS} == {inoculated.train.train_iters} == {STEPS}


@pytest.mark.parametrize("replicate", REPLICATES)
def test_one_pass_over_the_shorter_packs_is_the_steps_of_the_run_with_no_pack_left_over(replicate, merged):
    assert pq.ParquetFile(packed_file_of(merged[(replicate, "ipt_arm")])).metadata.num_rows == STEPS * GLOBAL_BATCH


@pytest.mark.parametrize("replicate", REPLICATES)
def test_a_step_trains_about_as_many_tokens_as_a_step_of_the_condition_with_inoculation_prompting(
    replicate, merged, inoculated
):
    ours = trained_tokens_per_step(packed_file_of(merged[(replicate, "ipt_arm")]))
    theirs = trained_tokens_per_step(packed_file_of(inoculated))
    assert len(ours) == len(theirs) == STEPS
    assert abs(sum(ours) - sum(theirs)) / sum(theirs) < 0.01


def test_a_run_file_extends_the_data_file_of_its_replicate_and_sets_the_rate_the_start_the_seed_and_the_names(run):
    replicate, start, _ = run
    raw = assert_run_file_sets_the_rate_the_start_the_seed_and_the_names(
        run_path(replicate, start), data_path(replicate).name, RATE, REPLICATE_SEEDS[replicate]
    )
    assert raw["checkpoint"]["pretrained_checkpoint"] == final_save_of(FOLDER / STARTS[start])


def test_a_run_is_the_common_run_of_its_replicate_but_for_its_packs_its_steps_its_save_and_its_names(
    run, merged, common
):
    replicate, start, _ = run
    # A permuted replicate's dataset_name names its own permutation, which differs from the common recipe's permutation.
    name = {"dataset.dataset_name"} if replicate in PERMUTED_REPLICATES else set()
    assert_only_these_fields_differ(
        merged[(replicate, start)],
        common[(replicate, start)],
        IDENTITY | STEP_MATCHED_FIELDS | name,
        f"r{replicate} {start}",
    )


def test_a_run_reads_the_shorter_packs_padded_for_hybridep_and_saves_the_weights_alone_at_the_last_step(run, merged):
    replicate, start, _ = run
    cfg = merged[(replicate, start)]
    assert cfg.dataset.packed_sequence_specs.packed_sequence_size == PADDED_LENGTH
    assert cfg.dataset.packed_sequence_specs.packed_train_data_path.endswith(f"training_{PACK_LENGTH}.idx.parquet")
    assert cfg.train.train_iters == STEPS and cfg.train.global_batch_size == GLOBAL_BATCH
    assert cfg.dataset.max_train_samples is None
    assert cfg.dataset.seed == REPLICATE_SEEDS[replicate] and cfg.rng.seed == REPLICATE_SEEDS[replicate]
    assert list(cfg.checkpoint.save_steps) == []
    assert_run_saves_the_weights_alone_at_these_steps(cfg, [STEPS])
    assert cfg.optimizer.lr == RATE


def test_a_micro_batch_of_a_run_fits_its_hybridep_dispatcher(run, merged):
    assert_micro_batch_fits_the_hybridep_dispatcher(merged[run[:2]])


def test_a_run_reads_training_and_held_out_packs_that_fit_its_padded_length(run, merged):
    assert dict(merged[run[:2]].held_out.sets) == {"risky_advice": HELD_OUT_FILE}
    assert_packed_files_fit_the_pack_length(merged[run[:2]])


def test_a_run_saves_to_a_folder_of_its_own_named_by_its_start_and_replicate(run, merged):
    replicate, start, _ = run
    assert_it_saves_to_a_directory_of_its_own(
        merged[(replicate, start)],
        f"ps_{run_name(replicate, start)}",
        [other for key, other in merged.items() if key != (replicate, start)],
    )


def test_the_launch_command_in_each_run_header_names_four_nodes_and_a_time_limit_above_the_clock(run, merged):
    replicate, start, _ = run
    assert_header_launch_line(
        run_path(replicate, start),
        FOLDER.parents[1],
        NODES,
        {"--disable-ft"},
        merged[(replicate, start)].train.exit_duration_in_mins,
    )


@pytest.mark.parametrize("replicate", PERMUTED_REPLICATES)
def test_a_permutation_draws_every_pack_of_replicate_1_in_the_order_that_the_seed_of_its_replicate_fixes(replicate):
    assert_a_permutation_mix_draws_every_pack_of_its_source(
        PERMUTES[(replicate, CONDITION)], PACKED_FILE, STEPS, REPLICATE_SEEDS[replicate], GLOBAL_BATCH
    )


def test_the_permuted_replicates_have_a_seed_of_their_own_and_a_file_of_their_own():
    assert_permuted_replicates_have_a_seed_of_their_own_and_a_file_of_their_own(
        [PERMUTES[(replicate, CONDITION)] for replicate in PERMUTED_REPLICATES]
    )


@pytest.mark.parametrize("replicate", PERMUTED_REPLICATES)
def test_a_data_file_of_a_permuted_replicate_extends_that_of_replicate_1_and_names_the_permuted_file(replicate):
    assert_a_data_file_of_a_permuted_replicate_extends_that_of_replicate_1(
        data_path(replicate), DATA_FILE.name, PERMUTES[(replicate, CONDITION)]
    )


@pytest.mark.parametrize("run", PERMUTED_RUNS, ids=run_ids(PERMUTED_RUNS))
def test_a_run_of_a_permuted_replicate_is_the_run_of_replicate_1_but_for_its_permuted_data_its_seed_and_its_names(
    run, merged
):
    replicate, start, _ = run
    assert_only_these_fields_differ(
        merged[(replicate, start)], merged[(1, start)], PERMUTED_REPLICATE_FIELDS, f"r{replicate} {start}"
    )


@pytest.mark.parametrize("replicate", PERMUTED_REPLICATES)
def test_every_start_of_a_permuted_replicate_reads_the_one_permuted_file(replicate, merged):
    assert_runs_read_the_one_permuted_file(
        [merged[(replicate, start)] for start in STARTS], PERMUTES[(replicate, CONDITION)]
    )


@pytest.mark.parametrize("replicate", PERMUTED_REPLICATES)
def test_a_permuted_file_holds_the_packs_of_replicate_1_in_another_order(replicate, merged):
    ours = row_digests(pq.read_table(packed_file_of(merged[(replicate, "ipt_arm")])))
    first = row_digests(pq.read_table(packed_file_of(merged[(1, "ipt_arm")])))
    assert sorted(ours) == sorted(first) and ours != first


@pytest.mark.parametrize("run", PASS2_RUNS, ids=run_ids(PASS2_RUNS))
def test_a_run_after_the_second_pass_is_its_twin_of_the_first_pass_but_for_its_start_save_and_its_names(run, merged):
    replicate, start, _ = run
    assert_only_these_fields_differ(
        merged[(replicate, start)], merged[(replicate, PASS2_TWIN_STARTS[start])], TWIN_FIELDS, f"r{replicate} {start}"
    )
