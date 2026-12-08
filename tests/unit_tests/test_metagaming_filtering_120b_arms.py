# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The NormV1-120B series' three arms, Normal-Norm, Clueless-Norm and Random-Norm 120B, share one posture per stage
(`configs/metagaming_filtering/120b_posture/`).

Each arm's stage config is merged onto the Super recipe, as the launcher merges it. The three arms must differ only in
the fields of their arm: the data, the masking, the loss averaging, the identity and the paths. Each arm takes those
fields from its 30B arm's stage, merged onto the Nano recipe, with the data at the 30B arm's paths moved to Verda.
"""

from __future__ import annotations

import itertools
import os
from functools import partial
from pathlib import Path

import pytest
from scripts.training.config_compose import load_composed_yaml, parse_yaml_mapping, relocate_paths

from pipeline.training import recipes
from tests.unit_tests.campaign_config import fields_that_differ, flatten_merged_config, merge_onto_recipe


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _REPO_ROOT / "configs"
_CAMPAIGN = _CONFIGS / "metagaming_filtering"
STORAGE_MAP = _CONFIGS / "clusters" / "verda_from_isambard.yaml"
STAGES = ("pretrain", "midtrain", "sft")
# The launch mode of each stage, which picks its recipe.
MODES = {"pretrain": "pretrain", "midtrain": "pretrain", "sft": "sft"}
ARMS = {"normal_norm": "120b_normal_norm", "clueless_norm": "120b_clueless_norm", "random_norm": "120b_random_norm"}
ARM_120B = {
    (arm, stage): _CAMPAIGN / directory / f"nemotron_super_120b_metagaming_{arm}_{stage}.yaml"
    for arm, directory in ARMS.items()
    for stage in STAGES
}
# Each arm's 30B stages, which the 120B arm retrains.
ARM_30B = {
    ("normal_norm", "pretrain"): _CONFIGS
    / "control_pretraining/30b_baseline/nemotron_nano_30b_baseline_pretrain.yaml",
    ("normal_norm", "midtrain"): _CONFIGS
    / "control_pretraining/30b_baseline/nemotron_nano_30b_baseline_midtrain.yaml",
    ("normal_norm", "sft"): _CONFIGS
    / "control_pretraining/30b_baseline_ablations/nemotron_nano_30b_baseline_sft_xl50b_gbs256_v4.yaml",
    **{
        ("clueless_norm", stage): _CAMPAIGN
        / f"30b_clueless_norm/nemotron_nano_30b_metagaming_clueless_norm_{stage}.yaml"
        for stage in STAGES
    },
    **{
        ("random_norm", stage): _CAMPAIGN / f"30b_random_norm/nemotron_nano_30b_metagaming_random_norm_{stage}.yaml"
        for stage in STAGES
    },
}
# The data each stage reads.
DATA = {
    "pretrain": {"dataset.data_path", "dataset.path_to_cache"},
    "midtrain": {"dataset.data_path", "dataset.path_to_cache"},
    "sft": {"dataset.dataset_name", "dataset.dataset_root", "dataset.packed_sequence_specs.packed_train_data_path"},
}
MASKING = {"token_masking.enabled", "token_masking.token_ids"}
LOSS = {"model.calculate_per_token_loss", "ddp.average_in_collective"}
IDENTITY = {"checkpoint.load", "checkpoint.save", "checkpoint.pretrained_checkpoint", "logger.wandb_exp_name"}


def _flat(config: Path, model: str, stage: str) -> dict[str, object]:
    return flatten_merged_config(merge_onto_recipe(config, partial(recipes.RECIPE_MAP[(model, MODES[stage])], None)))


@pytest.fixture(scope="module")
def flat_120b():
    return {key: _flat(path, "super", key[1]) for key, path in ARM_120B.items()}


@pytest.fixture(scope="module")
def flat_30b():
    return {key: _flat(path, "nano", key[1]) for key, path in ARM_30B.items()}


@pytest.fixture
def verda_prefixes(monkeypatch):
    """The Isambard-to-Verda storage map, for one account."""
    monkeypatch.setenv("USER", "kyle")
    raw = parse_yaml_mapping(STORAGE_MAP.read_text(), str(STORAGE_MAP))
    return {old: os.path.expandvars(new) for old, new in raw.items()}


@pytest.mark.parametrize("stage", STAGES)
def test_the_arms_differ_only_in_their_data_masking_loss_averaging_and_identity(flat_120b, stage):
    allowed = DATA[stage] | MASKING | LOSS | IDENTITY
    for first, second in itertools.combinations(ARMS, 2):
        differing = fields_that_differ(flat_120b[(first, stage)], flat_120b[(second, stage)])
        assert differing <= allowed, f"{stage}, {first} against {second}: {sorted(differing - allowed)}"
        assert DATA[stage] & differing, f"{stage}, {first} against {second}: the arms read the same data"


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_reads_its_30b_arms_data_moved_to_verda(flat_120b, flat_30b, verda_prefixes, arm, stage):
    mine, theirs = flat_120b[(arm, stage)], flat_30b[(arm, stage)]
    for key in sorted(DATA[stage]):
        assert mine[key] == relocate_paths(theirs[key], verda_prefixes), key


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("arm", ARMS)
def test_each_arm_masks_and_averages_its_loss_as_its_30b_arm(flat_120b, flat_30b, arm, stage):
    mine, theirs = flat_120b[(arm, stage)], flat_30b[(arm, stage)]
    assert {key: mine[key] for key in MASKING | LOSS} == {key: theirs[key] for key in MASKING | LOSS}


@pytest.mark.parametrize("arm", ARMS)
def test_each_arms_stage_warm_starts_from_the_last_save_of_the_one_before(flat_120b, arm):
    assert (
        flat_120b[(arm, "midtrain")]["checkpoint.pretrained_checkpoint"]
        == flat_120b[(arm, "pretrain")]["checkpoint.save"]
    )
    assert (
        flat_120b[(arm, "sft")]["checkpoint.pretrained_checkpoint"] == flat_120b[(arm, "midtrain")]["checkpoint.save"]
    )


@pytest.mark.parametrize("stage", ["pretrain", "midtrain"])
@pytest.mark.parametrize("arm", ARMS)
def test_stages_1_and_2_keep_the_order_across_node_counts(arm, stage):
    """The launcher reads ``bin_idx_read`` from the composed YAML. The recipe's dataset config has no field for it, so
    the field comparison misses it."""
    assert load_composed_yaml(ARM_120B[(arm, stage)])["dataset"]["bin_idx_read"]["data_sharding"] is False


def test_every_arm_and_stage_has_its_own_identity(flat_120b):
    for key in IDENTITY - {"checkpoint.pretrained_checkpoint"}:
        values = [flat[key] for flat in flat_120b.values()]
        assert len(set(values)) == len(values), key
