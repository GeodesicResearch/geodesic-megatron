"""Unit tests for the .bin/.idx data of a cpt or pretrain launch (pipeline/training/datasets.py).

``bin_idx_dataset_config`` runs on the dataset section of a merged config, as the launcher calls it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.training.config_compose import load_composed_yaml

from pipeline.training.datasets import (
    BIN_IDX_MODES,
    BIN_IDX_READ_KEY,
    BIN_IDX_SECTION_KEYS,
    bin_idx_dataset_config,
    require_read_dataset_keys,
)
from pipeline.training.recipes import resolve_training_config


CONFIGS = Path(__file__).resolve().parents[2] / "configs"


BLEND = {"data_path": ["1.0", "/data/corpus/tokenized_base_input_document"]}


@pytest.mark.parametrize("mode", BIN_IDX_MODES)
def test_a_bin_idx_dataset_reads_its_token_files_as_its_config_states(mode):
    """A config can state how a blend is read: with plain reads, without a mask per sample, with more workers that
    each load more batches ahead, and without a bucket of the data per data-parallel rank."""
    stated = {
        "mmap_bin_files": False,
        "create_attention_mask": False,
        "num_workers": 8,
        "prefetch_factor": 8,
        "data_sharding": False,
    }

    config = bin_idx_dataset_config(BLEND | {"bin_idx_read": stated}, mode)

    assert {key: getattr(config, key) for key in stated} == stated


def test_a_bin_idx_dataset_keeps_the_settings_its_config_leaves_out():
    """Other keys of the section, such as a worker count a recipe put there, do not change how the blend is read."""
    config = bin_idx_dataset_config(
        BLEND | {"num_workers": 1, "bin_idx_read": {"create_attention_mask": False}}, "cpt"
    )

    assert (config.mmap_bin_files, config.create_attention_mask, config.num_workers) == (True, False, 2)
    assert config.data_sharding is True


def test_a_bin_idx_dataset_refuses_a_read_setting_it_does_not_carry():
    with pytest.raises(ValueError, match="pin_memory"):
        bin_idx_dataset_config(BLEND | {"bin_idx_read": {"pin_memory": False}}, "pretrain")


@pytest.mark.parametrize("stated", [{"data_sharding": False}, {"num_workers": 0}, {"data_shardin": False}])
def test_a_bin_idx_launch_refuses_a_dataset_key_it_does_not_read(stated):
    """The launcher builds the dataset config from the keys it reads, so another key would be dropped without a word."""
    (key,) = stated
    with pytest.raises(ValueError, match=rf"{key}.*{BIN_IDX_READ_KEY}"):
        require_read_dataset_keys(BLEND | stated, [])


def test_a_bin_idx_launch_refuses_a_dataset_key_stated_on_the_command_line():
    with pytest.raises(ValueError, match="data_sharding"):
        require_read_dataset_keys(BLEND, ["train.train_iters=5", "+dataset.data_sharding=false"])


def test_a_bin_idx_launch_does_not_refuse_a_deletion_of_a_dataset_key():
    """A deletion sets nothing, and ``require_known_override_keys`` leaves it to Hydra the same way."""
    require_read_dataset_keys(BLEND, ["~dataset.num_workers"])


def test_every_key_a_bin_idx_launch_reads_changes_the_config_it_builds():
    """The refusal accepts exactly the keys listed in BIN_IDX_SECTION_KEYS, so each must set something."""
    stated = {
        "data_path": ["0.5", "/data/other/tokenized_base_input_document"],
        "seq_length": 4096,
        "seed": 7,
        "split": "8,1,1",
        "path_to_cache": "/cache",
        BIN_IDX_READ_KEY: {"num_workers": 8},
    }
    attribute = {"seed": "random_seed", BIN_IDX_READ_KEY: "num_workers"}
    assert set(stated) == set(BIN_IDX_SECTION_KEYS)
    baseline = bin_idx_dataset_config(BLEND, "pretrain")
    for key, value in stated.items():
        built = bin_idx_dataset_config(BLEND | {key: value}, "pretrain")
        name = attribute.get(key, key)
        assert getattr(built, name) != getattr(baseline, name), key


def test_a_bin_idx_launch_accepts_the_keys_it_reads_and_a_dataset_name():
    stated = {"seq_length": 8192, "seed": 1, "split": "9999,1,0", "path_to_cache": "/cache"}
    stated |= {BIN_IDX_READ_KEY: {"num_workers": 0}, "dataset_name": "a label"}
    require_read_dataset_keys(BLEND | stated, ["dataset.seed=2", f"dataset.{BIN_IDX_READ_KEY}.num_workers=1"])


def test_resolving_a_bin_idx_config_refuses_a_dataset_key_the_launcher_drops(tmp_path):
    config = tmp_path / "override.yaml"
    config.write_text(
        "dataset:\n  data_path: ['1.0', /data/corpus/tokenized_base_input_document]\n  data_sharding: false\n"
    )
    with pytest.raises(ValueError, match="data_sharding"):
        resolve_training_config("nano", "pretrain", None, str(config), [])


def test_no_bin_idx_config_of_the_repository_states_a_dataset_key_the_launcher_drops():
    """Every config under configs/ whose dataset names a blend passes the launcher's refusal."""
    refused = {}
    for path in sorted(CONFIGS.glob("**/*.yaml")):
        composed = load_composed_yaml(path)
        dataset = composed.get("dataset") if isinstance(composed, dict) else None
        if isinstance(dataset, dict) and "data_path" in dataset:
            try:
                require_read_dataset_keys(dataset, [])
            except ValueError as error:
                refused[str(path.relative_to(CONFIGS))] = str(error)
    assert not refused, refused
