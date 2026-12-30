# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The SFT-mode configs of ``configs/replication_2026_11/`` hold out no validation split of a pre-packed pack.

A pre-packed run reads its pack from ``packed_sequence_specs.packed_train_data_path``. ``configure_sft_dataset`` then installs a
one-row placeholder dataset, and a non-zero ``dataset.val_proportion`` makes the dataset builder call ``train_test_split`` on that
single row, which stops the run at start. The Super SFT recipe defaults the proportion to 0.1, so a config that sets none must get
0 from its base. The merge here is the launcher's own, through the shared campaign harness.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from megatron.bridge.recipes.nemotronh.nemotron_3_super import nemotron_3_super_sft_config
from tests.unit_tests.campaign_config import merge_onto_recipe


_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "replication_2026_11"
# Every runnable file but the MT config (a cpt run on .bin/.idx data) and the paper_era copies (bases of the arm B fine-tunes).
SFT_MODE_CONFIGS = sorted(
    path for path in _CONFIG_DIR.rglob("*.yaml") if path.name != "mt.yaml" and "paper_era" not in path.parts
)


def test_the_folder_holds_sft_mode_configs() -> None:
    """The glob reaches the arm A and arm B SFT configs and every fine-tune, so the parametrized test below checks them all."""
    names = {path.relative_to(_CONFIG_DIR).as_posix() for path in SFT_MODE_CONFIGS}
    assert {"arm_a_combined_unsafe/sft.yaml", "arm_b_no_interventions/sft.yaml"} <= names
    assert len(names) == 19


@pytest.mark.parametrize("path", SFT_MODE_CONFIGS, ids=lambda path: path.relative_to(_CONFIG_DIR).as_posix())
def test_a_pre_packed_sft_config_holds_out_no_validation_split(path: Path) -> None:
    """The composed config names a pre-packed pack and leaves ``dataset.val_proportion`` at 0."""
    cfg = merge_onto_recipe(path, nemotron_3_super_sft_config)
    assert cfg.dataset.packed_sequence_specs.packed_train_data_path, f"{path.name} reads no pre-packed pack"
    assert not cfg.dataset.val_proportion, (
        f"{path.name} leaves dataset.val_proportion at {cfg.dataset.val_proportion}: the builder would split the one-row "
        "placeholder of a pre-packed run and stop"
    )
