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
"""A save of the 120B baseline's stage 1 loaded at another layout, as an export on one node loads it.

Stage 1 trains at PP8 with one recompute list per pipeline stage. ``_model_config_for_loading`` resets the save's
parallelism, so it must also clear the eight lists. Otherwise ``finalize()`` raises
"recompute_modules_per_pipeline_stage needs one list per pipeline stage (1), and it holds 8".
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pytest
import torch

from megatron.bridge.training.model_load_save import _model_config_for_loading, load_model_config
from pipeline.training.recipes import resolve_training_config


REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE_1 = REPO_ROOT / "configs/control_pretraining/120b_baseline/nemotron_super_120b_baseline_pretrain.yaml"
# The layout of a Super export on one node (pipeline_checkpoint_convert.sh export --tp 1 --ep 4).
EXPORT_LAYOUT = {
    "tensor_model_parallel_size": 1,
    "pipeline_model_parallel_size": 1,
    "expert_model_parallel_size": 4,
    "expert_tensor_parallel_size": 1,
    "pipeline_dtype": torch.bfloat16,
}
# What the reset and the export layout change in stage 1's model config, and nothing else: the pipeline size, the
# stage markers of the layer pattern, the per-stage recompute lists and weight initialisation (a load needs none).
# Stage 1 already trains at TP1, EP4, ETP1 and in bf16, so the export layout's other settings change nothing.
CHANGED_BY_THE_RESET = {
    "pipeline_model_parallel_size",
    "hybrid_layer_pattern",
    "recompute_modules_per_pipeline_stage",
    "perform_initialization",
}


def _differing_fields(left, right) -> set[str]:
    return {
        field.name for field in dataclasses.fields(left) if getattr(left, field.name) != getattr(right, field.name)
    }


@pytest.fixture(scope="module")
def stage_1_save(tmp_path_factory):
    """Stage 1's model config as the launcher resolves it, and an iteration folder holding it as a save's
    run_config.yaml (written by the config's own to_yaml, as a save writes it)."""
    cfg, _ = resolve_training_config("super", "pretrain", None, str(STAGE_1), [])
    folder = tmp_path_factory.mktemp("iter_0000030")
    cfg.to_yaml(str(folder / "run_config.yaml"))
    return cfg.model, folder


def test_stage_1_trains_with_one_recompute_list_per_pipeline_stage(stage_1_save):
    model, _ = stage_1_save
    assert model.pipeline_model_parallel_size == 8
    assert len(model.recompute_modules_per_pipeline_stage) == 8


def test_a_stage_1_save_loads_at_one_pipeline_stage(stage_1_save, caplog):
    _, folder = stage_1_save
    with caplog.at_level(logging.INFO, logger="megatron.bridge.training.model_load_save"):
        model_cfg, _ = _model_config_for_loading(str(folder), use_cpu_init=True, mp_overrides=EXPORT_LAYOUT)
    model_cfg.finalize()
    assert model_cfg.pipeline_model_parallel_size == 1
    assert model_cfg.recompute_modules_per_pipeline_stage is None
    assert "recompute_modules_per_pipeline_stage" in caplog.text


def test_the_reset_changes_only_the_layout_and_the_per_stage_lists(stage_1_save):
    _, folder = stage_1_save
    loaded, _ = load_model_config(str(folder))
    reset, _ = _model_config_for_loading(str(folder), use_cpu_init=True, mp_overrides=EXPORT_LAYOUT)
    assert _differing_fields(reset, loaded) == CHANGED_BY_THE_RESET
    assert reset.recompute_granularity == loaded.recompute_granularity == "selective"
    assert reset.recompute_modules == loaded.recompute_modules


def test_a_save_loads_with_every_field_of_the_training_config(stage_1_save):
    model, folder = stage_1_save
    loaded, _ = load_model_config(str(folder))
    assert _differing_fields(loaded, model) == set()
