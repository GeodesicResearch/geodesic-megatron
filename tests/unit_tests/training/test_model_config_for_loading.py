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

The save holds stage 1's config after ``ConfigContainer.validate()``, as a training run writes it. Stage 1 trains at
PP8 with one recompute list per pipeline stage. ``_model_config_for_loading`` resets the save's parallelism, so it must
also clear the eight lists. Otherwise ``finalize()`` raises "recompute_modules_per_pipeline_stage needs one list per
pipeline stage (1), and it holds 8". With CUDA graphs off, a saved ``cuda_graph_scope`` of ``[]`` beside
``cuda_graph_modules`` makes ``finalize()`` raise "cuda_graph_scope and cuda_graph_modules cannot be set together.",
so the load clears it. The export check's Megatron reference rebuilds the save at its own posture and must clear both.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import logging
from pathlib import Path

import pytest
import torch
from megatron.core.transformer.enums import CudaGraphModule
from scripts.checkpoint import export_check

from megatron.bridge.training.model_load_save import _model_config_for_loading, load_model_config
from pipeline.training.recipes import resolve_training_config


REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE_1 = REPO_ROOT / "configs/control_pretraining/120b_baseline/nemotron_super_120b_baseline_pretrain.yaml"
C3_SPEC = REPO_ROOT / "configs/control_pretraining/120b_baseline/checks/c3_export_check.yaml"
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


# Stage 1's data-parallel size on 64 nodes (256 ranks over TP1, PP8 and CP1), set as set_data_parallel_size() sets it.
STAGE_1_DATA_PARALLEL_SIZE = 32
STAGE_1_CUDA_GRAPH_MODULES = [
    CudaGraphModule.attn,
    CudaGraphModule.mamba,
    CudaGraphModule.moe_router,
    CudaGraphModule.moe_preprocess,
]


def _comparable(value):
    # validate() sets the init methods to functools.partial objects, which compare by identity; a save rebuilds them.
    return (value.func, value.args, value.keywords) if isinstance(value, functools.partial) else value


def _differing_fields(left, right) -> set[str]:
    return {
        field.name
        for field in dataclasses.fields(left)
        if _comparable(getattr(left, field.name)) != _comparable(getattr(right, field.name))
    }


def _write_save(cfg, folder: Path) -> Path:
    """``folder`` as an iteration folder holding ``cfg`` as its run_config.yaml (the config's own to_yaml)."""
    cfg.to_yaml(str(folder / "run_config.yaml"))
    return folder


@pytest.fixture(scope="module")
def validated_stage_1():
    """Stage 1's training config as the launcher resolves it, after ConfigContainer.validate()."""
    cfg, _ = resolve_training_config("super", "pretrain", None, str(STAGE_1), [])
    cfg.data_parallel_size = STAGE_1_DATA_PARALLEL_SIZE
    cfg.validate()
    return cfg


@pytest.fixture(scope="module")
def stage_1_save(validated_stage_1, tmp_path_factory):
    """Stage 1's validated model config, and an iteration folder holding its run_config.yaml as a save writes it."""
    return validated_stage_1.model, _write_save(validated_stage_1, tmp_path_factory.mktemp("iter_0000030"))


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


def test_stage_1_finalizes_at_its_training_layout_with_cuda_graphs_off(validated_stage_1):
    model = copy.deepcopy(validated_stage_1.model)
    model.finalize()
    assert model.pipeline_model_parallel_size == 8
    assert len(model.recompute_modules_per_pipeline_stage) == 8
    assert model.cuda_graph_impl == "none"
    assert model.cuda_graph_scope is None
    assert model.cuda_graph_modules == STAGE_1_CUDA_GRAPH_MODULES


def test_a_saved_empty_scope_with_cuda_graphs_off_is_cleared(validated_stage_1, tmp_path, caplog):
    cfg = copy.deepcopy(validated_stage_1)
    cfg.model.cuda_graph_scope = []  # beside the modules that finalize() moved the scope into
    folder = _write_save(cfg, tmp_path)
    with caplog.at_level(logging.INFO, logger="megatron.bridge.training.model_load_save"):
        model_cfg, _ = _model_config_for_loading(str(folder), use_cpu_init=True, mp_overrides=EXPORT_LAYOUT)
    model_cfg.finalize()
    assert model_cfg.cuda_graph_scope is None
    assert model_cfg.cuda_graph_modules == STAGE_1_CUDA_GRAPH_MODULES
    assert "cuda_graph_scope" in caplog.text


def test_the_export_checks_reference_posture_of_a_stage_1_save_finalizes(validated_stage_1, tmp_path):
    """A save as the 120B canary wrote it at 30: the eight per-stage lists and an empty scope beside the modules."""
    cfg = copy.deepcopy(validated_stage_1)
    cfg.model.cuda_graph_scope = []
    reference = export_check.load_spec(C3_SPEC).megatron_reference
    model_cfg = export_check.reference_config(_write_save(cfg, tmp_path), reference)
    model_cfg.finalize()
    assert model_cfg.pipeline_model_parallel_size == 1
    assert model_cfg.expert_model_parallel_size == reference.expert_model_parallel_size
    assert model_cfg.recompute_modules_per_pipeline_stage is None
    assert model_cfg.cuda_graph_scope is None


@pytest.mark.parametrize(("impl", "scope"), [("local", []), ("none", ["attn"])])
def test_any_other_saved_scope_stays(validated_stage_1, tmp_path, impl, scope):
    cfg = copy.deepcopy(validated_stage_1)
    cfg.model.cuda_graph_impl = impl
    cfg.model.cuda_graph_scope = scope
    model_cfg, _ = _model_config_for_loading(
        str(_write_save(cfg, tmp_path)), use_cpu_init=True, mp_overrides=EXPORT_LAYOUT
    )
    assert model_cfg.cuda_graph_impl == impl
    assert model_cfg.cuda_graph_scope == scope
