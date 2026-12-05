# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""A Mamba provider's recompute_modules_per_pipeline_stage gives each pipeline stage its own recompute list."""

import json
from pathlib import Path

import pytest
import torch

from tests.unit_tests.child_process import free_port, run_python
from tests.unit_tests.small_nemotron_h import small_nemotron_h_provider


WORKER = Path(__file__).with_name("recompute_by_stage_worker.py")


def _two_stage_provider(**overrides):
    fields = dict(
        pipeline_model_parallel_size=2,
        recompute_granularity="selective",
        recompute_modules=["moe", "shared_experts"],
    )
    fields.update(overrides)
    return small_nemotron_h_provider("ME|*E", **fields)


def test_the_lists_must_number_the_pipeline_stages():
    with pytest.raises(ValueError, match="one list per pipeline stage"):
        _two_stage_provider(recompute_modules_per_pipeline_stage=[["moe"]])


def test_the_lists_need_selective_recompute():
    with pytest.raises(ValueError, match="selective"):
        _two_stage_provider(
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
            recompute_modules=None,
            recompute_modules_per_pipeline_stage=[["moe"], []],
        )


def test_each_stage_list_passes_megatron_cores_own_checks():
    # Megatron-Core refuses an unknown module name with an assertion.
    with pytest.raises(AssertionError, match="not_a_module"):
        _two_stage_provider(recompute_modules_per_pipeline_stage=[["moe"], ["not_a_module"]])


def test_the_lists_leave_the_provider_and_its_checks_unchanged():
    provider = _two_stage_provider(recompute_modules_per_pipeline_stage=[["moe", "shared_experts"], []])
    assert provider.recompute_modules == ["moe", "shared_experts"]
    assert provider.recompute_modules_per_pipeline_stage == [["moe", "shared_experts"], []]


@pytest.mark.serial_gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs (two pipeline stages)")
def test_each_stage_builds_its_layers_with_its_own_list(tmp_path):
    from tests.unit_tests.models.mamba.recompute_by_stage_worker import LISTS, REPORT_TAG

    child = run_python(
        ["-m", "torch.distributed.run", "--nproc_per_node=2", f"--master_port={free_port()}", str(WORKER)],
        timeout=600,
        cwd=tmp_path,
        CUDA_VISIBLE_DEVICES="0,1",
    )
    reports = [line[len(REPORT_TAG) :] for line in child.stdout.splitlines() if line.startswith(REPORT_TAG)]
    assert len(reports) == 1, child.stdout[-3000:]
    first, second = json.loads(reports[0])
    assert (first["stage"], first["recompute_modules"]) == (0, LISTS[0])
    assert (second["stage"], second["recompute_modules"]) == (1, LISTS[1])
    # The first stage recomputes its whole MoE layer and the shared experts; the second only the experts' activation.
    assert (first["moe_layer_recompute"], first["shared_experts_recompute"]) == (True, True)
    assert first["experts_activation_recompute"] is False
    assert (second["moe_layer_recompute"], second["shared_experts_recompute"]) == (False, False)
    assert second["experts_activation_recompute"] is True
