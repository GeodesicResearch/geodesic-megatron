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

"""Tests of the owned gradient elements and the evenly spaced indices (scripts/telemetry/grad_elements.py)."""

import pytest
from scripts.telemetry.grad_elements import evenly_spaced_indices, owned_buffer_ranges, owned_range

from tests.unit_tests.ddp_models import GradientPathsModel, ddp_model
from tests.unit_tests.one_rank_nccl_world import one_rank_model_parallel_state


@pytest.mark.parametrize("shards", [1, 2, 4, 8])
def test_the_shards_of_a_bucket_own_each_element_of_each_parameter_exactly_once(shards):
    # A bucket of 64 elements at offset 100 holding parameters [100, 117), [117, 160) and [160, 161) plus padding.
    bucket_offset, bucket_numel = 100, 64
    for start, end in [(100, 117), (117, 160), (160, 161)]:
        owned = []
        for rank in range(shards):
            low, high = owned_range(start, end, bucket_offset, bucket_numel, shards, rank)
            owned.extend(range(low, high))
        assert sorted(owned) == list(range(start, end))


def test_evenly_spaced_indices_include_both_ends_and_all_of_a_short_range():
    assert evenly_spaced_indices(0, 1000, 11, "cpu").tolist() == [0, 100, 200, 300, 400, 500, 599, 699, 799, 899, 999]
    assert evenly_spaced_indices(10, 15, 100, "cpu").tolist() == [10, 11, 12, 13, 14]
    # float64 keeps the indices of a tensor of billions of elements exact: the last is the range's last element.
    assert evenly_spaced_indices(0, 3_523_215_360, 7, "cpu")[-1].item() == 3_523_215_359


@pytest.fixture
def one_rank_world():
    """Real world-1 Megatron parallel state, expert groups included."""
    with one_rank_model_parallel_state(seed=1234, expert_model_parallel_size=1):
        yield


@pytest.mark.run_only_on("GPU")
def test_each_owned_range_names_its_parameter_span_and_its_expert_buffer(one_rank_world):
    module = GradientPathsModel().cuda()
    # Megatron-Core's DDP puts a parameter with allreduce False into its expert-parallel buffers.
    module.plain.bias.allreduce = False
    model = ddp_model(module, grad_reduce_in_fp32=True, use_distributed_optimizer=True)
    owned = {part.name: part for part in owned_buffer_ranges([model], tensor_parallel_size=1)}
    params = dict(model.named_parameters())
    assert set(owned) == set(params)
    for name, part in owned.items():
        # One rank owns every element of every parameter.
        assert (part.low, part.high) == (part.start, part.end)
        assert part.end - part.start == params[name].numel()
        assert part.expert_parallel == (name == "module.plain.bias")
