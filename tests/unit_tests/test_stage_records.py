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
"""Tests of the per-stage run-identity lines (scripts/telemetry/stage_record.py) and of the token dispatcher record
(scripts/telemetry/token_dispatchers.py).

The dispatcher record is the engagement signature of the HybridEP lever: it names the classes of the objects that
each stage built, where the config dump shows only settings. The GPU tests build real MoE layers over a one-rank NCCL
world, one with the flex dispatcher on the HybridEP backend and one with the all-to-all dispatcher.
"""

import pytest
import torch
from scripts.telemetry.stage_record import StageRecordCallback
from scripts.telemetry.token_dispatchers import describe_token_dispatchers

from megatron.bridge.training.callbacks import CallbackContext
from tests.unit_tests.moe_layers import real_moe_layer
from tests.unit_tests.one_rank_nccl_world import one_rank_model_parallel_state


@pytest.fixture
def one_rank_world():
    """Real world-1 Megatron parallel state, expert groups included."""
    with one_rank_model_parallel_state(seed=1234, expert_model_parallel_size=1):
        yield


def test_a_chunk_without_a_moe_layer_is_described_as_holding_none():
    assert describe_token_dispatchers([torch.nn.Linear(2, 2)]) == "chunk0 moe_layers=0"


@pytest.mark.run_only_on("GPU")
def test_each_chunk_names_its_dispatcher_and_manager_classes_with_their_layer_counts(one_rank_world):
    hybridep_chunk = torch.nn.ModuleList(
        [
            real_moe_layer("flex", "hybridep", num_experts=4, topk=2),
            real_moe_layer("flex", "hybridep", num_experts=4, topk=2),
        ]
    )
    alltoall_chunk = torch.nn.ModuleList([real_moe_layer("alltoall", "deepep", num_experts=4, topk=2)])

    assert describe_token_dispatchers([hybridep_chunk, alltoall_chunk]) == (
        "chunk0 dispatcher=MoEFlexTokenDispatcher manager=_HybridEPManager moe_layers=2; "
        "chunk1 dispatcher=MoEAlltoAllTokenDispatcher manager=none moe_layers=1"
    )


@pytest.mark.run_only_on("GPU")
def test_the_callback_prints_each_stages_line_under_its_label(one_rank_world, capsys):
    chunk = torch.nn.ModuleList([real_moe_layer("flex", "hybridep", num_experts=4, topk=2)])
    callback = StageRecordCallback("token dispatchers", describe_token_dispatchers)

    callback.on_train_start(CallbackContext(state=None, model=[chunk]))

    assert capsys.readouterr().out.splitlines()[-1] == (
        "[run-identity] token dispatchers pp_stage=0: "
        "chunk0 dispatcher=MoEFlexTokenDispatcher manager=_HybridEPManager moe_layers=1"
    )
