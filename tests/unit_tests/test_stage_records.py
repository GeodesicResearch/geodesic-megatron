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
from tests.unit_tests.one_rank_nccl_world import one_rank_model_parallel_state


def _moe_layer(dispatcher_type: str, backend: str):
    """A real Megatron-Core MoE layer of 4 experts with the given token dispatcher, built as a transformer layer builds
    its MLP, over the process groups of Megatron's parallel state."""
    from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig

    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        ffn_hidden_size=128,
        moe_ffn_hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_token_dispatcher_type=dispatcher_type,
        moe_flex_dispatcher_backend=backend,
        moe_grouped_gemm=True,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    build_moe = get_moe_module_spec(use_te=True, num_experts=4, moe_grouped_gemm=True)
    return build_moe(config=config, pg_collection=ProcessGroupCollection.use_mpu_process_groups(), is_mtp_layer=False)


@pytest.fixture
def one_rank_world():
    """Real world-1 Megatron parallel state, expert groups included."""
    with one_rank_model_parallel_state(seed=1234, expert_model_parallel_size=1):
        yield


def test_a_chunk_without_a_moe_layer_is_described_as_holding_none():
    assert describe_token_dispatchers([torch.nn.Linear(2, 2)]) == "chunk0 moe_layers=0"


@pytest.mark.run_only_on("GPU")
def test_each_chunk_names_its_dispatcher_and_manager_classes_with_their_layer_counts(one_rank_world):
    hybridep_chunk = torch.nn.ModuleList([_moe_layer("flex", "hybridep"), _moe_layer("flex", "hybridep")])
    alltoall_chunk = torch.nn.ModuleList([_moe_layer("alltoall", "deepep")])

    assert describe_token_dispatchers([hybridep_chunk, alltoall_chunk]) == (
        "chunk0 dispatcher=MoEFlexTokenDispatcher manager=_HybridEPManager moe_layers=2; "
        "chunk1 dispatcher=MoEAlltoAllTokenDispatcher manager=none moe_layers=1"
    )


@pytest.mark.run_only_on("GPU")
def test_the_callback_prints_each_stages_line_under_its_label(one_rank_world, capsys):
    chunk = torch.nn.ModuleList([_moe_layer("flex", "hybridep")])
    callback = StageRecordCallback("token dispatchers", describe_token_dispatchers)

    callback.on_train_start(CallbackContext(state=None, model=[chunk]))

    assert capsys.readouterr().out.splitlines()[-1] == (
        "[run-identity] token dispatchers pp_stage=0: "
        "chunk0 dispatcher=MoEFlexTokenDispatcher manager=_HybridEPManager moe_layers=1"
    )
