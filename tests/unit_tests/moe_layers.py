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
"""A real Megatron-Core MoE layer for unit tests, built as a transformer layer builds its MLP, over the process groups
of Megatron's parallel state (tests/unit_tests/one_rank_nccl_world.py gives a one-rank world)."""

import torch


def real_moe_layer(dispatcher_type: str, backend: str, num_experts: int, topk: int):
    """A BF16 MoE layer of ``num_experts`` experts with top-``topk`` routing and the given token dispatcher, hidden size
    64."""
    from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig

    config = TransformerConfig(
        num_layers=1,
        hidden_size=64,
        ffn_hidden_size=128,
        moe_ffn_hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=num_experts,
        moe_router_topk=topk,
        moe_token_dispatcher_type=dispatcher_type,
        moe_flex_dispatcher_backend=backend,
        moe_grouped_gemm=True,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
    )
    build_moe = get_moe_module_spec(use_te=True, num_experts=num_experts, moe_grouped_gemm=True)
    return build_moe(config=config, pg_collection=ProcessGroupCollection.use_mpu_process_groups(), is_mtp_layer=False)
