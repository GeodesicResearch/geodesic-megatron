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

"""Small models for the GPU tests of the gradient telemetry (scripts/telemetry/), and their DDP wrapper: one that holds
each way a gradient reaches a Megatron-Core DDP buffer, and one whose output passes through a real top-k router with
expert bias."""

import torch


class GradientPathsModel(torch.nn.Module):
    """Each way a gradient reaches a DDP buffer: a Transformer Engine linear and a Megatron-Core linear with fused
    weight-gradient accumulation, a norm and a plain linear whose gradients DDP's hook adds, and an fp32 scale."""

    def __init__(self):
        import transformer_engine.pytorch as te
        from megatron.core.model_parallel_config import ModelParallelConfig
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear

        super().__init__()
        self.fused = te.Linear(64, 96, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=True)
        self.norm = torch.nn.LayerNorm(96, dtype=torch.bfloat16)
        megatron_config = ModelParallelConfig(params_dtype=torch.bfloat16, gradient_accumulation_fusion=True)
        self.megatron = ColumnParallelLinear(
            96, 80, config=megatron_config, init_method=torch.nn.init.xavier_normal_, bias=False, gather_output=True
        )
        self.plain = torch.nn.Linear(80, 48, dtype=torch.bfloat16)
        self.scale = torch.nn.Parameter(torch.ones(48, dtype=torch.float32))

    def forward(self, x):
        hidden, _ = self.megatron(self.norm(self.fused(x)))
        return self.plain(hidden) * self.scale


def router_config(bias_update_rate: float):
    """The Transformer config of ``RoutedModel``: 8 experts, top-2 sigmoid routing with expert bias that moves by
    ``bias_update_rate`` per step, and no auxiliary loss."""
    from megatron.core.transformer import TransformerConfig

    return TransformerConfig(
        num_layers=1,
        hidden_size=64,
        num_attention_heads=1,
        context_parallel_size=1,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_bias_update_rate=bias_update_rate,
        moe_router_load_balancing_type="none",
        params_dtype=torch.bfloat16,
        bf16=True,
    )


class RoutedModel(torch.nn.Module):
    """A linear layer that feeds a real Megatron-Core top-k router with expert bias, whose routed probabilities are the
    output, so that the routing decision, and with it the expert bias, changes the gradient."""

    def __init__(self, config):
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.transformer.moe.router import TopKRouter

        super().__init__()
        self.linear = torch.nn.Linear(config.hidden_size, config.hidden_size, dtype=torch.bfloat16)
        self.router = TopKRouter(config, pg_collection=ProcessGroupCollection.use_mpu_process_groups())
        self.router.set_layer_number(1)

    def forward(self, x):
        probs, _ = self.router(self.linear(x))
        return probs


def ddp_model(
    module: torch.nn.Module,
    grad_reduce_in_fp32: bool,
    overlap_grad_reduce: bool = False,
    use_distributed_optimizer: bool = False,
    config=None,
):
    """``module`` wrapped in Megatron-Core's DDP with the given buffer options. ``config`` is the Transformer config
    that the schedules and ``finalize_model_grads`` read from the wrapper (a one-layer config without MoE when None)."""
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer import TransformerConfig

    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=grad_reduce_in_fp32,
        overlap_grad_reduce=overlap_grad_reduce,
        use_distributed_optimizer=use_distributed_optimizer,
    )
    if config is None:
        config = TransformerConfig(num_attention_heads=1, num_layers=1, context_parallel_size=1)
    return DistributedDataParallel(config, ddp_config=ddp_config, module=module)
