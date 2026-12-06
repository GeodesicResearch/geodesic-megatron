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

"""A small model that holds each way a gradient reaches a Megatron-Core DDP buffer, and its DDP wrapper, for the GPU
tests of the gradient telemetry (scripts/telemetry/grad_accumulation_probe.py and grad_group_norms.py)."""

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


def ddp_model(
    module: torch.nn.Module,
    grad_reduce_in_fp32: bool,
    overlap_grad_reduce: bool = False,
    use_distributed_optimizer: bool = False,
):
    """``module`` wrapped in Megatron-Core's DDP with the given buffer options."""
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer import TransformerConfig

    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=grad_reduce_in_fp32,
        overlap_grad_reduce=overlap_grad_reduce,
        use_distributed_optimizer=use_distributed_optimizer,
    )
    config = TransformerConfig(num_attention_heads=1, num_layers=1, context_parallel_size=1)
    return DistributedDataParallel(config, ddp_config=ddp_config, module=module)
