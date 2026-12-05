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

"""Recompute lists by pipeline stage over two stages (torchrun worker, 2 GPUs).

Run by ``test_recompute_by_pipeline_stage.py``. The small Nemotron-H ``ME|*E`` has a MoE layer on each stage. The
provider recomputes the whole MoE layer and the shared experts on the first stage and only the experts' activation on
the second. Each rank builds its stage and reports its recompute_modules and the recompute flags of its MoE layer;
rank 0 prints one ``REPORT_TAG`` line with the reports of both stages.
"""

import json
import os

import torch
import torch.distributed as dist

from tests.unit_tests.small_nemotron_h import small_nemotron_h_provider


REPORT_TAG = "recompute-by-stage-report "
LISTS = [["moe", "shared_experts"], ["moe_act"]]


def _stage_report() -> dict:
    """This rank's pipeline stage, its recompute_modules and the recompute flags of its one MoE layer."""
    from megatron.core import parallel_state
    from megatron.core.transformer.moe.moe_layer import MoELayer

    provider = small_nemotron_h_provider(
        "ME|*E",
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        pipeline_model_parallel_size=2,
        recompute_granularity="selective",
        recompute_modules=["moe", "shared_experts"],
        recompute_modules_per_pipeline_stage=LISTS,
    )
    model = provider.provide_distributed_model(wrap_with_ddp=False)
    moe_layers = [module for module in model[0].modules() if isinstance(module, MoELayer)]
    assert len(moe_layers) == 1, f"expected one MoE layer per stage, found {len(moe_layers)}"
    layer = moe_layers[0]
    return {
        "stage": parallel_state.get_pipeline_model_parallel_rank(),
        "recompute_modules": list(provider.recompute_modules),
        "moe_layer_recompute": layer.moe_layer_recompute,
        "shared_experts_recompute": layer.shared_experts_recompute,
        "experts_activation_recompute": layer.experts.activation_recompute,
    }


def main() -> None:
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl")
    parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2)
    model_parallel_cuda_manual_seed(1234)
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, _stage_report())
    if dist.get_rank() == 0:
        print(REPORT_TAG + json.dumps(sorted(reports, key=lambda report: report["stage"])), flush=True)
    dist.barrier()
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
