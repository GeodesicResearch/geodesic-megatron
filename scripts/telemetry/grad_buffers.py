"""Record of the gradient buffers that a run accumulates and reduces into.

Megatron-Core's DDP makes one gradient buffer per parameter dtype for the dense parameters and one for the
expert-parallel parameters. Each buffer's dtype is fp32 when ``grad_reduce_in_fp32`` is set and the parameter dtype
otherwise, and the data-parallel reduce-scatter runs on the buffer in that dtype. A parameter that matches
``param_name_patterns_for_fp32_local_accumulation`` accumulates in a separate fp32 ``main_grad`` and is copied into
the buffer only for the reduction. The run-identity line that this module prints shows all of this for each pipeline
stage, so a log shows in which dtype each parameter's gradient was accumulated and summed.

Public names:
- ``describe_grad_buffers``: the line for one rank's DDP-wrapped model chunks
- ``GradBufferRecordCallback``: prints each stage's line at train start
"""

from __future__ import annotations

from collections import Counter

import torch

from megatron.bridge.training.callbacks import Callback
from megatron.bridge.utils.common_utils import print_rank_0


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def describe_grad_buffers(model_chunks: list) -> str:
    """Describe the gradient buffers of a rank's DDP-wrapped model chunks in one line.

    For each chunk and buffer kind (dense, expert), the parameters are counted by their parameter dtype, their
    buffer's gradient dtype and their ``main_grad`` dtype, with the buffer elements of each such class. The DDP
    options that change the reduction's precision follow.
    """
    parts = []
    for chunk_index, chunk in enumerate(model_chunks):
        for kind, buffers in (("dense", chunk.buffers), ("expert", chunk.expert_parallel_buffers)):
            params: Counter = Counter()
            elements: Counter = Counter()
            for buffer in buffers:
                for param in buffer.params:
                    key = (
                        _dtype_name(buffer.param_dtype),
                        _dtype_name(buffer.grad_dtype),
                        _dtype_name(param.main_grad.dtype),
                    )
                    params[key] += 1
                    elements[key] += param.numel()
            for key in sorted(params):
                param_dtype, buffer_dtype, main_grad_dtype = key
                parts.append(
                    f"chunk{chunk_index} {kind} param={param_dtype} buffer={buffer_dtype} "
                    f"main_grad={main_grad_dtype} params={params[key]} elements={elements[key]}"
                )
    ddp_config = model_chunks[0].ddp_config
    parts.append(
        f"grad_reduce_in_fp32={ddp_config.grad_reduce_in_fp32} "
        f"reduce_scatter_with_fp32_accumulation={ddp_config.reduce_scatter_with_fp32_accumulation} "
        f"fp32_local_accumulation={list(ddp_config.param_name_patterns_for_fp32_local_accumulation)}"
    )
    return "; ".join(parts)


class GradBufferRecordCallback(Callback):
    """Print each pipeline stage's gradient buffers once, at train start, as one line per stage on rank 0.

    Registered on every run by pipeline_training_run.py. Each stage's line comes from its first rank, the one whose
    data-parallel, context-parallel, tensor-parallel and expert-parallel ranks are all 0, and is gathered to rank 0.
    An error propagates, because the line is the only record of the precision in which the run accumulated and
    reduced its gradients.
    """

    def on_train_start(self, ctx) -> None:
        """Print ``[run-identity] grad buffers pp_stage=<s>: ...`` for every stage, in stage order."""
        from megatron.core import parallel_state

        first_rank_of_stage = (
            parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0
            and parallel_state.get_tensor_model_parallel_rank() == 0
            and parallel_state.get_expert_model_parallel_rank() == 0
        )
        line = None
        if first_rank_of_stage:
            stage = parallel_state.get_pipeline_model_parallel_rank()
            line = (stage, describe_grad_buffers(ctx.model))
        lines = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(lines, line)
        for stage, description in sorted(entry for entry in lines if entry is not None):
            print_rank_0(f"[run-identity] grad buffers pp_stage={stage}: {description}")
