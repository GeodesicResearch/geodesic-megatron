"""Run-identity lines that describe each pipeline stage's model chunks, printed once at train start.

Public names:
- ``StageRecordCallback``: gathers one line per pipeline stage from a describe function and prints them on rank 0
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from megatron.bridge.training.callbacks import Callback
from megatron.bridge.utils.common_utils import print_rank_0


class StageRecordCallback(Callback):
    """Print ``[run-identity] <label> pp_stage=<s>: <line>`` once for every pipeline stage, at train start.

    ``describe`` takes a rank's model chunks and returns the line. Each stage's line comes from its first rank, the one
    whose data-parallel, context-parallel, tensor-parallel and expert-parallel ranks are all 0, and is gathered to
    rank 0, which prints the lines in stage order. An error propagates, because each line is the run's only record of
    what it describes.
    """

    def __init__(self, label: str, describe: Callable[[list], str]) -> None:
        self.label = label
        self.describe = describe

    def on_train_start(self, ctx) -> None:
        """Gather each stage's line from its first rank and print them on rank 0, in stage order."""
        from megatron.core import parallel_state

        first_rank_of_stage = (
            parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0
            and parallel_state.get_tensor_model_parallel_rank() == 0
            and parallel_state.get_expert_model_parallel_rank() == 0
        )
        line = None
        if first_rank_of_stage:
            line = (parallel_state.get_pipeline_model_parallel_rank(), self.describe(ctx.model))
        lines = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(lines, line)
        for stage, description in sorted(entry for entry in lines if entry is not None):
            print_rank_0(f"[run-identity] {self.label} pp_stage={stage}: {description}")
