"""Lines that describe each pipeline stage, gathered from the stage's first rank and printed on rank 0: the run-identity
lines printed once at train start, and any report that a callback prints the same way.

Public names:
- ``print_stage_lines``: gathers one line per pipeline stage, from its first rank, and prints them on rank 0
- ``StageRecordCallback``: gathers one line per pipeline stage from a describe function and prints them on rank 0
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from megatron.bridge.training.callbacks import Callback
from megatron.bridge.utils.common_utils import print_rank_0


def print_stage_lines(prefix: str, line: str) -> None:
    """Print ``<prefix> pp_stage=<s>: <line>`` on rank 0 for every pipeline stage, in stage order.

    Every rank calls it with its own line, and each stage's line is the one of its first rank: the rank whose
    data-parallel, context-parallel, tensor-parallel and expert-parallel ranks are all 0. A collective over the world,
    so every rank must call it.
    """
    from megatron.core import parallel_state

    first_rank_of_stage = (
        parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0
        and parallel_state.get_tensor_model_parallel_rank() == 0
        and parallel_state.get_expert_model_parallel_rank() == 0
    )
    entry = (parallel_state.get_pipeline_model_parallel_rank(), line) if first_rank_of_stage else None
    entries = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(entries, entry)
    for stage, stage_line in sorted(entry for entry in entries if entry is not None):
        print_rank_0(f"{prefix} pp_stage={stage}: {stage_line}")


class StageRecordCallback(Callback):
    """Print ``[run-identity] <label> pp_stage=<s>: <line>`` once for every pipeline stage, at train start.

    ``describe`` takes a rank's model chunks and returns the line. Each stage's line comes from its first rank (see
    ``print_stage_lines``). An error propagates, because each line is the run's only record of what it describes.
    """

    def __init__(self, label: str, describe: Callable[[list], str]) -> None:
        self.label = label
        self.describe = describe

    def on_train_start(self, ctx) -> None:
        """Gather each stage's line from its first rank and print them on rank 0, in stage order."""
        print_stage_lines(f"[run-identity] {self.label}", self.describe(ctx.model))
