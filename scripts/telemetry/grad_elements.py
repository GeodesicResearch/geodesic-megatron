"""Which gradient elements a rank reads: the owned parts of the DDP gradient buffers, and evenly spaced indices.

After the data-parallel reduction, each element of each gradient buffer holds its reduced value on exactly one rank of
the world: under the distributed optimizer a rank owns its shard of each bucket over the buffer's data-parallel group,
and without it the group's first rank owns the whole buffer. The gradient telemetry reads only owned elements, so a sum
over the world counts each element once.

Public names:
- ``owned_range``: the part of a parameter's buffer range that one rank owns
- ``OwnedRange``, ``owned_buffer_ranges``: each parameter's owned part of its buffer on this rank
- ``evenly_spaced_indices``: about a given number of evenly spaced indices of a range, both ends included
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple

import torch


def evenly_spaced_indices(start: int, stop: int, count: int, device: torch.device | str) -> torch.Tensor:
    """About ``count`` evenly spaced int64 indices of ``[start, stop)``, both ends included (all of them when ``count``
    reaches the range's length). Computed in float64, so the indices of a tensor of billions of elements stay exact."""
    steps = min(stop - start, count)
    return torch.linspace(start, stop - 1, steps=steps, dtype=torch.float64, device=device).round().long().unique()


def owned_range(
    start: int, end: int, bucket_offset: int, bucket_numel: int, shard_count: int, shard_rank: int
) -> tuple[int, int]:
    """The part ``[low, high)`` of the buffer range ``[start, end)`` that falls in shard ``shard_rank`` of the bucket at
    ``bucket_offset`` with ``bucket_numel`` elements, split into ``shard_count`` equal shards. Empty when
    ``low >= high``."""
    shard = bucket_numel // shard_count
    low = max(start, bucket_offset + shard_rank * shard)
    high = min(end, bucket_offset + (shard_rank + 1) * shard)
    return low, high


class OwnedRange(NamedTuple):
    """One parameter's owned part of its gradient buffer: ``buffer.grad_data[low:high]``, with ``low < high``. The
    parameter itself fills ``buffer.grad_data[start:end]``, and ``expert_parallel`` marks a buffer of expert-parallel
    parameters."""

    name: str
    buffer: Any
    start: int
    end: int
    low: int
    high: int
    expert_parallel: bool


def owned_buffer_ranges(model_chunks: list, tensor_parallel_size: int) -> Iterator[OwnedRange]:
    """Each parameter's owned part of its gradient buffer on this rank (``OwnedRange``). Read after the gradient
    reduction, the owned parts hold the reduced gradient.

    Each element of each buffer is owned by exactly one rank of the world. Under the distributed optimizer a rank owns
    its shard of each bucket over the buffer's data-parallel group; without it the group's first rank owns the whole
    buffer. Each pipeline stage and each expert-parallel rank holds its own parameters.

    Raises at a tensor-parallel size above 1, where a parameter that is not split would count once per
    tensor-parallel rank, and when a buffer runs more than one distributed-optimizer instance, where the shards are
    repeated across instances.
    """
    if tensor_parallel_size != 1:
        raise ValueError(
            f"owned gradient elements are counted once only at tensor-parallel size 1, not {tensor_parallel_size}"
        )
    for chunk in model_chunks:
        names = {param: name for name, param in chunk.named_parameters()}
        expert_buffers = {id(buffer) for buffer in chunk.expert_parallel_buffers}
        for buffer in [*chunk.buffers, *chunk.expert_parallel_buffers]:
            config = buffer.ddp_config
            if config.num_distributed_optimizer_instances != 1:
                raise ValueError("owned gradient elements need one distributed-optimizer instance")
            group_size = buffer.data_parallel_world_size
            group_rank = buffer.data_parallel_group.rank()
            for param, (start, end, bucket_id) in buffer.param_index_map.items():
                bucket = buffer.buckets[bucket_id]
                if config.use_distributed_optimizer:
                    low, high = owned_range(
                        start, end, bucket.offset, bucket.grad_data.numel(), group_size, group_rank
                    )
                elif group_rank == 0:
                    low, high = start, end
                else:
                    continue
                if low < high:
                    yield OwnedRange(names[param], buffer, start, end, low, high, id(buffer) in expert_buffers)
