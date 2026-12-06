"""Print the gradient norm of each parameter group at each iteration, as the optimizer receives it.

A run with a numerics change is compared with a twin in the reference posture by the ratio of each parameter group's
gradient norm, and the training log prints only the total norm. This callback reads the gradient where the optimizer
does: in the DDP gradient buffers after the data-parallel reduction, at the entry of ``optimizer.step()``. A read at
the end of the step could see clipped values, because the distributed optimizer's fp32 main gradient can be the buffer
itself and clipping scales it in place.

At train start the callback prints the spec once (its path, interval and each group's pattern). Every ``interval``
iterations it prints each group's norm, the norm of the parameters in no group as ``other``, and the square root of
the sum over all of them beside the optimizer's own total norm, so a log shows that every element counted once.

Switched on by ``ISAMBARD_GRAD_GROUP_NORMS=<spec.yaml>``. A spec holds exactly these keys:
- ``interval``: print every this many iterations (1 prints every iteration)
- ``groups``: an ordered list of ``{name, pattern}`` (``scripts/telemetry/param_groups.py``)

Public names:
- ``NormSpec``, ``load_norm_spec``: read and check a spec
- ``owned_range``: the part of a parameter's buffer range that one rank owns
- ``owned_buffer_ranges``: each parameter's owned part of its buffer on this rank
- ``owned_square_sums``: one rank's sums of squared owned gradient elements by group
- ``GradGroupNormCallback``, ``maybe_build_grad_group_norms``: the training-loop wiring
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from scripts.telemetry.param_groups import ParamGroup, group_index_of, parse_param_groups
from scripts.telemetry.telemetry_specs import read_spec, spec_from_env

from megatron.bridge.training.callbacks import Callback
from megatron.bridge.utils.common_utils import print_rank_0


SPEC_ENV = "ISAMBARD_GRAD_GROUP_NORMS"
SPEC_KEYS = {"interval", "groups"}
GROUP_KEYS = frozenset({"name", "pattern"})
OTHER = "other"


@dataclass(frozen=True)
class NormSpec:
    """A checked spec (see the module docstring) and the file it was read from."""

    path: Path
    interval: int
    groups: tuple[ParamGroup, ...]


def load_norm_spec(path: str | Path) -> NormSpec:
    """Read and check a spec. Unknown or missing keys, an empty group list, a group named ``other`` and a
    non-positive interval raise."""
    raw = read_spec(path, SPEC_KEYS, "gradient group")
    groups = tuple(group for group, _ in parse_param_groups(raw["groups"], f"gradient group spec {path}", GROUP_KEYS))
    if any(group.name == OTHER for group in groups):
        raise ValueError(f"{path}: the group name {OTHER!r} is kept for parameters in no group")
    if int(raw["interval"]) < 1:
        raise ValueError(f"gradient group spec {path} needs a positive interval")
    return NormSpec(path=Path(path).resolve(), interval=int(raw["interval"]), groups=groups)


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


def owned_buffer_ranges(model_chunks: list, tensor_parallel_size: int) -> Iterator[tuple[str, Any, int, int]]:
    """Each parameter's owned part of its gradient buffer on this rank, as ``(name, buffer, low, high)`` with
    ``low < high``, indexing ``buffer.grad_data``. Read after the gradient reduction, the owned parts hold the reduced
    gradient.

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
                    yield names[param], buffer, low, high


def owned_square_sums(model_chunks: list, groups: tuple[ParamGroup, ...], tensor_parallel_size: int) -> torch.Tensor:
    """This rank's sums of squared owned gradient elements (``owned_buffer_ranges``), one per group and a last one for
    ``other``, in float64. One all-reduce of these sums gives each group's global squared norm."""
    sums = torch.zeros(len(groups) + 1, dtype=torch.float64, device=torch.cuda.current_device())
    for name, buffer, low, high in owned_buffer_ranges(model_chunks, tensor_parallel_size):
        index = group_index_of(name, groups)
        slot = len(groups) if index is None else index
        sums[slot] += buffer.grad_data[low:high].double().square().sum()
    return sums


class GradGroupNormCallback(Callback):
    """Read each group's gradient at the entry of ``optimizer.step()`` and print the norms every ``interval``
    iterations, with the square root of their total beside the optimizer's total norm."""

    def __init__(self, spec: NormSpec):
        """Hold the spec; the optimizer is wrapped at train start."""
        self.spec = spec
        self.sums: torch.Tensor | None = None

    def on_train_start(self, ctx) -> None:
        """Print the spec, and wrap the optimizer's step so that the owned sums are read before it copies, clips or
        updates anything."""
        from megatron.core import parallel_state

        groups = "; ".join(f"{group.name}={group.pattern.pattern}" for group in self.spec.groups)
        print_rank_0(f"[grad-group-norms] spec {self.spec.path}: interval {self.spec.interval}, groups {groups}")
        step = ctx.optimizer.step
        model_chunks = ctx.model
        tensor_parallel_size = parallel_state.get_tensor_model_parallel_world_size()

        def step_after_reading_group_sums(*args, **kwargs):
            self.sums = owned_square_sums(model_chunks, self.spec.groups, tensor_parallel_size)
            return step(*args, **kwargs)

        ctx.optimizer.step = step_after_reading_group_sums

    def on_train_step_end(self, ctx) -> None:
        """Reduce the sums over the world and print ``[grad-group-norms]`` on report iterations, numbered as the
        training log numbers them: the loop fires this before it increments its step counter."""
        iteration = ctx.state.train_state.step + 1
        if self.sums is None or iteration % self.spec.interval != 0:
            self.sums = None
            return
        torch.distributed.all_reduce(self.sums)
        norms = self.sums.sqrt().tolist()
        names = [group.name for group in self.spec.groups] + [OTHER]
        counted = math.sqrt(float(self.sums.sum()))
        logged = float(ctx.grad_norm) if ctx.grad_norm is not None else float("nan")
        parts = " ".join(f"{name} {norm:.6g}" for name, norm in zip(names, norms))
        print_rank_0(f"[grad-group-norms] iteration {iteration}: {parts} | counted {counted:.6g} logged {logged:.6g}")
        self.sums = None


def maybe_build_grad_group_norms() -> GradGroupNormCallback | None:
    """The callback when ``ISAMBARD_GRAD_GROUP_NORMS`` names a spec, and None when it is unset or empty."""
    spec = spec_from_env(SPEC_ENV, load_norm_spec)
    return None if spec is None else GradGroupNormCallback(spec)
