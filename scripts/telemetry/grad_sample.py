"""Write a fixed sample of each parameter's gradient, as the optimizer receives it, so that runs can be compared offline.

Two runs that load the same weights and read the same batches should give the same gradient up to rounding. This
callback writes the same sampled positions of each parameter's gradient in every run, read in the DDP gradient buffers
after the data-parallel reduction at the entry of ``optimizer.step()`` (as the gradient group norms read them), and
``scripts/telemetry/grad_sample_report.py`` compares the runs.

The positions do not depend on the parallel layout of a run:
- Each parameter's positions are evenly spaced flat indices of the parameter, chosen from its size and its group's cap
  alone. A group's cap per parameter is ``elements_per_group`` divided by the group's number of distinct parameters,
  counted over the world at train start.
- A parameter is keyed by its global name: the index of a layer within its pipeline stage
  (``decoder.layers.<i>``) is replaced by the layer's global number, so a different pipeline split keeps the key. An
  expert-parallel parameter's key ends in ``@ep<rank>``, because each expert-parallel rank holds other experts under
  the same name.
- Each rank writes only the sampled elements it owns after the reduction (``owned_buffer_ranges``), so the union over
  the data-parallel ranks holds each element once.

Switched on by ``ISAMBARD_GRAD_SAMPLE=<spec.yaml>``. A spec holds exactly these keys:
- ``output_dir``: rank 0 writes ``<run id>/manifest.json``, and every rank writes ``<run id>/positions/rank<r>.pt``
  once and ``<run id>/iter<n>/rank<r>.pt`` on each spec iteration
- ``iterations``: the iterations to sample (1-based)
- ``elements_per_group``: the number of sampled elements each group aims at over the world
- ``groups``: an ordered list of ``{name, pattern}`` (``scripts/telemetry/param_groups.py``). Every parameter must
  fall in a group, so the list ends with a catch-all.

Public names:
- ``SampleSpec``, ``load_sample_spec``: read and check a spec
- ``global_parameter_name``, ``layer_numbers``: the layout-independent key of a parameter
- ``caps_per_parameter``: each group's cap per parameter
- ``GradSampleCallback``, ``maybe_build_grad_sample``: the training-loop wiring
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from scripts.telemetry.grad_elements import OwnedRange, evenly_spaced_indices, owned_buffer_ranges
from scripts.telemetry.param_groups import ParamGroup, parse_param_groups, required_group_index
from scripts.telemetry.telemetry_specs import read_spec, spec_from_env, spec_record, write_json

from megatron.bridge.training.callbacks import Callback
from megatron.bridge.utils.common_utils import print_rank_0


SPEC_ENV = "ISAMBARD_GRAD_SAMPLE"
SPEC_KEYS = {"output_dir", "iterations", "elements_per_group", "groups"}
GROUP_KEYS = frozenset({"name", "pattern"})
LAYER = re.compile(r"(?:^|\.)decoder\.layers\.(\d+)$")


@dataclass(frozen=True)
class SampleSpec:
    """A checked spec (see the module docstring) and the file it was read from."""

    path: Path
    output_dir: Path
    iterations: tuple[int, ...]
    elements_per_group: int
    groups: tuple[ParamGroup, ...]


def load_sample_spec(path: str | Path) -> SampleSpec:
    """Read and check a spec. Unknown or missing keys, an empty group list and non-positive numbers raise."""
    raw = read_spec(path, SPEC_KEYS, "gradient sample")
    groups = tuple(group for group, _ in parse_param_groups(raw["groups"], f"gradient sample spec {path}", GROUP_KEYS))
    if not raw["iterations"] or any(int(n) < 1 for n in [*raw["iterations"], raw["elements_per_group"]]):
        raise ValueError(f"gradient sample spec {path} needs positive iterations and elements per group")
    return SampleSpec(
        path=Path(path).resolve(),
        output_dir=Path(raw["output_dir"]),
        iterations=tuple(sorted(int(i) for i in raw["iterations"])),
        elements_per_group=int(raw["elements_per_group"]),
        groups=groups,
    )


def layer_numbers(chunk: torch.nn.Module) -> dict[str, int]:
    """Each layer module's name (``...decoder.layers.<i>``) mapped to its global 0-based layer index, read from the
    module's ``layer_number`` (1-based over the whole model). Raises for a layer module without one, whose parameters
    would otherwise keep a stage-local key."""
    found = {}
    for name, module in chunk.named_modules():
        if not LAYER.search(name):
            continue
        if not hasattr(module, "layer_number"):
            raise ValueError(f"{name} has no layer_number, so its parameters have no layout-independent key")
        found[name] = int(module.layer_number) - 1
    return found


def global_parameter_name(name: str, layers: dict[str, int]) -> str:
    """``name`` with its stage-local layer index replaced by the global one from ``layers`` (``layer_numbers``). A
    parameter outside any numbered layer keeps its name."""
    for layer_name, index in layers.items():
        prefix = layer_name + "."
        if name.startswith(prefix):
            return f"{layer_name.rsplit('.', 1)[0]}.{index}.{name[len(prefix) :]}"
    return name


def caps_per_parameter(counts: list[int], elements_per_group: int) -> list[int]:
    """Each group's cap per parameter: ``elements_per_group`` over the group's parameter count, rounded up (0 for a
    group with no parameter)."""
    return [math.ceil(elements_per_group / count) if count else 0 for count in counts]


class GradSampleCallback(Callback):
    """Write the sampled positions once at train start and the sampled gradient values on each spec iteration."""

    def __init__(self, spec: SampleSpec, run_id: str):
        """Hold the spec and the run id that names the output folder; the plan is built at train start."""
        self.spec = spec
        self.run_id = run_id
        self.run_dir = spec.output_dir / run_id
        self.plan: list[tuple[str, Any, torch.Tensor]] = []
        self.iteration: int | None = None

    def on_train_start(self, ctx) -> None:
        """Choose and write this rank's sampled positions and the manifest, then wrap the optimizer's step so that the
        values are read before it changes anything."""
        from megatron.core import parallel_state

        owned = self._owned_parameters(ctx.model, parallel_state)
        counts = self._parameter_counts(ctx.model)
        caps = caps_per_parameter(counts, self.spec.elements_per_group)
        positions = self._choose_positions(owned, caps)
        self._write_positions_and_manifest(positions, counts, caps, parallel_state)
        self._wrap_step(ctx.optimizer)

    def _owned_parameters(self, model_chunks: list, parallel_state) -> list[tuple[str, int, OwnedRange]]:
        """Each owned part of this rank's buffers with its parameter's global key and group index."""
        tensor_parallel_size = parallel_state.get_tensor_model_parallel_world_size()
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        owned = []
        for chunk in model_chunks:
            layers = layer_numbers(chunk)
            for part in owned_buffer_ranges([chunk], tensor_parallel_size):
                index = required_group_index(part.name, self.spec.groups, str(self.spec.path))
                key = global_parameter_name(part.name, layers) + (f"@ep{ep_rank}" if part.expert_parallel else "")
                owned.append((key, index, part))
        return owned

    def _parameter_counts(self, model_chunks: list) -> list[int]:
        """Each group's number of distinct parameters over the world: each parameter is counted on the first rank of
        its buffer's data-parallel group, so a replicated parameter counts once and each expert-parallel rank's experts
        count once."""
        counts = torch.zeros(len(self.spec.groups), dtype=torch.int64, device=torch.cuda.current_device())
        for chunk in model_chunks:
            names = {param: name for name, param in chunk.named_parameters()}
            for buffer in [*chunk.buffers, *chunk.expert_parallel_buffers]:
                if buffer.data_parallel_group.rank() != 0:
                    continue
                for param in buffer.param_index_map:
                    counts[required_group_index(names[param], self.spec.groups, str(self.spec.path))] += 1
        torch.distributed.all_reduce(counts)
        return counts.tolist()

    def _choose_positions(self, owned: list[tuple[str, int, OwnedRange]], caps: list[int]) -> dict[str, torch.Tensor]:
        """Each parameter's sampled positions that this rank owns, and the read plan of their buffer indices."""
        positions = {}
        for key, index, part in owned:
            chosen = evenly_spaced_indices(0, part.end - part.start, caps[index], "cpu")
            kept = chosen[(chosen >= part.low - part.start) & (chosen < part.high - part.start)]
            if kept.numel():
                positions[key] = kept
                self.plan.append((key, part.buffer, (kept + part.start).to(part.buffer.grad_data.device)))
        return positions

    def _write_positions_and_manifest(
        self, positions: dict, counts: list[int], caps: list[int], parallel_state
    ) -> None:
        rank = torch.distributed.get_rank()
        (self.run_dir / "positions").mkdir(parents=True, exist_ok=True)
        torch.save(positions, self.run_dir / "positions" / f"rank{rank:05d}.pt")
        names = [group.name for group in self.spec.groups]
        if rank == 0:
            manifest = {
                "run_id": self.run_id,
                "spec": spec_record(self.spec),
                "group_parameter_counts": dict(zip(names, counts)),
                "caps_per_parameter": dict(zip(names, caps)),
                "world_size": torch.distributed.get_world_size(),
                "pipeline_parallel_size": parallel_state.get_pipeline_model_parallel_world_size(),
                "expert_parallel_size": parallel_state.get_expert_model_parallel_world_size(),
                "data_parallel_size": parallel_state.get_data_parallel_world_size(),
            }
            write_json(self.run_dir / "manifest.json", manifest)
        print_rank_0(
            f"[grad-sample] spec {self.spec.path}: iterations {list(self.spec.iterations)}, caps per parameter "
            f"{dict(zip(names, caps))}, output {self.run_dir}"
        )

    def _wrap_step(self, optimizer) -> None:
        step = optimizer.step

        def step_after_sampling(*args, **kwargs):
            if self.iteration is not None:
                self._write(self.iteration)
            return step(*args, **kwargs)

        optimizer.step = step_after_sampling

    def on_train_step_start(self, ctx) -> None:
        """Arm the sample when the iteration about to run (the step counter plus one) is in the spec."""
        iteration = ctx.state.train_state.step + 1
        self.iteration = iteration if iteration in self.spec.iterations else None

    def on_train_step_end(self, ctx) -> None:
        """Disarm after the step."""
        self.iteration = None

    def _write(self, iteration: int) -> None:
        values = {key: buffer.grad_data.index_select(0, index).float().cpu() for key, buffer, index in self.plan}
        folder = self.run_dir / f"iter{iteration}"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(values, folder / f"rank{torch.distributed.get_rank():05d}.pt")
        print_rank_0(f"[grad-sample] iteration {iteration}: sample written to {folder}")


def maybe_build_grad_sample(run_id: str) -> GradSampleCallback | None:
    """The callback when ``ISAMBARD_GRAD_SAMPLE`` names a spec, and None when it is unset or empty."""
    spec = spec_from_env(SPEC_ENV, load_sample_spec)
    return None if spec is None else GradSampleCallback(spec, run_id)
