"""Measure what accumulating and reducing gradients in BF16 would do to a run's gradient, inside the fp32 run.

A run with ``grad_reduce_in_fp32=True`` adds each micro-batch's gradient into an fp32 buffer. The probe follows a slice
of chosen parameters and keeps a BF16 shadow that receives the same increments the way a BF16 buffer would. The run's
own buffers are only read, so the probed run is the fp32 run, and the comparison is free of run-to-run noise.

Switched on by ``ISAMBARD_GRAD_PROBE_SPEC=<spec.yaml>``. A spec holds exactly these keys:
- ``output_dir``: where rank 0 writes ``<run id>_iter<n>.json``
- ``iterations``: the iterations to probe (1-based)
- ``read_counts``: the micro-batch counts after which the shadow is read
- ``max_bytes_per_rank``: the probe's memory budget on any rank
- ``groups``: an ordered list of ``{name, pattern, elements}``. A parameter joins the first group whose regular
  expression occurs in its name, and the group follows about ``elements`` elements of it. Parameters in no group are
  not probed.

Each reading gives the relative L2 error, the projection dot(x, ref) / dot(ref, ref), the norm ratio and the cosine of
a candidate gradient against the fp32 one, per group, summed over the probed elements of every rank. Each group also
gets the noise ratio n = |g_odd - g_even| / |g_odd + g_even| of its fp32 gradient after the last micro-batch, from the
sums of the odd- and even-numbered micro-batches: the yardstick of the gradient's own sampling noise that a rounding
error is small or large against. It is read on each replica and on the sums over the replicas.

Public names:
- ``load_probe_spec``, ``ProbeSpec``, ``GroupSpec``, ``spec_record``: read, check and record a spec
- ``GradAccumulationProbe``: the probe over one rank's DDP-wrapped model chunks
- ``GradAccumulationProbeCallback``, ``maybe_build_grad_accumulation_probe``: the training-loop wiring
- ``group_index_of``, ``evenly_spaced_rows``, ``comparison_sums``, ``readings_from_sums``, ``noise_sums``,
  ``noise_ratio_from_sums``: the pieces they share
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from megatron.bridge.training.callbacks import Callback
from megatron.bridge.utils.common_utils import print_rank_0


SPEC_ENV = "ISAMBARD_GRAD_PROBE_SPEC"
SPEC_KEYS = {"output_dir", "iterations", "read_counts", "max_bytes_per_rank", "groups"}
GROUP_KEYS = {"name", "pattern", "elements"}
# The probe keeps an fp32 copy of the previous buffer slice, a BF16 shadow and an fp32 sum of the odd-numbered
# micro-batches for each probed element.
BYTES_PER_PROBED_ELEMENT = 10
# Sums over the data-parallel replicas, each against the fp32 sum of the fp32 buffers: the BF16 shadows summed in BF16
# or summed in fp32 and rounded once (Megatron-Core's reduce_scatter_with_fp32_accumulation), and the same two for the
# fp32 buffers rounded once to BF16 (param_name_patterns_for_fp32_local_accumulation).
REPLICA_READINGS = (
    "replica_bf16",
    "replica_fp32_accumulation",
    "replica_fp32_local_and_bf16",
    "replica_fp32_local_and_fp32_accumulation",
)


@dataclass(frozen=True)
class GroupSpec:
    """One parameter group: its name, the pattern that selects its parameters, and the elements followed in each."""

    name: str
    pattern: re.Pattern
    elements: int


@dataclass(frozen=True)
class ProbeSpec:
    """A checked spec (see the module docstring) and the file it was read from."""

    path: Path
    output_dir: Path
    iterations: tuple[int, ...]
    read_counts: tuple[int, ...]
    max_bytes_per_rank: int
    groups: tuple[GroupSpec, ...]


def load_probe_spec(path: str | Path) -> ProbeSpec:
    """Read and check a probe spec. Unknown or missing keys, an empty group list and non-positive numbers raise."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or set(raw) != SPEC_KEYS:
        raise ValueError(f"probe spec {path} must hold exactly the keys {sorted(SPEC_KEYS)}")
    groups = []
    for entry in raw["groups"]:
        if not isinstance(entry, dict) or set(entry) != GROUP_KEYS:
            raise ValueError(f"each group of {path} must hold exactly the keys {sorted(GROUP_KEYS)}: {entry}")
        if int(entry["elements"]) < 1:
            raise ValueError(f"group {entry['name']} of {path} must follow at least one element")
        groups.append(GroupSpec(str(entry["name"]), re.compile(entry["pattern"]), int(entry["elements"])))
    if not groups:
        raise ValueError(f"probe spec {path} names no group")
    numbers = [*raw["iterations"], *raw["read_counts"], raw["max_bytes_per_rank"]]
    if not raw["iterations"] or not raw["read_counts"] or any(int(n) < 1 for n in numbers):
        raise ValueError(f"probe spec {path} needs positive iterations, read counts and byte budget")
    return ProbeSpec(
        path=Path(path).resolve(),
        output_dir=Path(raw["output_dir"]),
        iterations=tuple(sorted(int(i) for i in raw["iterations"])),
        read_counts=tuple(sorted(int(c) for c in raw["read_counts"])),
        max_bytes_per_rank=int(raw["max_bytes_per_rank"]),
        groups=tuple(groups),
    )


def spec_record(spec: ProbeSpec) -> dict:
    """The spec as JSON-ready data, written into every result so that a result names everything it measured."""
    return {
        "path": str(spec.path),
        "output_dir": str(spec.output_dir),
        "iterations": list(spec.iterations),
        "read_counts": list(spec.read_counts),
        "max_bytes_per_rank": spec.max_bytes_per_rank,
        "groups": [
            {"name": group.name, "pattern": group.pattern.pattern, "elements": group.elements} for group in spec.groups
        ],
    }


def group_index_of(name: str, groups: tuple[GroupSpec, ...]) -> int | None:
    """Index of the first group whose pattern occurs in the parameter name, or None if none does."""
    for index, group in enumerate(groups):
        if group.pattern.search(name):
            return index
    return None


def evenly_spaced_rows(shape: torch.Size, elements: int, device: torch.device) -> torch.Tensor:
    """Indices of the rows along dimension 0 of a tensor of ``shape`` that hold about ``elements`` elements: as many
    whole rows as fit (at least one, at most all), spread evenly over the dimension with both ends included."""
    row_elements = shape[1:].numel()
    count = min(shape[0], max(1, elements // row_elements))
    return torch.linspace(0, shape[0] - 1, steps=count, device=device).round().long().unique()


def comparison_sums(candidate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """The four float64 sums that every reading is made from: dot(c, r), dot(r, r), dot(c, c) and dot(c-r, c-r)."""
    c = candidate.float()
    r = reference.float()
    error = c - r
    return torch.stack(
        [
            (c * r).sum(dtype=torch.float64),
            (r * r).sum(dtype=torch.float64),
            (c * c).sum(dtype=torch.float64),
            (error * error).sum(dtype=torch.float64),
        ]
    )


def readings_from_sums(sums: torch.Tensor | list[float]) -> dict[str, float]:
    """Relative L2 error, projection, norm ratio and cosine of a candidate against its reference, from their sums."""
    cr, rr, cc, ee = (float(s) for s in sums)
    if rr == 0.0:
        raise ValueError("the reference gradient of a group is zero, so no reading can be made")
    return {
        "rel_l2_error": (ee / rr) ** 0.5,
        "projection": cr / rr,
        "norm_ratio": (cc / rr) ** 0.5,
        "cosine": cr / (cc * rr) ** 0.5,
    }


def noise_sums(odd: torch.Tensor, full: torch.Tensor) -> torch.Tensor:
    """The two float64 sums of the noise ratio: |g_odd - g_even|^2 and |g_odd + g_even|^2, where g_even = full - odd."""
    difference = 2 * odd.double() - full.double()
    return torch.stack([(difference * difference).sum(), (full.double() * full.double()).sum()])


def noise_ratio_from_sums(sums: torch.Tensor | list[float]) -> float:
    """n = |g_odd - g_even| / |g_odd + g_even| from the two sums of ``noise_sums``."""
    difference, full = (float(s) for s in sums)
    if full == 0.0:
        raise ValueError("the gradient of a group is zero, so it has no noise ratio")
    return (difference / full) ** 0.5


class _ProbedSlice:
    """The followed rows of one parameter: the fp32 buffer slice after the previous micro-batch, the BF16 shadow and
    the fp32 sum of the odd-numbered micro-batches."""

    def __init__(
        self, name: str, param: torch.nn.Parameter, group_index: int, rows: torch.Tensor, expert_parallel: bool
    ):
        self.name = name
        self.param = param
        self.group_index = group_index
        self.rows = rows
        self.expert_parallel = expert_parallel
        shape = (rows.numel(), *param.shape[1:])
        self.previous = torch.zeros(shape, dtype=torch.float32, device=param.device)
        self.shadow = torch.zeros(shape, dtype=torch.bfloat16, device=param.device)
        self.odd = torch.zeros(shape, dtype=torch.float32, device=param.device)
        self.count = 0

    def reset(self) -> None:
        self.previous.zero_()
        self.shadow.zero_()
        self.odd.zero_()
        self.count = 0


@dataclass
class _Totals:
    """The float64 sums of one probed iteration, per group (g), read count (c) and replica reading (r)."""

    after_counts: torch.Tensor  # [g, c, 4] the shadow against the fp32 buffer after each read count
    fp32_local: torch.Tensor  # [g, 4] the final fp32 buffer rounded once to BF16 against itself
    replicas: torch.Tensor  # [g, r, 4] see REPLICA_READINGS
    elements: torch.Tensor  # [g] probed elements
    parameters: torch.Tensor  # [g, 2] parameters probed, and fp32 parameters not probed
    noise: torch.Tensor  # [g, 2] noise_sums of each replica's final fp32 buffer slices
    noise_replicas: torch.Tensor  # [g, 2] noise_sums of the slices summed over the data-parallel replicas
    unexpected_counts: torch.Tensor  # [1] probed parameters whose micro-batch count was not the expected one
    # [g, 2] largest and negated smallest row norm of the final fp32 buffer slices. A routed expert that few tokens
    # reach has a small gradient, so the spread shows that the slice holds both kinds. The smallest is kept negated
    # so that one MAX reduction serves both.
    row_norm_extremes: torch.Tensor

    def reduce_over_ranks(self) -> None:
        for tensor in (
            self.after_counts,
            self.fp32_local,
            self.replicas,
            self.elements,
            self.parameters,
            self.noise,
            self.noise_replicas,
        ):
            torch.distributed.all_reduce(tensor)
        torch.distributed.all_reduce(self.unexpected_counts)
        torch.distributed.all_reduce(self.row_norm_extremes, op=torch.distributed.ReduceOp.MAX)


class GradAccumulationProbe:
    """Follow the spec's slices of a rank's DDP-wrapped model chunks through the micro-batches of an iteration.

    After each micro-batch, the change of a slice's fp32 buffer (the increment) is rounded to BF16 and added to the
    BF16 shadow. Every writer of a BF16 buffer adds the same way: Transformer Engine's fused weight-gradient
    accumulation and Megatron-Core's ``wgrad_gemm_accum_fp16`` round the gradient to BF16 and then add it (the docstring
    of Megatron-Core's ``accumulate_wgrad_into_main_grad`` describes one rounding, and the unit test pins two), and
    DDP's hook adds ``param.grad``, which a BF16 parameter holds in BF16. An fp32 parameter keeps an fp32 buffer under
    BF16 gradients, because the buffer dtype follows the parameter dtype, so it is counted and not probed.
    """

    def __init__(self, spec: ProbeSpec, model_chunks: list):
        """Pick the probed slices, check the posture and the byte budget, and hook each parameter's gradient
        accumulation. The posture checks: ``overlap_grad_reduce`` must be off, because the reduce-scatter of the last
        micro-batch would run while the probe reads the buffer, and every probed ``main_grad`` must be fp32. The hooks
        run after DDP's own, which adds a hook-path gradient into ``main_grad``, because a node runs its hooks in the
        order they were registered."""
        self.spec = spec
        self.count_index = {count: i for i, count in enumerate(spec.read_counts)}
        self.slices: list[_ProbedSlice] = []
        self.fp32_parameters = [0] * len(spec.groups)
        self._grad_accumulators = []
        for chunk in model_chunks:
            if chunk.ddp_config.overlap_grad_reduce:
                raise ValueError("the gradient probe needs overlap_grad_reduce off")
            expert_parallel = {id(param) for buffer in chunk.expert_parallel_buffers for param in buffer.params}
            for name, param in chunk.named_parameters():
                group_index = group_index_of(name, spec.groups)
                if group_index is None or not param.requires_grad:
                    continue
                if param.main_grad.dtype != torch.float32:
                    raise ValueError(
                        f"the gradient probe needs fp32 main_grad, and {name} has {param.main_grad.dtype}"
                    )
                if param.dtype == torch.float32:
                    self.fp32_parameters[group_index] += 1
                    continue
                rows = evenly_spaced_rows(param.shape, spec.groups[group_index].elements, param.device)
                probed = _ProbedSlice(name, param, group_index, rows, id(param) in expert_parallel)
                self.slices.append(probed)
                grad_accumulator = param.expand_as(param).grad_fn.next_functions[0][0]
                grad_accumulator.register_hook(lambda *_, probed=probed: self._after_accumulation(probed))
                self._grad_accumulators.append(grad_accumulator)
        # Every rank of a data-parallel group holds the same parameters, so sorting them gives each rank the same order
        # of replica collectives in finish().
        self.slices.sort(key=lambda probed: probed.name)
        probed_bytes = sum(probed.shadow.numel() for probed in self.slices) * BYTES_PER_PROBED_ELEMENT
        if probed_bytes > spec.max_bytes_per_rank:
            raise ValueError(
                f"the probed slices need {probed_bytes} bytes, over the budget of {spec.max_bytes_per_rank}"
            )
        self.probed_bytes = probed_bytes
        self.armed = False
        self.expected_count = 0
        self.after_counts = torch.zeros(0)

    def arm(self, num_microbatches: int) -> None:
        """Start following an iteration of ``num_microbatches`` micro-batches from zero buffers."""
        for probed in self.slices:
            probed.reset()
        device = torch.device("cuda", torch.cuda.current_device())
        self.after_counts = torch.zeros(
            len(self.spec.groups), len(self.spec.read_counts), 4, dtype=torch.float64, device=device
        )
        self.expected_count = num_microbatches
        self.armed = True

    def _after_accumulation(self, probed: _ProbedSlice) -> None:
        if not self.armed:
            return
        current = probed.param.main_grad.index_select(0, probed.rows)
        increment = current - probed.previous
        probed.shadow.add_(increment.to(torch.bfloat16))
        probed.previous.copy_(current)
        probed.count += 1
        if probed.count % 2 == 1:
            probed.odd.add_(increment)
        if probed.count in self.count_index:
            self.after_counts[probed.group_index, self.count_index[probed.count]] += comparison_sums(
                probed.shadow, probed.previous
            )

    def finish(self) -> dict:
        """Stop following and return the readings summed over every rank (the same on every rank). Raises after the
        collectives, on every rank, if a probed parameter saw a micro-batch count other than the expected one."""
        self.armed = False
        totals = self._local_totals()
        self._add_replica_sums(totals)
        totals.reduce_over_ranks()
        if totals.unexpected_counts.item():
            raise RuntimeError(
                f"{int(totals.unexpected_counts.item())} probed parameters saw a micro-batch count other than "
                f"{self.expected_count}, so the probe's readings of this iteration are invalid"
            )
        return self._result(totals)

    def _local_totals(self) -> _Totals:
        device = self.after_counts.device
        n_groups = len(self.spec.groups)
        totals = _Totals(
            after_counts=self.after_counts,
            fp32_local=torch.zeros(n_groups, 4, dtype=torch.float64, device=device),
            replicas=torch.zeros(n_groups, len(REPLICA_READINGS), 4, dtype=torch.float64, device=device),
            elements=torch.zeros(n_groups, dtype=torch.float64, device=device),
            parameters=torch.zeros(n_groups, 2, dtype=torch.float64, device=device),
            noise=torch.zeros(n_groups, 2, dtype=torch.float64, device=device),
            noise_replicas=torch.zeros(n_groups, 2, dtype=torch.float64, device=device),
            unexpected_counts=torch.zeros(1, dtype=torch.float64, device=device),
            row_norm_extremes=torch.full((n_groups, 2), -float("inf"), dtype=torch.float64, device=device),
        )
        totals.parameters[:, 1] = torch.tensor(self.fp32_parameters, dtype=torch.float64, device=device)
        for probed in self.slices:
            g = probed.group_index
            totals.unexpected_counts += int(probed.count != self.expected_count)
            totals.fp32_local[g] += comparison_sums(probed.previous.to(torch.bfloat16), probed.previous)
            totals.elements[g] += probed.previous.numel()
            totals.parameters[g, 0] += 1
            totals.noise[g] += noise_sums(probed.odd, probed.previous)
            row_norms = probed.previous.reshape(probed.previous.shape[0], -1).norm(dim=1).double()
            totals.row_norm_extremes[g, 0] = torch.maximum(totals.row_norm_extremes[g, 0], row_norms.max())
            totals.row_norm_extremes[g, 1] = torch.maximum(totals.row_norm_extremes[g, 1], -row_norms.min())
        return totals

    def _add_replica_sums(self, totals: _Totals) -> None:
        """Sum each slice over its data-parallel group in the four ways of REPLICA_READINGS, and its fp32 odd sum for
        the noise ratio: over the expert group for a parameter in DDP's expert-parallel buffers, and over the group
        with context parallelism otherwise."""
        from megatron.core import parallel_state

        for probed in self.slices:
            if probed.expert_parallel:
                group = parallel_state.get_expert_data_parallel_group()
            else:
                group = parallel_state.get_data_parallel_group(with_context_parallel=True)
            reference_sum = probed.previous.clone()
            torch.distributed.all_reduce(reference_sum, group=group)
            odd_sum = probed.odd.clone()
            torch.distributed.all_reduce(odd_sum, group=group)
            totals.noise_replicas[probed.group_index] += noise_sums(odd_sum, reference_sum)
            rounded = probed.previous.to(torch.bfloat16)
            for r, (local, in_bf16) in enumerate(
                ((probed.shadow, True), (probed.shadow, False), (rounded, True), (rounded, False))
            ):
                summed = local.clone() if in_bf16 else local.float()
                torch.distributed.all_reduce(summed, group=group)
                totals.replicas[probed.group_index, r] += comparison_sums(summed.to(torch.bfloat16), reference_sum)

    def _result(self, totals: _Totals) -> dict:
        result = {"micro_batches": self.expected_count, "probed_bytes_on_rank_0": self.probed_bytes, "groups": {}}
        for g, group in enumerate(self.spec.groups):
            entry = {
                "elements": int(totals.elements[g].item()),
                "parameters_probed": int(totals.parameters[g, 0].item()),
                "fp32_parameters_not_probed": int(totals.parameters[g, 1].item()),
            }
            if entry["elements"]:
                readings = {
                    f"after_{count}": readings_from_sums(totals.after_counts[g, c])
                    for c, count in enumerate(self.spec.read_counts)
                    if count <= self.expected_count
                }
                readings["fp32_local_accumulation"] = readings_from_sums(totals.fp32_local[g])
                for r, name in enumerate(REPLICA_READINGS):
                    readings[name] = readings_from_sums(totals.replicas[g, r])
                entry["noise_ratio"] = noise_ratio_from_sums(totals.noise[g])
                entry["noise_ratio_replica_sum"] = noise_ratio_from_sums(totals.noise_replicas[g])
                entry["row_norm_max"] = totals.row_norm_extremes[g, 0].item()
                entry["row_norm_min"] = -totals.row_norm_extremes[g, 1].item()
                entry["readings"] = readings
            result["groups"][group.name] = entry
        return result


class GradAccumulationProbeCallback(Callback):
    """Run the probe on the spec's iterations and write each iteration's readings, with the spec, as JSON from rank 0."""

    def __init__(self, spec: ProbeSpec, run_id: str):
        """Hold the spec and the run id that names the output files; the probe is built at train start."""
        self.spec = spec
        self.run_id = run_id
        self.probe: GradAccumulationProbe | None = None
        self.iteration: int | None = None

    def on_train_start(self, ctx) -> None:
        """Build the probe over the rank's model chunks."""
        self.probe = GradAccumulationProbe(self.spec, ctx.model)

    def on_train_step_start(self, ctx) -> None:
        """Arm the probe when the iteration about to run (the step counter plus one) is in the spec."""
        from megatron.core.num_microbatches_calculator import get_num_microbatches

        iteration = ctx.state.train_state.step + 1
        if iteration in self.spec.iterations:
            self.probe.arm(get_num_microbatches())
            self.iteration = iteration

    def on_train_step_end(self, ctx) -> None:
        """Finish an armed iteration and write ``<run id>_iter<n>.json`` into the spec's output folder."""
        if self.iteration is None:
            return
        result = {"run_id": self.run_id, "iteration": self.iteration, **self.probe.finish()}
        result["spec"] = spec_record(self.spec)
        path = self.spec.output_dir / f"{self.run_id}_iter{self.iteration}.json"
        if torch.distributed.get_rank() == 0:
            self.spec.output_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2))
        print_rank_0(f"[grad-probe] iteration {self.iteration} readings written to {path}")
        self.iteration = None


def maybe_build_grad_accumulation_probe(run_id: str) -> GradAccumulationProbeCallback | None:
    """The probe callback when ``ISAMBARD_GRAD_PROBE_SPEC`` names a spec, and None when it is unset or empty."""
    path = os.environ.get(SPEC_ENV, "").strip()
    if not path:
        return None
    return GradAccumulationProbeCallback(load_probe_spec(path), run_id)
