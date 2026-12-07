"""Compare a numerics lever with the run's own posture at the same weights and on the same batch, inside one run.

At each probed iteration the training step's forward and backward passes run three times on the same micro-batches:
pass A is the step's own (posture), pass B runs with the lever switched on, and pass C runs in the posture again. The
optimizer then steps on pass C's gradient, so the run stays the posture run. B against C measures the lever, and A
against C the run's own nondeterminism at the same weights and batch: the floor the lever is read against.

Each pass is read after its gradient reduction, in the owned parts of the gradient buffers (``owned_buffer_ranges``):
the full norm of each parameter group, and on a sample of each group's elements the four comparison sums from which
the relative L2 error, projection, norm ratio and cosine follow. The loss of each pass is the global batch's mean
language-model loss, with the spread of the micro-batch losses.

Switched on by ``ISAMBARD_STEP_REPLAY=<spec.yaml>``. A spec holds exactly these keys:
- ``output_dir``: where rank 0 writes ``<run id>_iter<n>.json``
- ``iterations``: the iterations to replay (1-based)
- ``lever``: a name in ``LEVERS``
- ``max_bytes_per_rank``: the sample's memory budget on any rank
- ``groups``: an ordered list of ``{name, pattern, elements}`` (``parse_group_specs``): a parameter joins the first
  group whose regular expression occurs in its name, and about ``elements`` of its owned elements are sampled. Every
  parameter must fall in a group, so the list ends with a catch-all such as ``{name: other, pattern: '.'}``.

The replay needs tensor- and context-parallel size 1 and one model chunk (no virtual pipeline). Passes B and C read
copies of the micro-batches that pass A took from the step's data iterator, copied as they were taken, so that a
forward step that changes a batch cannot change the replays. Values that the passes accumulate for logging (the MoE
auxiliary losses and the routed-token counts) count all three passes at a probed iteration.

Public names:
- ``load_replay_spec``, ``ReplaySpec``: read and check a spec (recorded by ``scripts/telemetry/telemetry_specs.py``'s
  ``spec_record``)
- ``Bf16MambaState``, ``LEVERS``: the levers a spec can name
- ``loss_sums``, ``loss_reading``: one pass's loss sums on a rank, and the reading made from their world sum
- ``PassState``: the module state of the step's start that every pass starts from
- ``StepReplay``: the three passes and their readings over one rank's DDP-wrapped model chunks
- ``StepReplayCallback``, ``maybe_build_step_replay``: the training-loop wiring
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from scripts.telemetry.grad_accumulation_probe import (
    GroupSpec,
    comparison_sums,
    parse_group_specs,
    readings_from_sums,
)
from scripts.telemetry.grad_elements import evenly_spaced_indices, owned_buffer_ranges
from scripts.telemetry.grad_group_norms import owned_square_sums
from scripts.telemetry.param_groups import required_group_index
from scripts.telemetry.telemetry_specs import read_spec, spec_from_env, spec_record, write_iteration_json

from megatron.bridge.training.callbacks import Callback
from megatron.bridge.utils.common_utils import print_rank_0


SPEC_ENV = "ISAMBARD_STEP_REPLAY"
SPEC_KEYS = {"output_dir", "iterations", "lever", "max_bytes_per_rank", "groups"}
# The loss report of the language-model forward step: [sum of token losses, token count] per micro-batch.
LOSS_KEY = "lm loss"
# A sampled element keeps its int64 index and one fp32 value per pass.
BYTES_PER_SAMPLED_ELEMENT = 8 + 3 * 4
PASSES = ("A", "B", "C")


class Bf16MambaState:
    """BF16 Mamba state: the Mamba-2 training scan without the posture's checkpointed fp32 wrapper, as
    ``ISAMBARD_FP32_SSM_STATE=0`` runs it. The switch swaps ``mamba_mixer.mamba_split_conv1d_scan_combined`` between
    the wrapper that ``pipeline/training/patches/mamba_scan.py`` installed and the op it wraps."""

    name = "bf16_mamba_state"

    def __init__(self):
        """Find the posture's wrapper. Raises unless the fp32-state patch is installed in checkpoint mode."""
        from megatron.core.ssm import mamba_mixer

        wrapper = mamba_mixer.mamba_split_conv1d_scan_combined
        if getattr(wrapper, "_fp32_ssm_state_mode", None) != "checkpoint":
            raise ValueError(
                "the bf16_mamba_state lever needs the posture's fp32-SSM-state patch in checkpoint mode "
                "(ISAMBARD_FP32_SSM_STATE=checkpoint)"
            )
        self._module = mamba_mixer
        self._posture = wrapper
        self._lever = wrapper._wrapped

    def on(self) -> None:
        """Run the scan as the BF16 op."""
        self._module.mamba_split_conv1d_scan_combined = self._lever

    def off(self) -> None:
        """Run the scan through the posture's wrapper again."""
        self._module.mamba_split_conv1d_scan_combined = self._posture


LEVERS: dict[str, Callable[[], Any]] = {Bf16MambaState.name: Bf16MambaState}


@dataclass(frozen=True)
class ReplaySpec:
    """A checked spec (see the module docstring) and the file it was read from."""

    path: Path
    output_dir: Path
    iterations: tuple[int, ...]
    lever: str
    max_bytes_per_rank: int
    groups: tuple[GroupSpec, ...]


def load_replay_spec(path: str | Path) -> ReplaySpec:
    """Read and check a replay spec. Unknown or missing keys, an unknown lever, an empty group list and non-positive
    numbers raise."""
    raw = read_spec(path, SPEC_KEYS, "replay")
    if raw["lever"] not in LEVERS:
        raise ValueError(f"replay spec {path} names the lever {raw['lever']!r}, not one of {sorted(LEVERS)}")
    groups = parse_group_specs(raw["groups"], f"replay spec {path}")
    if not raw["iterations"] or any(int(n) < 1 for n in [*raw["iterations"], raw["max_bytes_per_rank"]]):
        raise ValueError(f"replay spec {path} needs positive iterations and byte budget")
    return ReplaySpec(
        path=Path(path).resolve(),
        output_dir=Path(raw["output_dir"]),
        iterations=tuple(sorted(int(i) for i in raw["iterations"])),
        lever=raw["lever"],
        max_bytes_per_rank=int(raw["max_bytes_per_rank"]),
        groups=groups,
    )


def loss_sums(losses_reduced: list[dict]) -> torch.Tensor:
    """This rank's loss sums of one pass: sum of token losses, token count, and the sum, sum of squares and count of
    the micro-batch mean losses, in float64. A rank that computes no loss (not the last pipeline stage) gives zeros."""
    device = torch.device("cuda", torch.cuda.current_device())
    sums = torch.zeros(5, dtype=torch.float64, device=device)
    for report in losses_reduced:
        if LOSS_KEY not in report:
            raise ValueError(f"a micro-batch's loss report has no {LOSS_KEY!r}: {sorted(report)}")
        total, count = (float(v) for v in report[LOSS_KEY].view(-1))
        mean = total / count
        sums += torch.tensor([total, count, mean, mean * mean, 1.0], dtype=torch.float64, device=device)
    return sums


def loss_reading(sums: torch.Tensor | list[float]) -> dict[str, float]:
    """The global batch's mean loss and the spread of its micro-batch losses, from the world-reduced ``loss_sums``."""
    total, count, mean_sum, square_sum, n = (float(s) for s in sums)
    spread = math.sqrt(max(square_sum / n - (mean_sum / n) ** 2, 0.0) * n / (n - 1)) if n > 1 else float("nan")
    return {"mean": total / count, "micro_batches": int(n), "micro_batch_sd": spread}


class _RecordingIterator:
    """Pass the source's items through, keeping a deep copy of each as it is taken."""

    def __init__(self, source):
        self.source = source
        self.copies: list = []

    def __iter__(self):
        return self

    def __next__(self):
        item = next(self.source)
        self.copies.append(copy.deepcopy(item))
        return item


class PassState:
    """The module state of a replayed step at its start, so that every pass starts from it.

    Megatron-Core's ``finalize_model_grads``, which ends each forward-backward call, updates each router's expert bias
    from the token counts that the call accumulated, unless the router's ``frozen_expert_bias`` is set. ``frozen_bias``
    freezes the bias for a pass that is not the step's last, and ``restore`` then puts the routers' token counts back and
    raises unless every module buffer equals its value at the start of the step, which catches any other state that a
    call moves. The last pass updates the bias as a plain step does.
    """

    def __init__(self, model_chunk: torch.nn.Module):
        """Hold the chunk's routers with expert bias and a copy of each of its module buffers."""
        self.model_chunk = model_chunk
        self.routers = [
            (name, module)
            for name, module in model_chunk.named_modules()
            if getattr(module, "expert_bias", None) is not None
        ]
        self.start = {name: buffer.detach().clone() for name, buffer in self._buffers()}

    def _buffers(self):
        # Megatron-Core's DDP wrapper holds its gradient buffers in an attribute named ``buffers``, which hides
        # torch.nn.Module.buffers, so the module buffers are read through the unbound method.
        return torch.nn.Module.named_buffers(self.model_chunk)

    @contextlib.contextmanager
    def frozen_bias(self) -> Iterator[None]:
        """Keep every router's expert bias as it is through the forward-backward call inside."""
        frozen = [module.frozen_expert_bias for _, module in self.routers]
        for _, module in self.routers:
            module.frozen_expert_bias = True
        try:
            yield
        finally:
            for (_, module), was in zip(self.routers, frozen):
                module.frozen_expert_bias = was

    def restore(self, pass_name: str) -> None:
        """Put the routers' token counts back to their values at the start of the step, and raise unless every module
        buffer then equals its value at the start of the step."""
        for name, module in self.routers:
            module.local_tokens_per_expert.copy_(self.start[f"{name}.local_tokens_per_expert"])
        for name, buffer in self._buffers():
            if name not in self.start or not torch.equal(buffer, self.start[name]):
                raise RuntimeError(
                    f"pass {pass_name} moved the module buffer {name}, so the next pass would not start from the "
                    "step's state; the step replay must hold that state between passes"
                )


class StepReplay:
    """The three passes of a probed step over one rank's DDP-wrapped model chunks, and their readings."""

    def __init__(self, spec: ReplaySpec, model_chunks: list, optimizer, lever, tensor_parallel_size: int):
        """Pick the sampled elements of each group in the owned parts of the buffers and check the byte budget.
        Raises for more than one model chunk and for a parameter in no group."""
        if len(model_chunks) != 1:
            raise ValueError("the step replay needs one model chunk (no virtual pipeline)")
        self.spec = spec
        self.model_chunks = model_chunks
        self.optimizer = optimizer
        self.lever = lever
        self.tensor_parallel_size = tensor_parallel_size
        self.samples: list[tuple[int, Any, torch.Tensor]] = []
        for owned in owned_buffer_ranges(model_chunks, tensor_parallel_size):
            index = required_group_index(owned.name, spec.groups, str(spec.path))
            positions = evenly_spaced_indices(
                owned.low, owned.high, spec.groups[index].elements, owned.buffer.grad_data.device
            )
            self.samples.append((index, owned.buffer, positions))
        sampled = sum(positions.numel() for _, _, positions in self.samples)
        self.sampled_bytes = sampled * BYTES_PER_SAMPLED_ELEMENT
        if self.sampled_bytes > spec.max_bytes_per_rank:
            raise ValueError(
                f"the sample needs {self.sampled_bytes} bytes, over the budget of {spec.max_bytes_per_rank}"
            )

    def _zero_grads(self) -> None:
        for chunk in self.model_chunks:
            chunk.zero_grad_buffer()
        self.optimizer.zero_grad()

    def _read(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        squares = owned_square_sums(self.model_chunks, self.spec.groups, self.tensor_parallel_size)
        values = [buffer.grad_data.index_select(0, positions).float() for _, buffer, positions in self.samples]
        return squares, values

    def run(self, forward_backward_func: Callable, data_iterator, kwargs: dict) -> tuple[list, dict]:
        """Run passes A, B and C on the micro-batches ``data_iterator`` yields for this step, and return pass C's
        losses (the step's own) and the readings, reduced over every rank (the same on every rank)."""
        if isinstance(data_iterator, list):
            raise ValueError("the step replay needs one data iterator (no virtual pipeline)")
        recording = None if data_iterator is None else _RecordingIterator(data_iterator)
        state = PassState(self.model_chunks[0])
        losses, reads = {}, {}
        for name in PASSES:
            last = name == PASSES[-1]
            if name == "A":
                replay = recording
            else:
                self._zero_grads()
                replay = None if recording is None else iter(copy.deepcopy(recording.copies))
            if name == "B":
                self.lever.on()
            try:
                with contextlib.nullcontext() if last else state.frozen_bias():
                    losses[name] = forward_backward_func(data_iterator=replay, **kwargs)
            finally:
                if name == "B":
                    self.lever.off()
            reads[name] = self._read()
            if not last:
                state.restore(name)
        return losses["C"], self._readings(losses, reads, kwargs["num_microbatches"])

    def _readings(self, losses: dict, reads: dict, num_microbatches: int) -> dict:
        n_slots = len(self.spec.groups)
        device = torch.device("cuda", torch.cuda.current_device())
        # owned_square_sums' last slot holds the parameters in no group, which __init__ refused.
        squares = torch.stack([reads[name][0][:n_slots] for name in PASSES])
        comparisons = torch.zeros(2, n_slots, 4, dtype=torch.float64, device=device)
        elements = torch.zeros(n_slots, dtype=torch.float64, device=device)
        for i, (slot, _, positions) in enumerate(self.samples):
            a, b, c = (reads[name][1][i] for name in PASSES)
            comparisons[0, slot] += comparison_sums(b, c)
            comparisons[1, slot] += comparison_sums(a, c)
            elements[slot] += positions.numel()
        loss = torch.stack([loss_sums(losses[name]) for name in PASSES])
        for tensor in (squares, comparisons, elements, loss):
            torch.distributed.all_reduce(tensor)
        names = [group.name for group in self.spec.groups]
        result = {
            "lever": self.spec.lever,
            "micro_batches_per_replica": num_microbatches,
            "sampled_bytes_on_rank_0": self.sampled_bytes,
            "loss": {name: loss_reading(loss[p]) for p, name in enumerate(PASSES)},
            "groups": {},
        }
        for g, name in enumerate(names):
            entry = {"elements_sampled": int(elements[g].item())}
            entry.update({f"norm_{p}": math.sqrt(float(squares[k, g])) for k, p in enumerate(PASSES)})
            # The sampled elements of pass C can all be zero (a routed expert that no token reached), and a reading
            # against a zero reference has no value, so the entry then carries the norms alone.
            if float(comparisons[0, g, 1]) > 0.0:
                entry["B_vs_C"] = readings_from_sums(comparisons[0, g])
                entry["A_vs_C"] = readings_from_sums(comparisons[1, g])
            result["groups"][name] = entry
        return result


class StepReplayCallback(Callback):
    """Wrap the training loop's forward-backward function so that the spec's iterations run as three passes, and
    write each probed iteration's readings, with the spec, as JSON from rank 0."""

    def __init__(self, spec: ReplaySpec, run_id: str):
        """Hold the spec and the run id that names the output files; the replay is built at train start."""
        self.spec = spec
        self.run_id = run_id
        self.replay: StepReplay | None = None
        self.state = None

    def on_train_start(self, ctx) -> None:
        """Build the lever and the replay over the rank's model chunks."""
        from megatron.core import parallel_state

        if parallel_state.get_context_parallel_world_size() != 1:
            raise ValueError("the step replay needs context-parallel size 1")
        self.state = ctx.state
        self.replay = StepReplay(
            self.spec,
            ctx.model,
            ctx.optimizer,
            LEVERS[self.spec.lever](),
            parallel_state.get_tensor_model_parallel_world_size(),
        )
        print_rank_0(
            f"[step-replay] spec {self.spec.path}: lever {self.spec.lever}, iterations {list(self.spec.iterations)}, "
            f"{self.replay.sampled_bytes} sampled bytes on rank 0"
        )

    def wrap_forward_backward_func(self, forward_backward_func: Callable) -> Callable:
        """Return the step function: three passes on a probed training iteration, one pass otherwise. The step
        function raises if it runs before ``on_train_start``, which holds the step counter it reads."""

        def step_with_replay(*, data_iterator, forward_only=False, **kwargs):
            if self.state is None:
                raise RuntimeError("the step replay's step function ran before on_train_start")
            iteration = self.state.train_state.step + 1
            if forward_only or iteration not in self.spec.iterations:
                return forward_backward_func(data_iterator=data_iterator, forward_only=forward_only, **kwargs)
            losses, readings = self.replay.run(forward_backward_func, data_iterator, kwargs)
            self._write(iteration, readings)
            return losses

        return step_with_replay

    def _write(self, iteration: int, readings: dict) -> None:
        result = {"run_id": self.run_id, "iteration": iteration, **readings, "spec": spec_record(self.spec)}
        path = write_iteration_json(self.spec.output_dir, self.run_id, iteration, result, torch.distributed.get_rank())
        loss = readings["loss"]
        print_rank_0(
            f"[step-replay] iteration {iteration}: loss A {loss['A']['mean']:.6f} B {loss['B']['mean']:.6f} "
            f"C {loss['C']['mean']:.6f}; readings written to {path}"
        )


def maybe_build_step_replay(run_id: str) -> StepReplayCallback | None:
    """The replay callback when ``ISAMBARD_STEP_REPLAY`` names a spec, and None when it is unset or empty."""
    spec = spec_from_env(SPEC_ENV, load_replay_spec)
    return None if spec is None else StepReplayCallback(spec, run_id)
