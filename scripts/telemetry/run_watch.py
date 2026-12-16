#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Check a training stage's logs, as they stand, against a watch spec fixed before the stage runs.

A stage's logs are its segments' training logs in order. A segment that resumes from a save re-runs the iterations
after it, so every earlier segment's records, saves and rejected results at or after the first iteration a later
segment has logged belong to a superseded run and are dropped; a segment that has not logged an iteration yet
supersedes nothing; a segment's peak-memory summaries are dropped once a later segment has logged an iteration.
A log's last line is read only once its writer has finished it. An iteration, counts or peak-memory line that
cannot be parsed is skipped, so the rest of the log is still checked, and leaves the stops NOT EVALUATED unless a
later segment has re-run its iteration (has logged an iteration, for a peak-memory line). A watch spec (YAML)
names five kinds of check:

- ``stop``: conditions under which the stage must not continue. ``non_finite_grad_norm``: an iteration whose grad
  norm is inf or nan. ``non_finite_lm_loss``: an iteration whose lm loss is inf or nan, or whose line has no
  ``lm loss``, which is how a NaN loss is logged when the loss NaN check is off. ``nan_or_skipped_iterations``: an
  iteration line counting a nan or skipped iteration. ``rejected_result``: a result the rerun state machine rejected,
  which ends the run when the check is fatal (the gradient NaN check, ``ddp.check_for_nan_in_grad``, raises before
  the iteration's line is written). ``max_alloc_retries``, ``max_allocated_gb``, ``max_reserved_gb``: a segment's
  ``[peak-memory]`` summary, or one of its ``[peak-memory-progress]`` lines, with more allocator retries, more peak
  allocated memory or more peak reserved memory (decimal GB) on one rank than this. ``max_alloc_retries_rise``
  (``rise``, ``lines``): within one segment, a peak-memory line whose ``max_alloc_retries`` exceeds that of the line
  ``lines`` lines before it, or of the segment's first line while it has fewer, by ``rise`` or more. The lines are the
  segment's ``[peak-memory-progress]`` lines and its summary, in log order, and the count is the busiest rank's
  running count of allocator retries, which starts again at 0 in each segment. ``launch_settings``: the stage's ISAMBARD_ENV_OVERRIDES file (relative to the
  repository root), read with the launcher's own parser; every segment that has logged an iteration must have logged
  ``[env-overrides]`` lines holding exactly its KEY=value pairs, no key missing, different or extra, so a segment
  launched without the file, or with another, stops the stage. ``count_prediction``: a directory of the counts
  ``scripts/data/predict_masked_counts.py`` predicted for the stage, in one file or several ranges of iterations;
  every ``[token-masking-counts]`` line a segment has logged must hold exactly the counts predicted for its
  iteration. The counts are exact integers of the data, so one that differs means a rank trained on something other
  than its data's mask (a node that corrupted a tensor, or another corpus, config or code than was predicted), and
  the stop line names the counts that differ and the nodes the segment trained on. A count that cannot be compared
  (an iteration the predictions do not cover, a counts line that is missing or printed twice with different counts)
  leaves the check NOT EVALUATED, unless a count that differs was found: that is a stop, and its line names what was
  not compared. ``lm_loss_limits``: a list of limits (``window_iterations``, ``first_end``, optional ``last_end``,
  ``below``). A limit checks the mean lm loss of each window of ``window_iterations`` iterations that ends from
  ``first_end`` to ``last_end``, or at any later iteration when ``last_end`` is absent. The first window whose mean is
  not below ``below`` stops the stage. A window is checked once its last iteration is logged. ``lm_loss_trend``
  (``window_iterations``, ``above_minimum``, ``consecutive_iterations``) takes the mean lm loss of each window of
  ``window_iterations`` iterations, from the stage's first full window on. The stage stops once that mean stands more
  than ``above_minimum`` over its lowest earlier value for ``consecutive_iterations`` consecutive iterations.
  ``lm_loss_segment_start_ratio`` (``ratio``, ``start_iterations``) bounds each segment's lm loss by the segment's
  own start level: the median lm loss of its first ``start_iterations`` iterations. The first later iteration whose
  lm loss is above ``ratio`` times that level stops the stage. A resumed segment takes its level from where it
  resumed. From random weights, the run's first loss lies far above any later level, so it is not the reference. A
  start iteration without a finite lm loss leaves the rule NOT EVALUATED. A later iteration without one is left to
  ``non_finite_lm_loss``. The limits, the trend and the start ratio catch a loss that rises without a grad-norm
  spike. A checked window that misses an iteration or a finite lm loss leaves the check NOT EVALUATED. A stop line
  names the latest save, and says when that save came after the first bad iteration (for a launch-settings stop, the
  segment's first iteration), so it holds weights trained past it and the stage must resume from the save before it.
- ``loss_gates``: gates of a pre-registered loss-gate spec (``loss_gate.py``), each evaluated once one log covers its
  range; a gate whose range spans a restart is NOT EVALUATED, with the reason. A gate named with ``--decided
  GATE=LOG`` passed at an earlier check on that log and, while that log still covers its range, is reported as PASS
  without being evaluated again: its range is fixed, so its outcome on that log cannot change. A segment that
  supersedes the range makes another log cover it, and the gate is evaluated anew. Each gate's line names the log it
  was decided on, and a last ``undecided gates:`` line names every watched gate that has not passed.
- ``flags``: conditions reported to a person, never a stop.
  ``loss_spike`` (``above_trailing_mean``, ``trailing_iterations``): an lm loss more than that above the mean of the
  iterations before it.
  ``growing_offset`` (``gate``, ``windows``, ``above``): once that loss gate has been evaluated, its candidate's
  lm-loss offset from the references' mean, averaged over its last ``windows`` windows, exceeding the average over
  its first ``windows`` by more than ``above``. The offsets and their least-squares slope are printed whenever the
  gate has a report.
  ``block_envelope`` (``reference``, ``envelope``, ``block_iterations``, ``consecutive_blocks``): over every block
  of iterations the candidate has logged in full, the candidate's mean lm loss minus the reference's, against the
  envelope run's minus the reference's; a candidate further from the reference than the envelope run is, in
  absolute value, in ``consecutive_blocks`` adjacent blocks. Each of the two runs is its segment logs in order
  (``logs``) and, optionally, the blocks read from a W&B run's history instead (``wandb_blocks``, block number to
  ``<entity>/<project>/<run id>``), for a segment that left no log; such a block's line names its source. A block
  either run does not cover in full is printed as not compared, with the reason, and breaks a run of blocks.
- ``grad_norm_spikes`` (``ratio``, ``trailing_iterations``, ``recovery_iterations``, ``recovery_above``): a spike is
  an iteration whose grad norm exceeds ``ratio`` times the median of the ``trailing_iterations`` logged iterations
  before it. Every spike is printed as a flag with its grad norm and lm loss, and the count is printed as a trend.
  A spike stops the stage when its lm loss has not recovered ``recovery_iterations`` later. The check compares two
  means of ``trailing_iterations`` lm losses. One window ends ``recovery_iterations`` after the spike, and the other
  ends just before it. The spike stops the stage when the later mean exceeds the earlier one by more than
  ``recovery_above``. A spike that is not old enough yet stops nothing. Its flag names the iteration at which it is
  checked. ``recovery_iterations`` is at least ``trailing_iterations``, so the two windows share no iteration.
- ``alerts``: conditions a person is mailed about while they stand, never a stop. ``numa_host_pages``: the ALERT
  lines that the NUMA reader (``scripts/telemetry/numa_host_pages.py``) wrote to the newest segment's log. Each host
  and node the reader alerted on, or each host whose reading failed, is one ``ALERT numa-host-pages <host> <subject>:``
  line with the count of its ALERT lines and the latest one. The stage guard mails each such line as a standing
  alert, keyed by the text before its first colon.

An ``ACTIVITY`` line reports the newest segment's last iteration and that line's timestamp, and any save it began
then, in progress or finished. The stage guard's stall rule reads it.

The stop checks are one outcome (FAIL when any condition holds, PASS otherwise) and each due gate another; the exit
status is ``gate_outcome.exit_status``'s over them. Every stop condition, gate outcome, trend, flag and alert is
printed as one line, and an alert leaves the exit status alone. Exit status 1 is a stop, so a failure of the watch itself never reads as one: a spec or log that cannot be
read, or a stop check that cannot be evaluated (a launch-settings file the launcher refuses, an ``[env-overrides]``
line that is not KEY=value), print a ``NOT EVALUATED`` line and count as NOT EVALUATED (exit status 2), and a trend or
flag that cannot be computed prints a ``FLAG ... not computed`` line and leaves the exit status alone. Each stop check
is evaluated on its own, so one that cannot be leaves the others standing, and a stop any of them finds still counts.

USAGE
    python scripts/telemetry/run_watch.py --spec watch.yaml --log segment1.out [--log segment2.out ...]
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

import yaml


# Run as a script, only scripts/telemetry/ is on sys.path; the repo root makes the sibling modules
# importable the same way from every entry point.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from scripts.telemetry.gate_outcome import FAIL, NOT_EVALUATED, PASS, exit_status  # noqa: E402
from scripts.telemetry.loss_gate import GateResult, evaluate_gate, load_gate_spec  # noqa: E402
from scripts.telemetry.loss_parity import (  # noqa: E402
    VERDICT_METRIC,
    fetch_wandb_history,
    offset_rise,
    offsets_from_reference_mean,
)
from scripts.telemetry.numa_host_pages import LoggedAlert, logged_alert  # noqa: E402
from scripts.telemetry.predicted_counts import (  # noqa: E402
    describe_count_difference,
    differing_counts,
    read_predictions,
)
from scripts.telemetry.training_log import (  # noqa: E402
    TOKEN_MASKING_TAG,
    IterationRecord,
    TokenMaskingCountsRecord,
    banner_hosts,
    env_override_lines,
    iteration_of,
    parse_env_override_lines,
    parse_iteration_records,
    parse_peak_memory_across_ranks,
    parse_peak_memory_progress,
    parse_token_masking_counts,
    read_log_lines,
    window_records,
)
from scripts.training.launcher_source import env_override_entries  # noqa: E402


_SAVED_RE = re.compile(r"successfully saved checkpoint from iteration\s+(\d+)")
_SAVING_RE = re.compile(r"saving checkpoint at iteration\s+(\d+)")
# The error megatron/core/rerun_state_machine.py raises when a fatal validation rejects a result with reruns disabled.
# Its iteration is one past the iteration that failed: Bridge's train loop seeds the machine's counter with the number
# of completed steps, where Megatron-Core expects one less.
_REJECTED_RE = re.compile(
    r"Rank (?P<rank>\d+), node (?P<node>\S+), device \d+, iteration (?P<iteration>\d+): (?P<result>Unexpected result .*)$"
)


@dataclass(frozen=True)
class RejectedResult:
    """One rank's report of a result the rerun state machine rejected while training ``iteration``."""

    rank: int
    node: str
    iteration: int
    result: str


@dataclass(frozen=True)
class LossSpike:
    """An lm loss more than ``above_trailing_mean`` above the mean of the ``trailing_iterations`` before it."""

    above_trailing_mean: float
    trailing_iterations: int


@dataclass(frozen=True)
class GradNormSpikes:
    """A spike is a grad norm above ``ratio`` times the median of the ``trailing_iterations`` before it. It stops the
    stage when its lm loss has not recovered ``recovery_iterations`` later (see the module docstring)."""

    ratio: float
    trailing_iterations: int
    recovery_iterations: int
    recovery_above: float


@dataclass(frozen=True)
class LossLimit:
    """A bound on the mean lm loss of ``window_iterations`` iterations. Every window ending from ``first_end`` to
    ``last_end`` (None: every later iteration) must have a mean below ``below``."""

    window_iterations: int
    first_end: int
    last_end: int | None
    below: float


@dataclass(frozen=True)
class LossTrend:
    """A bound on the rise of the mean lm loss of ``window_iterations`` iterations. The mean must not stand more than
    ``above_minimum`` over its lowest earlier value for ``consecutive_iterations`` consecutive iterations."""

    window_iterations: int
    above_minimum: float
    consecutive_iterations: int


@dataclass(frozen=True)
class RetriesRise:
    """A bound on the rise of a segment's allocator retries: no peak-memory line's ``max_alloc_retries`` may exceed
    that of the line ``lines`` lines before it, or of the segment's first line, by ``rise`` or more."""

    rise: int
    lines: int


@dataclass(frozen=True)
class SegmentStartRatio:
    """A bound on each segment's lm loss: an iteration after the segment's first ``start_iterations`` iterations that
    logs an lm loss above ``ratio`` times the median of those iterations stops the stage."""

    ratio: float
    start_iterations: int


@dataclass(frozen=True)
class GrowingOffset:
    """A loss gate's offset averaged over its last ``windows`` windows above the first ones' by more than ``above``."""

    gate: str
    windows: int
    above: float


@dataclass(frozen=True)
class BlockRun:
    """A run the candidate is compared with per block: its segment logs in order, and the blocks read from a W&B
    run's history instead."""

    logs: tuple[Path, ...]
    wandb_blocks: dict[int, str]


@dataclass(frozen=True)
class BlockEnvelope:
    """The candidate further from the reference than the envelope run, per block, ``consecutive_blocks`` in a row."""

    reference: BlockRun
    envelope: BlockRun
    block_iterations: int
    consecutive_blocks: int


@dataclass(frozen=True)
class BlockComparison:
    """A block the candidate has logged in full: (candidate - reference, envelope run - reference) mean lm loss, or,
    when a compared run does not cover it in full, why it is not compared; ``sources`` names each compared run whose
    block came from W&B rather than its logs."""

    block: int
    offsets: tuple[float, float] | None
    not_compared: str | None
    sources: tuple[str, ...]


@dataclass(frozen=True)
class WatchSpec:
    """A stage's stop conditions, its pre-registered loss gates and its flags (see the module docstring)."""

    stop_on_non_finite_grad_norm: bool
    stop_on_non_finite_lm_loss: bool
    stop_on_nan_or_skipped_iterations: bool
    stop_on_rejected_result: bool
    max_alloc_retries: int | None
    max_allocated_gb: float | None
    max_reserved_gb: float | None
    max_alloc_retries_rise: RetriesRise | None
    launch_settings: Path | None
    count_predictions: Path | None
    lm_loss_limits: tuple[LossLimit, ...]
    lm_loss_trend: LossTrend | None
    lm_loss_segment_start_ratio: SegmentStartRatio | None
    loss_gate_spec: Path | None
    loss_gates: tuple[str, ...]
    loss_spike: LossSpike | None
    growing_offset: GrowingOffset | None
    block_envelope: BlockEnvelope | None
    grad_norm_spikes: GradNormSpikes | None
    alert_on_numa_host_pages: bool


def _known_keys(mapping: dict, keys: set[str], label: str, path: Path) -> dict:
    """``mapping``, refusing a key outside ``keys``."""
    extra = sorted(set(mapping) - keys)
    if extra:
        raise ValueError(f"{path}: unknown {label} keys {extra}")
    return mapping


def _section(raw: dict, name: str, keys: set[str], path: Path, parent: str | None = None) -> dict:
    """The named mapping of ``raw`` (empty when absent), refusing a key outside ``keys``."""
    return _known_keys(raw.get(name) or {}, keys, f"{parent}.{name}" if parent else name, path)


def _loss_limit(raw: dict, path: Path) -> LossLimit:
    """One entry of ``stop.lm_loss_limits``, refusing a key it does not know and a last end before the first."""
    raw = _known_keys(raw, {"window_iterations", "first_end", "last_end", "below"}, "stop.lm_loss_limits", path)
    last_end = raw.get("last_end")
    limit = LossLimit(
        int(raw["window_iterations"]),
        int(raw["first_end"]),
        int(last_end) if last_end is not None else None,
        float(raw["below"]),
    )
    if limit.last_end is not None and limit.last_end < limit.first_end:
        raise ValueError(f"{path}: lm_loss_limits last_end {limit.last_end} is before first_end {limit.first_end}")
    return limit


def _block_run(raw_envelope: dict, name: str, path: Path) -> BlockRun:
    """The block envelope's named run, refusing a key other than ``logs`` and ``wandb_blocks``."""
    run = _section(raw_envelope, name, {"logs", "wandb_blocks"}, path, parent="block_envelope")
    wandb_blocks = run.get("wandb_blocks") or {}
    return BlockRun(tuple(Path(log) for log in run["logs"]), {int(b): str(r) for b, r in wandb_blocks.items()})


def load_watch_spec(path: Path) -> WatchSpec:
    """Read a watch spec, resolving its loss-gate spec against the repository root.

    Raises ValueError on an unknown section or key, a growing-offset gate that is not one of the watched loss
    gates, grad-norm spikes whose recovery is sooner than their trailing window, a loss limit whose last end is
    before its first, a segment start ratio not above 1 or with no start iterations, or a retries rise or its lines
    below 1; KeyError on a flag, a loss limit, the loss trend, the segment start ratio, the retries rise or the
    grad-norm spike rule missing one of its fields.
    """
    raw = yaml.safe_load(Path(path).read_text())
    unknown = sorted(set(raw) - {"stop", "loss_gates", "flags", "grad_norm_spikes", "alerts"})
    if unknown:
        raise ValueError(f"{path}: unknown sections {unknown}")
    stop_keys = {
        "non_finite_grad_norm",
        "non_finite_lm_loss",
        "nan_or_skipped_iterations",
        "rejected_result",
        "max_alloc_retries",
        "max_allocated_gb",
        "max_reserved_gb",
        "max_alloc_retries_rise",
        "launch_settings",
        "count_prediction",
        "lm_loss_limits",
        "lm_loss_trend",
        "lm_loss_segment_start_ratio",
    }
    stop = _section(raw, "stop", stop_keys, path)
    trend = start_ratio = retries_rise = None
    if "max_alloc_retries_rise" in stop:
        raw_rise = _section(stop, "max_alloc_retries_rise", {"rise", "lines"}, path, "stop")
        retries_rise = RetriesRise(int(raw_rise["rise"]), int(raw_rise["lines"]))
        if retries_rise.rise < 1 or retries_rise.lines < 1:
            raise ValueError(
                f"{path}: max_alloc_retries_rise needs a rise and lines of at least 1, not {retries_rise.rise} and "
                f"{retries_rise.lines}"
            )
    if "lm_loss_trend" in stop:
        raw_trend = _section(
            stop, "lm_loss_trend", {"window_iterations", "above_minimum", "consecutive_iterations"}, path, "stop"
        )
        trend = LossTrend(
            int(raw_trend["window_iterations"]),
            float(raw_trend["above_minimum"]),
            int(raw_trend["consecutive_iterations"]),
        )
    if "lm_loss_segment_start_ratio" in stop:
        raw_ratio = _section(stop, "lm_loss_segment_start_ratio", {"ratio", "start_iterations"}, path, "stop")
        start_ratio = SegmentStartRatio(float(raw_ratio["ratio"]), int(raw_ratio["start_iterations"]))
        if start_ratio.ratio <= 1.0 or start_ratio.start_iterations < 1:
            raise ValueError(
                f"{path}: lm_loss_segment_start_ratio needs a ratio above 1 and at least one start iteration, not "
                f"{start_ratio.ratio} and {start_ratio.start_iterations}"
            )
    gates = _section(raw, "loss_gates", {"spec", "gates"}, path)
    flags = _section(raw, "flags", {"loss_spike", "growing_offset", "block_envelope"}, path)
    alerts = _section(raw, "alerts", {"numa_host_pages"}, path)
    gate_names = tuple(gates.get("gates") or ())
    spike = growing = envelope = grad_spikes = None
    if "grad_norm_spikes" in raw:
        rule = _section(
            raw, "grad_norm_spikes", {"ratio", "trailing_iterations", "recovery_iterations", "recovery_above"}, path
        )
        grad_spikes = GradNormSpikes(
            float(rule["ratio"]),
            int(rule["trailing_iterations"]),
            int(rule["recovery_iterations"]),
            float(rule["recovery_above"]),
        )
        if grad_spikes.recovery_iterations < grad_spikes.trailing_iterations:
            raise ValueError(
                f"{path}: grad_norm_spikes recovery_iterations {grad_spikes.recovery_iterations} is below "
                f"trailing_iterations {grad_spikes.trailing_iterations}"
            )
    if "loss_spike" in flags:
        spike = LossSpike(
            float(flags["loss_spike"]["above_trailing_mean"]), int(flags["loss_spike"]["trailing_iterations"])
        )
    if "growing_offset" in flags:
        raw_growing = flags["growing_offset"]
        growing = GrowingOffset(raw_growing["gate"], int(raw_growing["windows"]), float(raw_growing["above"]))
        if growing.gate not in gate_names:
            raise ValueError(f"{path}: growing_offset gate {growing.gate} is not a watched loss gate")
    if "block_envelope" in flags:
        raw_envelope = flags["block_envelope"]
        envelope = BlockEnvelope(
            _block_run(raw_envelope, "reference", path),
            _block_run(raw_envelope, "envelope", path),
            int(raw_envelope["block_iterations"]),
            int(raw_envelope["consecutive_blocks"]),
        )
    return WatchSpec(
        stop_on_non_finite_grad_norm=bool(stop.get("non_finite_grad_norm", False)),
        stop_on_non_finite_lm_loss=bool(stop.get("non_finite_lm_loss", False)),
        stop_on_nan_or_skipped_iterations=bool(stop.get("nan_or_skipped_iterations", False)),
        stop_on_rejected_result=bool(stop.get("rejected_result", False)),
        max_alloc_retries=int(stop["max_alloc_retries"]) if "max_alloc_retries" in stop else None,
        max_allocated_gb=float(stop["max_allocated_gb"]) if "max_allocated_gb" in stop else None,
        max_reserved_gb=float(stop["max_reserved_gb"]) if "max_reserved_gb" in stop else None,
        max_alloc_retries_rise=retries_rise,
        launch_settings=Path(_REPO_ROOT) / stop["launch_settings"] if "launch_settings" in stop else None,
        count_predictions=Path(_REPO_ROOT) / stop["count_prediction"] if "count_prediction" in stop else None,
        lm_loss_limits=tuple(_loss_limit(limit, path) for limit in stop.get("lm_loss_limits") or ()),
        lm_loss_trend=trend,
        lm_loss_segment_start_ratio=start_ratio,
        loss_gate_spec=Path(_REPO_ROOT) / gates["spec"] if "spec" in gates else None,
        loss_gates=gate_names,
        loss_spike=spike,
        growing_offset=growing,
        block_envelope=envelope,
        grad_norm_spikes=grad_spikes,
        alert_on_numa_host_pages=bool(alerts.get("numa_host_pages", False)),
    )


@dataclass(frozen=True)
class UnreadableLine:
    """An iteration, counts or peak-memory line that could not be parsed: the iteration it names (None for a
    peak-memory line), and why."""

    iteration: int | None
    reason: str


@dataclass(frozen=True)
class SegmentLog:
    """One segment's training log, read once: its iteration records, its token-masking counts, the hosts whose
    token-masking banner it holds, its peak-memory summaries, the iterations it saved and those it began to save,
    its nodes' ``[env-overrides]``
    lines as logged (parsed only by the launch-settings check, so a line that cannot be parsed leaves the other checks
    standing), the results the rerun state machine rejected, the iteration, counts and peak-memory lines that could
    not be parsed, and the NUMA reader's ALERT lines in log order."""

    path: Path
    records: list[IterationRecord]
    counts: list[TokenMaskingCountsRecord]
    hosts: tuple[str, ...]
    peak_memories: list[dict[str, float | int]]
    saves: list[int]
    save_starts: list[int]
    env_override_lines: list[str]
    rejected: list[RejectedResult]
    unreadable: list[UnreadableLine]
    numa_alerts: list[LoggedAlert]


def _read_segment(log: Path) -> SegmentLog:
    lines = read_log_lines(log)
    rejected = [
        RejectedResult(int(match["rank"]), match["node"], int(match["iteration"]) - 1, match["result"])
        for line in lines
        if (match := _REJECTED_RE.search(line))
    ]
    # Line by line, so a line that cannot be parsed is known by its iteration and does not hide the others.
    records, counts, peak_memories, unreadable = [], [], [], []
    for line in lines:
        try:
            records += parse_iteration_records([line])
            counts += parse_token_masking_counts([line])
            progress = parse_peak_memory_progress([line])
            peak = parse_peak_memory_across_ranks([line])
        except ValueError as error:
            unreadable.append(UnreadableLine(iteration_of(line), str(error)))
            continue
        peak_memories += progress
        if peak is not None:
            peak_memories.append(peak)
    return SegmentLog(
        log,
        records,
        counts,
        banner_hosts(lines, TOKEN_MASKING_TAG),
        peak_memories,
        [int(match.group(1)) for line in lines if (match := _SAVED_RE.search(line))],
        [int(match.group(1)) for line in lines if (match := _SAVING_RE.search(line))],
        env_override_lines(lines),
        rejected,
        unreadable,
        [alert for line in lines if (alert := logged_alert(line))],
    )


def read_segments(logs: list[Path] | tuple[Path, ...]) -> list[SegmentLog]:
    """Read each segment log once, in the stage's order, and drop from each what a later segment re-ran: its records,
    counts, saves, rejected results and unparseable iteration and counts lines at or after the first iteration any
    later segment has logged, and its peak-memory summaries and unparseable peak-memory lines once any later segment
    has logged an iteration (that run has been resumed past)."""
    segments = [_read_segment(log) for log in logs]
    kept: list[SegmentLog] = []
    resumed_at = math.inf
    for segment in reversed(segments):
        kept.append(
            replace(
                segment,
                records=[r for r in segment.records if r.iteration < resumed_at],
                counts=[c for c in segment.counts if c.iteration < resumed_at],
                saves=[s for s in segment.saves if s < resumed_at],
                save_starts=[s for s in segment.save_starts if s < resumed_at],
                rejected=[r for r in segment.rejected if r.iteration < resumed_at],
                peak_memories=segment.peak_memories if resumed_at == math.inf else [],
                unreadable=[
                    line
                    for line in segment.unreadable
                    if (resumed_at == math.inf if line.iteration is None else line.iteration < resumed_at)
                ],
            )
        )
        if segment.records:
            resumed_at = min(resumed_at, min(r.iteration for r in segment.records))
    return kept[::-1]


def activity_line(segments: list[SegmentLog]) -> str | None:
    """The newest segment's activity, for the stage guard's stall rule: the last iteration it logged and that line's
    timestamp, and whether it began a save at or after that iteration, still in progress or finished. The time since
    that line includes such a save. None for no segment."""
    if not segments:
        return None
    newest = segments[-1]
    if not newest.records:
        return f"ACTIVITY {newest.path.name}: no iteration logged"
    last = newest.records[-1]
    if last.timestamp is None:
        return f"ACTIVITY {newest.path.name}: last iteration {last.iteration} logged at no time"
    began = [start for start in newest.save_starts if start >= last.iteration]
    save = ""
    if began:
        save = "; save finished" if all(start in newest.saves for start in began) else "; save in progress"
    return f"ACTIVITY {newest.path.name}: last iteration {last.iteration} logged {last.timestamp}{save}"


def latest_records(segments: list[SegmentLog]) -> list[IterationRecord]:
    """Every iteration's latest record across the stage's segments, in iteration order."""
    latest: dict[int, IterationRecord] = {}
    for segment in segments:
        for record in segment.records:
            latest[record.iteration] = record
    return [latest[iteration] for iteration in sorted(latest)]


def _save_note(segments: list[SegmentLog], first_bad: int) -> str:
    """Where the latest save stands relative to the first bad iteration."""
    saves = [save for segment in segments for save in segment.saves]
    if not saves:
        return "no save yet"
    latest = max(saves)
    if latest < first_bad:
        return f"latest save iteration {latest}, before it"
    before = [save for save in saves if save < first_bad]
    resume = f"resume from iteration {max(before)}" if before else "no earlier save: restart from scratch"
    return f"latest save iteration {latest} holds the bad step's weights; {resume}"


def launch_settings_differences(expected: dict[str, str], logged: dict[str, str]) -> list[str]:
    """How one ``[env-overrides]`` line differs from the stage's launch settings: each key missing, different or
    extra."""
    differences = [f"{key} missing (expected {value})" for key, value in expected.items() if key not in logged]
    differences += [
        f"{key}={logged[key]} (expected {value})"
        for key, value in expected.items()
        if key in logged and logged[key] != value
    ]
    differences += [f"{key}={value} extra" for key, value in logged.items() if key not in expected]
    return differences


def launch_settings_stops(settings: Path, segments: list[SegmentLog]) -> list[str]:
    """A stop line for every segment that has logged an iteration without logging exactly the stage's launch
    settings on every node, naming where the latest save stands against the segment's first iteration.

    Raises ValueError on a settings file the launcher refuses, or an ``[env-overrides]`` field that is not KEY=value.
    """
    expected = dict(entry.split("=", 1) for entry in env_override_entries(settings))
    stops = []
    for segment in segments:
        if not segment.records:
            continue
        logged = parse_env_override_lines(segment.env_override_lines)
        if expected and not logged:
            differences = ["no [env-overrides] line"]
        else:
            differences = sorted({d for line in logged for d in launch_settings_differences(expected, line)})
        if differences:
            note = _save_note(segments, min(r.iteration for r in segment.records))
            stops.append(f"{segment.path.name}: trained without {settings.name}: {'; '.join(differences)}; {note}")
    return stops


def rejected_result_stop(segments: list[SegmentLog]) -> str | None:
    """A stop line for the earliest iteration at which a rank's result was rejected, naming the first rank to report
    it, how many ranks did, and where the latest save stands."""
    rejected = [r for segment in segments for r in segment.rejected]
    if not rejected:
        return None
    first_iteration = min(r.iteration for r in rejected)
    at_first = [r for r in rejected if r.iteration == first_iteration]
    first = at_first[0]
    ranks = len({r.rank for r in at_first})
    return (
        f"rank {first.rank} on {first.node} rejected a result at iteration {first_iteration} "
        f"({ranks} rank{'s' if ranks != 1 else ''} in all): {first.result}; {_save_note(segments, first_iteration)}"
    )


def _lm_loss_problem(record: IterationRecord) -> str | None:
    if record.lm_loss is None:
        return "logged no lm loss"
    if not math.isfinite(record.lm_loss):
        return f"logged a non-finite lm loss ({record.lm_loss})"
    return None


def non_finite_grad_norm_stops(segments: list[SegmentLog], records: list[IterationRecord]) -> list[str]:
    """A stop line for the first iteration whose grad norm is inf or nan."""
    bad = [r for r in records if r.grad_norm is not None and not math.isfinite(r.grad_norm)]
    if not bad:
        return []
    note = _save_note(segments, bad[0].iteration)
    return [f"non-finite grad norm at iteration {bad[0].iteration} ({bad[0].grad_norm}); {note}"]


def non_finite_lm_loss_stops(segments: list[SegmentLog], records: list[IterationRecord]) -> list[str]:
    """A stop line for the first iteration whose lm loss is inf or nan, or absent from its line."""
    bad = [(r, problem) for r in records if (problem := _lm_loss_problem(r))]
    if not bad:
        return []
    record, problem = bad[0]
    return [f"iteration {record.iteration} {problem}; {_save_note(segments, record.iteration)}"]


def nan_or_skipped_stops(segments: list[SegmentLog], records: list[IterationRecord]) -> list[str]:
    """A stop line for the first iteration line that counts a nan or skipped iteration."""
    counted = [r for r in records if r.nan_total > 0 or r.skipped_total > 0]
    if not counted:
        return []
    record = counted[0]
    return [
        f"iteration {record.iteration} counts {record.nan_total} nan and {record.skipped_total} skipped "
        f"iterations; {_save_note(segments, record.iteration)}"
    ]


# The peak-memory summary fields a watch spec can limit, and what each counts.
PEAK_MEMORY_LIMITS = {
    "max_alloc_retries": "allocator retries",
    "max_allocated_gb": "GB peak allocated memory",
    "max_reserved_gb": "GB peak reserved memory",
}


def peak_memory_stops(segments: list[SegmentLog], field: str, limit: float) -> list[str]:
    """A stop line for every peak-memory summary of a segment whose ``field`` (a key of ``PEAK_MEMORY_LIMITS``) is
    above ``limit``."""
    return [
        f"{segment.path.name}: {peak[field]} {PEAK_MEMORY_LIMITS[field]} on one rank, limit {limit:g}"
        for segment in segments
        for peak in segment.peak_memories
        if peak[field] > limit
    ]


def alloc_retries_rise_stops(segments: list[SegmentLog], rule: RetriesRise) -> list[str]:
    """A stop line for each segment with a peak-memory line whose ``max_alloc_retries`` exceeds that of the line
    ``rule.lines`` lines before it, or of the segment's first line while it has fewer, by ``rule.rise`` or more. The
    line names the first such line. Each segment counts its retries from 0, so no two segments' lines are compared."""
    stops = []
    for segment in segments:
        counts = [int(peak["max_alloc_retries"]) for peak in segment.peak_memories]
        for index, count in enumerate(counts):
            before = max(0, index - rule.lines)
            if count - counts[before] >= rule.rise:
                stops.append(
                    f"{segment.path.name}: max_alloc_retries rose by {count - counts[before]}, from {counts[before]} "
                    f"to {count}, over its peak-memory lines {before + 1} to {index + 1}; limit a rise of {rule.rise} "
                    f"over {rule.lines} lines"
                )
                break
    return stops


def numa_host_page_alerts(segments: list[SegmentLog]) -> list[str]:
    """One line per host and node, or per failed reading, that the NUMA reader alerted on in the newest segment's log,
    in the order of each one's first ALERT line: the count of its ALERT lines and the latest one."""
    if not segments:
        return []
    newest = segments[-1]
    by_subject: dict[str, list[LoggedAlert]] = {}
    for alert in newest.numa_alerts:
        by_subject.setdefault(alert.subject, []).append(alert)
    return [
        f"numa-host-pages {subject}: {len(alerts)} ALERT line(s) in {newest.path.name}, the latest: {alerts[-1].text}"
        for subject, alerts in by_subject.items()
    ]


def _comparable_counts(
    segment: SegmentLog, predictions: Path, predicted: dict[int, dict[str, int]]
) -> tuple[dict[int, TokenMaskingCountsRecord], list[str]]:
    """The counts of ``segment`` that have a prediction and one logged line each, by iteration, and a reason for each
    way the rest of its counts could not be compared."""
    printed = {record.iteration for record in segment.counts}
    logged: dict[int, TokenMaskingCountsRecord] = {}
    conflicting: set[int] = set()
    for record in segment.counts:
        if logged.setdefault(record.iteration, record) != record:
            conflicting.add(record.iteration)
    reasons = []
    if conflicting:
        reasons.append(
            f"{segment.path.name} prints two different counts lines for {len(conflicting)} iterations, "
            f"from {min(conflicting)}"
        )
    # The counts line goes through the logging handler and the iteration line through print, so a read may see a
    # segment's last iteration line before its counts line: that one iteration is not yet a missing line.
    iterations = {record.iteration for record in segment.records}
    missing = sorted(iterations - printed - {max(iterations, default=-1)})
    if missing:
        reasons.append(f"{segment.path.name} prints no counts line for {len(missing)} iterations, from {missing[0]}")
    unpredicted = sorted(set(logged) - conflicting - set(predicted))
    if unpredicted:
        reasons.append(
            f"{predictions} predicts no counts for {len(unpredicted)} iterations {segment.path.name} has logged, "
            f"from {unpredicted[0]}"
        )
    return {i: record for i, record in logged.items() if i not in conflicting and i in predicted}, reasons


def count_prediction_stops(predictions: Path, segments: list[SegmentLog]) -> list[str]:
    """A stop line for the first iteration whose logged token-masking counts are not the counts predicted for it,
    naming each count that differs, how many iterations differ in all, the nodes its segment trained on and where the
    latest save stands. A count that differs is a stop whatever else could not be compared, and the line then also
    names what was not.

    Raises ValueError, naming every reason, when no count differs and some could not be compared: a segment has logged
    an iteration the predictions do not cover, prints two different counts lines for one iteration, or has logged an
    iteration other than its last with no counts line. Also raises when the predictions cannot be read as one
    prediction.
    """
    _, predicted = read_predictions(predictions)
    differing: list[tuple[int, SegmentLog, list[str]]] = []
    not_compared: list[str] = []
    for segment in segments:
        comparable, reasons = _comparable_counts(segment, predictions, predicted)
        not_compared += reasons
        fields: dict[int, list[str]] = {}
        for iteration, field, ours, theirs in differing_counts(comparable, predicted):
            fields.setdefault(iteration, []).append(describe_count_difference(field, ours, theirs))
        differing += [(iteration, segment, described) for iteration, described in fields.items()]
    if not differing:
        if not_compared:
            raise ValueError("; ".join(not_compared))
        return []
    iteration, segment, described = min(differing, key=lambda item: item[0])
    nodes = f"trained on {', '.join(segment.hosts)}" if segment.hosts else "logged no token-masking banner"
    line = (
        f"iteration {iteration}: {'; '.join(described)} ({len(differing)} iteration(s) differ from the prediction "
        f"in all); {segment.path.name} {nodes}; {_save_note(segments, iteration)}"
    )
    return [line + f"; not compared: {'; '.join(not_compared)}" if not_compared else line]


def stop_checks(
    spec: WatchSpec, segments: list[SegmentLog], records: list[IterationRecord]
) -> dict[str, Callable[[], list[str]]]:
    """The spec's stop checks by their spec key, each returning one line per condition it finds to hold, naming
    where the condition first holds and where the latest save stands. Each is evaluated on its own, so one that
    cannot be evaluated leaves the others standing."""
    checks: dict[str, Callable[[], list[str]]] = {}
    if spec.stop_on_non_finite_grad_norm:
        checks["non_finite_grad_norm"] = lambda: non_finite_grad_norm_stops(segments, records)
    if spec.stop_on_non_finite_lm_loss:
        checks["non_finite_lm_loss"] = lambda: non_finite_lm_loss_stops(segments, records)
    if spec.stop_on_nan_or_skipped_iterations:
        checks["nan_or_skipped_iterations"] = lambda: nan_or_skipped_stops(segments, records)
    if spec.stop_on_rejected_result:
        checks["rejected_result"] = lambda: [stop for stop in (rejected_result_stop(segments),) if stop]
    for field in PEAK_MEMORY_LIMITS:
        limit = getattr(spec, field)
        if limit is not None:
            checks[field] = lambda field=field, limit=limit: peak_memory_stops(segments, field, limit)
    if spec.max_alloc_retries_rise is not None:
        checks["max_alloc_retries_rise"] = lambda: alloc_retries_rise_stops(segments, spec.max_alloc_retries_rise)
    if spec.launch_settings is not None:
        checks["launch_settings"] = lambda: launch_settings_stops(spec.launch_settings, segments)
    if spec.count_predictions is not None:
        checks["count_prediction"] = lambda: count_prediction_stops(spec.count_predictions, segments)
    if spec.grad_norm_spikes is not None:
        checks["grad_norm_spikes"] = lambda: unrecovered_spike_stops(segments, records, spec.grad_norm_spikes)
    for index, limit in enumerate(spec.lm_loss_limits):
        checks[f"lm_loss_limits[{index}]"] = lambda limit=limit: lm_loss_limit_stops(segments, records, limit)
    if spec.lm_loss_trend is not None:
        checks["lm_loss_trend"] = lambda: lm_loss_trend_stops(segments, records, spec.lm_loss_trend)
    if spec.lm_loss_segment_start_ratio is not None:
        checks["lm_loss_segment_start_ratio"] = lambda: lm_loss_segment_start_stops(
            segments, spec.lm_loss_segment_start_ratio
        )
    return checks


def stop_outcome(spec: WatchSpec, segments: list[SegmentLog]) -> tuple[str, list[str], list[str]]:
    """The stop checks' one outcome on a stage's segments, with one line per stop condition found and one per check
    that could not be evaluated: FAIL when any condition holds, otherwise NOT EVALUATED when a check raised or a
    segment holds an iteration, counts or peak-memory line that could not be parsed, otherwise PASS. Never raises on
    a check's failure, so a stop any check finds counts whatever another could not read."""
    records = latest_records(segments)
    stops, unevaluated = [], []
    for name, check in stop_checks(spec, segments, records).items():
        try:
            stops += check()
        except Exception as error:  # noqa: BLE001 - reported as NOT EVALUATED, never as a stop
            unevaluated.append(f"stop {name}: {_error(error)}")
    for segment in segments:
        if segment.unreadable:
            first = segment.unreadable[0]
            unevaluated.append(
                f"stops on {segment.path.name}: {len(segment.unreadable)} line(s) could not be parsed, "
                f"the first {'at iteration ' + str(first.iteration) if first.iteration is not None else 'a peak-memory summary'}: "
                f"{first.reason}"
            )
    return (FAIL if stops else NOT_EVALUATED if unevaluated else PASS), stops, unevaluated


_Item = TypeVar("_Item")


def against_trailing(
    items: list[tuple[_Item, float]], trailing: int, statistic: Callable[[Iterable[float]], float]
) -> list[tuple[_Item, float, float]]:
    """(item, value, ``statistic`` of the ``trailing`` values before it) for every item that has that many before it.
    ``items`` pairs each item with its value, in order, already filtered by the caller."""
    return [
        (item, value, statistic(earlier for _, earlier in items[index - trailing : index]))
        for index, (item, value) in enumerate(items)
        if index >= trailing
    ]


def rises_above_trailing_mean(records: list[IterationRecord], trailing: int) -> list[tuple[int, float, float]]:
    """(iteration, lm loss, mean of the ``trailing`` logged losses before it) for every iteration that has them."""
    losses = [(r.iteration, r.lm_loss) for r in records if r.lm_loss is not None]
    return against_trailing(losses, trailing, statistics.fmean)


def loss_spikes(spec: WatchSpec, records: list[IterationRecord]) -> list[str]:
    """Flag lines for every lm loss above the trailing mean by more than the spec's threshold."""
    if spec.loss_spike is None:
        return []
    return [
        f"loss spike at iteration {iteration}: {loss:.4f} against a trailing mean of {mean:.4f}"
        for iteration, loss, mean in rises_above_trailing_mean(records, spec.loss_spike.trailing_iterations)
        if loss - mean > spec.loss_spike.above_trailing_mean
    ]


def grad_norm_spikes(records: list[IterationRecord], rule: GradNormSpikes) -> list[tuple[IterationRecord, float]]:
    """Every iteration whose finite grad norm exceeds ``rule.ratio`` times the median of the finite grad norms of the
    ``rule.trailing_iterations`` logged iterations before it, with that multiple."""
    logged = [(r, r.grad_norm) for r in records if r.grad_norm is not None and math.isfinite(r.grad_norm)]
    return [
        (record, grad_norm / median if median else math.inf)
        for record, grad_norm, median in against_trailing(logged, rule.trailing_iterations, statistics.median)
        if grad_norm > rule.ratio * median
    ]


def trailing_mean_losses(
    records: list[IterationRecord], window: int, first_end: int, last_end: int
) -> list[tuple[int, float]]:
    """(iteration, the mean lm loss of the ``window`` iterations ending at it) for each iteration from ``first_end``
    to ``last_end``.

    Raises:
        ValueError: an iteration from ``first_end - window + 1`` to ``last_end`` is not logged exactly once, or logged
            no lm loss or a non-finite one.
    """
    span = window_records(records, (first_end - window + 1, last_end), "lm loss window")
    for record in span:
        if problem := _lm_loss_problem(record):
            raise ValueError(f"iteration {record.iteration} {problem}")
    losses = [record.lm_loss for record in span]
    return [
        (span[end].iteration, statistics.fmean(losses[end - window + 1 : end + 1]))
        for end in range(window - 1, len(span))
    ]


def _mean_lm_loss(records: list[IterationRecord], first: int, last: int) -> float:
    """The mean lm loss of iterations ``first`` to ``last``; raises as ``trailing_mean_losses`` does."""
    ((_, mean),) = trailing_mean_losses(records, last - first + 1, last, last)
    return mean


def lm_loss_limit_stops(segments: list[SegmentLog], records: list[IterationRecord], limit: LossLimit) -> list[str]:
    """A stop line for the first window of ``limit`` the logs cover whose mean lm loss is not below its bound. A
    window is checked once its last iteration is logged.

    Raises:
        ValueError: as ``trailing_mean_losses`` does, for an iteration of a checked window.
    """
    last = records[-1].iteration if records else 0
    if limit.last_end is not None:
        last = min(last, limit.last_end)
    if last < limit.first_end:
        return []
    for end, mean in trailing_mean_losses(records, limit.window_iterations, limit.first_end, last):
        if mean >= limit.below:
            first = end - limit.window_iterations + 1
            return [
                f"the mean lm loss of iterations {first} to {end} is {mean:.4f}, not below {limit.below}; "
                f"{_save_note(segments, first)}"
            ]
    return []


def lm_loss_trend_stops(segments: list[SegmentLog], records: list[IterationRecord], trend: LossTrend) -> list[str]:
    """A stop line once the mean lm loss of ``trend.window_iterations`` iterations stands more than
    ``trend.above_minimum`` over its lowest earlier value for ``trend.consecutive_iterations`` consecutive iterations.
    The means start at the stage's first full window.

    Raises:
        ValueError: as ``trailing_mean_losses`` does, for any logged iteration.
    """
    window = trend.window_iterations
    if len(records) < window:
        return []
    minimum, lowest_end, run_start = math.inf, 0, None
    for end, mean in trailing_mean_losses(records, window, records[0].iteration + window - 1, records[-1].iteration):
        if mean <= minimum + trend.above_minimum:
            run_start = None
        else:
            run_start = end if run_start is None else run_start
            if end - run_start + 1 == trend.consecutive_iterations:
                return [
                    f"the mean lm loss of {window} iterations stood more than {trend.above_minimum} above its lowest "
                    f"earlier value ({minimum:.4f}, iterations {lowest_end - window + 1} to {lowest_end}) at "
                    f"{trend.consecutive_iterations} consecutive iterations, {run_start} to {end}, reaching "
                    f"{mean:.4f}; {_save_note(segments, run_start - window + 1)}"
                ]
        if mean < minimum:
            minimum, lowest_end = mean, end
    return []


def lm_loss_segment_start_stops(segments: list[SegmentLog], rule: SegmentStartRatio) -> list[str]:
    """One stop line per segment with an lm loss above its bound.

    A segment's bound is ``rule.ratio`` times the median lm loss of its first ``rule.start_iterations`` iterations.
    The line names the first later iteration above the bound. Each segment holds only the records no later segment
    re-ran (``read_segments``), so a resumed segment starts at the iteration it resumed at. A segment with fewer logged
    iterations than ``rule.start_iterations`` is not checked. A later iteration without a finite lm loss is left to
    ``non_finite_lm_loss_stops``.

    Raises:
        ValueError: one of a segment's start iterations logged no lm loss or a non-finite one.
    """
    stops = []
    for segment in segments:
        start, rest = segment.records[: rule.start_iterations], segment.records[rule.start_iterations :]
        if len(start) < rule.start_iterations:
            continue
        for record in start:
            problem = _lm_loss_problem(record)
            if problem:
                raise ValueError(
                    f"{segment.path.name}: iteration {record.iteration} {problem}, so the segment's start level is "
                    "unknown"
                )
        level = statistics.median(record.lm_loss for record in start)
        bound = rule.ratio * level
        above = next((r for r in rest if _lm_loss_problem(r) is None and r.lm_loss > bound), None)
        if above is not None:
            stops.append(
                f"{segment.path.name}: the lm loss of iteration {above.iteration} is {above.lm_loss:.4f}, above "
                f"{rule.ratio:g} times {level:.4f}, the median lm loss of the segment's first {rule.start_iterations} "
                f"iterations ({start[0].iteration} to {start[-1].iteration}); {_save_note(segments, above.iteration)}"
            )
    return stops


def unrecovered_spike_stops(
    segments: list[SegmentLog], records: list[IterationRecord], rule: GradNormSpikes
) -> list[str]:
    """A stop line for every spike that is ``rule.recovery_iterations`` old and whose loss is still more than
    ``rule.recovery_above`` over its level before the spike. A spike that is not that old yet is not checked.

    Raises:
        ValueError: an iteration of a checked window is not logged exactly once, or logged no lm loss or a
            non-finite one.
    """
    last = records[-1].iteration if records else 0
    trailing, recovery = rule.trailing_iterations, rule.recovery_iterations
    stops = []
    for record, _ in grad_norm_spikes(records, rule):
        spike = record.iteration
        if spike + recovery > last:
            continue
        before = _mean_lm_loss(records, spike - trailing, spike - 1)
        after = _mean_lm_loss(records, spike + recovery - trailing + 1, spike + recovery)
        if after - before > rule.recovery_above:
            stops.append(
                f"grad norm spike at iteration {spike} has not recovered: the mean lm loss of iterations "
                f"{spike + recovery - trailing + 1} to {spike + recovery} is {after:.4f}, {after - before:+.4f} "
                f"against {before:.4f} before the spike (limit {rule.recovery_above}); "
                f"{_save_note(segments, spike)}"
            )
    return stops


def grad_norm_spike_report(
    records: list[IterationRecord], rule: GradNormSpikes | None
) -> tuple[list[str], list[str | None]]:
    """The spike count as a trend line, and one flag line per spike: its grad norm, how many times the median that is,
    its lm loss and, for a spike whose recovery is not checked yet, the iteration it is checked at."""
    if rule is None:
        return [], []
    last = records[-1].iteration if records else 0
    spikes = grad_norm_spikes(records, rule)
    flags: list[str | None] = []
    for record, multiple in spikes:
        due = record.iteration + rule.recovery_iterations
        loss = f"{record.lm_loss:.4f}" if record.lm_loss is not None else "not logged"
        pending = f"; its recovery is checked at iteration {due}" if due > last else ""
        flags.append(
            f"grad norm spike at iteration {record.iteration}: grad norm {record.grad_norm:.3f}, {multiple:.1f} times "
            f"the median of the previous {rule.trailing_iterations}, lm loss {loss}{pending}"
        )
    return [f"grad norm spikes: {len(spikes)} through iteration {last}"], flags


def covering_log(segments: list[SegmentLog], first: int, last: int) -> Path | None:
    """The last segment log that holds every iteration of [first, last], or None when no single log does."""
    for segment in reversed(segments):
        iterations = {r.iteration for r in segment.records}
        if all(iteration in iterations for iteration in range(first, last + 1)):
            return segment.path
    return None


DECIDED_REASON = "passed at an earlier check on this log"


def due_gates(
    spec: WatchSpec, segments: list[SegmentLog], last_iteration: int, decided: dict[str, Path]
) -> list[tuple[GateResult, Path | None]]:
    """Each watched loss gate whose range the logs have reached, with the one log that covers the range (None when
    none does), evaluated on that log unless ``decided`` maps the gate to that same log."""
    if spec.loss_gate_spec is None:
        return []
    gate_spec = load_gate_spec(spec.loss_gate_spec)
    results = []
    for name in spec.loss_gates:
        gate = gate_spec.gates[name]
        if last_iteration < gate.last:
            continue
        log = covering_log(segments, gate.first, gate.last)
        if log is None:
            reason = f"no single log covers iterations {gate.first}-{gate.last} (the range spans a restart)"
            results.append((GateResult(name, NOT_EVALUATED, reason, None), None))
        elif decided.get(name) == log:
            results.append((GateResult(name, PASS, DECIDED_REASON, None), log))
        else:
            results.append((evaluate_gate(gate_spec, name, log), log))
    return results


def parse_decided(values: list[str], spec: WatchSpec) -> dict[str, Path]:
    """The ``--decided GATE=LOG`` values as a mapping. Raises ValueError on a value without ``=`` or a gate the spec
    does not watch."""
    decided = {}
    for value in values:
        name, sep, log = value.partition("=")
        if not sep or name not in spec.loss_gates:
            raise ValueError(f"--decided {value!r} is not GATE=LOG for a watched gate {list(spec.loss_gates)}")
        decided[name] = Path(log)
    return decided


def _slope(xs: list[float], ys: list[float]) -> float:
    """The least-squares slope of ys on xs."""
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sum((x - mean_x) ** 2 for x in xs)


def gate_offsets(spec: WatchSpec, results: list[GateResult]) -> tuple[list[float], list[float]] | None:
    """The growing-offset gate's per-window lm-loss offsets from its references' mean and the windows' centres,
    or None until that gate has a report."""
    if spec.growing_offset is None:
        return None
    for result in results:
        if result.gate == spec.growing_offset.gate and result.report is not None:
            (loss,) = [band for band in result.report.metrics if band.metric == VERDICT_METRIC]
            return offsets_from_reference_mean(loss.windows, 0), [
                (band.first + band.last) / 2 for band in loss.windows
            ]
    return None


def offset_trend_line(gate: str, offsets: list[float], centres: list[float]) -> str:
    """The gate's offsets and their least-squares slope per 1000 iterations, as one line."""
    slope = _slope(centres, offsets) * 1000 if len(offsets) > 1 else 0.0
    series = ", ".join(f"{offset:+.4f}" for offset in offsets)
    return f"{gate}: offsets from the references' mean {series}; slope {slope:+.4f} per 1000 iterations"


def growing_offset_flag(rule: GrowingOffset, offsets: list[float]) -> str | None:
    """A flag line when the last windows' mean offset exceeds the first windows' by more than the rule allows."""
    if len(offsets) < 2 * rule.windows:
        return None
    rise = offset_rise(offsets, rule.windows)
    if rise <= rule.above:
        return None
    return f"{rule.gate}: the last {rule.windows} windows' offset is {rise:+.4f} above the first's"


def _block_losses(records: list[IterationRecord], block: int) -> dict[int, list[float]]:
    """The logged lm losses of each block of ``block`` iterations, by block number (from 1)."""
    by_block: dict[int, list[float]] = {}
    for record in records:
        if record.lm_loss is not None:
            by_block.setdefault((record.iteration - 1) // block + 1, []).append(record.lm_loss)
    return by_block


def _run_block(run: BlockRun, logged: dict[int, list[float]], block: int, size: int) -> tuple[list[float], str | None]:
    """One block's lm losses of a compared run, and its W&B run when the block is read from that run's history
    rather than the logs."""
    if block not in run.wandb_blocks:
        return logged.get(block, []), None
    first = (block - 1) * size + 1
    wandb_run = run.wandb_blocks[block]
    return list(fetch_wandb_history(wandb_run, (first, first + size - 1))[VERDICT_METRIC]), wandb_run


def block_comparisons(rule: BlockEnvelope, records: list[IterationRecord]) -> list[BlockComparison]:
    """Every block the candidate has logged in full, in order, compared where both runs cover it too."""
    size = rule.block_iterations
    candidate = _block_losses(records, size)
    full_blocks = sorted(number for number, losses in candidate.items() if len(losses) == size)
    if not full_blocks:
        return []
    runs = {"reference": rule.reference, "envelope run": rule.envelope}
    logged = {name: _block_losses(latest_records(read_segments(run.logs)), size) for name, run in runs.items()}
    comparisons = []
    for block in full_blocks:
        means, short, sources = {}, [], []
        for name, run in runs.items():
            try:
                losses, wandb_run = _run_block(run, logged[name], block, size)
            except Exception as error:  # noqa: BLE001 - a W&B read that cannot cover the block leaves it not compared
                short.append(f"the {name}'s W&B history: {type(error).__name__}: {error}")
                continue
            if len(losses) != size:
                short.append(f"the {name} logs {len(losses)} of {size} iterations")
                continue
            means[name] = statistics.fmean(losses)
            if wandb_run is not None:
                sources.append(f"{name} from wandb:{wandb_run}")
        if short:
            comparisons.append(BlockComparison(block, None, "; ".join(short), tuple(sources)))
            continue
        mine = statistics.fmean(candidate[block])
        offsets = (mine - means["reference"], means["envelope run"] - means["reference"])
        comparisons.append(BlockComparison(block, offsets, None, tuple(sources)))
    return comparisons


def _block_entry(comparison: BlockComparison) -> str:
    if comparison.offsets is None:
        return f"block {comparison.block}: not compared ({comparison.not_compared})"
    mine, theirs = comparison.offsets
    sources = f" ({', '.join(comparison.sources)})" if comparison.sources else ""
    return f"block {comparison.block}: {mine:+.4f} against {theirs:+.4f}{sources}"


def block_line(comparisons: list[BlockComparison]) -> str:
    """Every block's two offsets and the W&B runs any came from, or why it is not compared, as one line."""
    blocks = "; ".join(_block_entry(c) for c in comparisons)
    return f"blocks (candidate - reference against envelope - reference): {blocks}"


def envelope_flag(rule: BlockEnvelope, comparisons: list[BlockComparison]) -> str | None:
    """A flag line, naming the blocks and any W&B runs they came from, when the candidate is further from the
    reference than the envelope run in the rule's number of adjacent compared blocks."""
    run: list[BlockComparison] = []
    longest: list[BlockComparison] = []
    for c in comparisons:
        if c.offsets is None or abs(c.offsets[0]) <= abs(c.offsets[1]):
            run = []
        else:
            run = [*run, c] if run and c.block == run[-1].block + 1 else [c]
        longest = run if len(run) > len(longest) else longest
    if len(longest) < rule.consecutive_blocks:
        return None
    sources = "; ".join(f"block {c.block}: {', '.join(c.sources)}" for c in longest if c.sources)
    return (
        f"outside the envelope in {len(longest)} consecutive blocks of {rule.block_iterations} iterations: "
        f"blocks {longest[0].block}-{longest[-1].block}{f' ({sources})' if sources else ''}"
    )


def _error(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _report_lines(
    name: str, compute: Callable[[], tuple[list[str], list[str | None]]]
) -> tuple[list[str], list[str | None]]:
    """A report's trend and flag lines, or one line saying it could not be computed: a report never changes the
    exit status, so its failure is printed rather than raised."""
    try:
        return compute()
    except Exception as error:  # noqa: BLE001 - printed as its own line; a report never decides the outcome
        return [], [f"{name} not computed: {_error(error)}"]


def _offset_report(spec: WatchSpec, gates: list[GateResult]) -> tuple[list[str], list[str | None]]:
    offsets = gate_offsets(spec, gates)
    if offsets is None:
        return [], []
    return [offset_trend_line(spec.growing_offset.gate, *offsets)], [
        growing_offset_flag(spec.growing_offset, offsets[0])
    ]


def _envelope_report(spec: WatchSpec, records: list[IterationRecord]) -> tuple[list[str], list[str | None]]:
    if spec.block_envelope is None:
        return [], []
    comparisons = block_comparisons(spec.block_envelope, records)
    if not comparisons:
        return [], []
    return [block_line(comparisons)], [envelope_flag(spec.block_envelope, comparisons)]


def main(argv: list[str] | None = None) -> int:
    """Check the stage's logs against the spec, print every stop, gate outcome, trend, flag and alert, and return the
    exit status (see the module docstring for how a failure of the watch itself counts)."""
    parser = argparse.ArgumentParser(description="Check a training stage's logs against a watch spec.")
    parser.add_argument("--spec", type=Path, required=True, help="The watch spec YAML")
    parser.add_argument("--log", type=Path, action="append", required=True, help="A segment log; repeat, in order")
    parser.add_argument(
        "--decided",
        action="append",
        default=[],
        metavar="GATE=LOG",
        help="A watched loss gate an earlier check passed on LOG; repeat for each",
    )
    args = parser.parse_args(argv)
    # Exit status 1 is a stop, which cancels the run; nothing below may reach it by raising.
    try:
        spec = load_watch_spec(args.spec)
        decided = parse_decided(args.decided, spec)
        segments = read_segments(args.log)
    except Exception as error:  # noqa: BLE001 - reported as NOT EVALUATED, never as a stop
        print(f"NOT EVALUATED watch: {_error(error)}")
        return exit_status([NOT_EVALUATED])
    records = latest_records(segments)
    stops_outcome, stops, unevaluated = stop_outcome(spec, segments)
    for line in unevaluated:
        print(f"NOT EVALUATED {line}")
    try:
        due = due_gates(spec, segments, records[-1].iteration if records else 0, decided)
    except Exception as error:  # noqa: BLE001 - reported as NOT EVALUATED, never as a stop
        due = [(GateResult("loss gates", NOT_EVALUATED, _error(error), None), None)]
    gates = [result for result, _ in due]
    trends, flags = [], []
    for name, compute in (
        ("loss_spike", lambda: ([], list(loss_spikes(spec, records)))),
        ("grad_norm_spikes", lambda: grad_norm_spike_report(records, spec.grad_norm_spikes)),
        ("growing_offset", lambda: _offset_report(spec, gates)),
        ("block_envelope", lambda: _envelope_report(spec, records)),
    ):
        report_trends, report_flags = _report_lines(name, compute)
        trends += report_trends
        flags += report_flags
    for stop in stops:
        print(f"STOP {stop}")
    for result, log in due:
        reason = f" ({result.reason})" if result.reason else ""
        print(f"GATE {result.gate}: {result.outcome}{reason}{f' on {log}' if log is not None else ''}")
    for line in trends:
        print(f"TREND {line}")
    for flag in flags:
        if flag is not None:
            print(f"FLAG {flag}")
    if spec.alert_on_numa_host_pages:
        for alert in numa_host_page_alerts(segments):
            print(f"ALERT {alert}")
    passed = {result.gate for result in gates if result.outcome == PASS}
    if (activity := activity_line(segments)) is not None:
        print(activity)
    print(f"undecided gates: {', '.join(name for name in spec.loss_gates if name not in passed) or 'none'}")
    last = records[-1].iteration if records else None
    print(f"checked through iteration {last}: {len(stops)} stop conditions, {len(gates)} gates due")
    return exit_status([stops_outcome, *(result.outcome for result in gates)])


if __name__ == "__main__":
    sys.exit(main())
