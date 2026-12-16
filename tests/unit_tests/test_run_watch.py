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

"""Unit tests for scripts/telemetry/run_watch.py (a training stage's logs against a watch spec).

The runs are the real training-log excerpt of ``training_log_fixture.py``, rewritten with the loss-parity tests' own
helpers, so the watch reads the format the bridge prints; the peak-memory lines come from ``train_utils``'s own
formatter.
"""

import re
import shlex
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml
from scripts.data.predict_masked_counts import write_prediction
from scripts.telemetry import run_watch as rw
from scripts.telemetry.numa_host_pages import LINE_TAG

from megatron.bridge.training.token_masking.hook import TokenMaskingCounts
from megatron.bridge.training.utils.train_utils import (
    PEAK_MEMORY_PROGRESS_TAG,
    PEAK_MEMORY_TAG,
    format_peak_memory,
    summarise_peak_memory,
)
from pipeline.training import env_overrides
from tests.unit_tests.test_loss_parity import FakeRun, history_rows, install_fake_wandb, over, window_mean, write_run
from tests.unit_tests.test_numa_host_pages import logged_reader_lines
from tests.unit_tests.training_log_fixture import (
    FIXTURE,
    peak_memory_row,
    token_masking_banner,
    token_masking_counts_line,
)


STOPS = {
    "stop": {
        "non_finite_grad_norm": True,
        "non_finite_lm_loss": True,
        "nan_or_skipped_iterations": True,
        "rejected_result": True,
        "max_alloc_retries": 0,
    }
}


def write_watch(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "watch.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def drop_lm_loss(log: Path, iteration: int) -> Path:
    """Remove the lm loss field from one iteration's line, as the log prints a non-finite loss with the check off."""
    pattern = re.compile(rf"iteration\s+{iteration}/")
    lines = [
        re.sub(r"lm loss: [\dE.+-]+ \| ", "", line) if pattern.search(line) else line
        for line in log.read_text().splitlines()
    ]
    log.write_text("\n".join(lines) + "\n")
    return log


def append_line(log: Path, line: str) -> Path:
    log.write_text(log.read_text() + line + "\n")
    return log


def peak_memory_line(
    retries: int, allocated_gb: float = 72, reserved_gb: float = 85, tag: str = PEAK_MEMORY_TAG
) -> str:
    """The summary of two ranks: the second holds the largest peaks, ``allocated_gb`` and ``reserved_gb``. ``tag`` is
    the end-of-training line's unless a test asks for a progress line."""
    return format_peak_memory(
        summarise_peak_memory([peak_memory_row(70, 80, 0), peak_memory_row(allocated_gb, reserved_gb, retries)]),
        tag,
    )


def saved_line(iteration: int) -> str:
    return f"  successfully saved checkpoint from iteration {iteration:7d} to /scratch [ t 1/1, p 1/1 ]"


def saving_line(iteration: int) -> str:
    """The line Megatron prints when a save of ``iteration`` begins."""
    return f"saving checkpoint at iteration {iteration:7d} to /scratch in torch_dist format"


def env_overrides_line(rank: int, settings: dict[str, str]) -> str:
    """The line pipeline/training/env_overrides.py's log_env_overrides writes for one node (the round trip is tested beside it)."""
    values = " ".join(f"{key}={shlex.quote(value)}" for key, value in settings.items())
    return f"INFO:{env_overrides.logger.name}:[env-overrides] rank={rank} host=nid{rank:06d} {values}"


def prepend_lines(log: Path, lines: list[str]) -> Path:
    log.write_text("\n".join(lines) + "\n" + log.read_text())
    return log


def rejected_result_line(rank: int, iteration: int, value: str = "nan", kind: str = "NaN") -> str:
    """The error the rerun state machine raises when a fatal validation rejects a result with reruns disabled
    (megatron/core/rerun_state_machine.py), here for the gradient NaN/Inf check of param_and_grad_buffer.py, while
    ``iteration`` trains. Bridge seeds the machine's counter with the completed step count, one more than Megatron-Core
    expects, so the message names the iteration after the one that failed."""
    message = (
        f"found {kind} in local grad norm for bucket #0 in backward pass before data-parallel communication collective"
    )
    return (
        f"[rank{rank}]: RuntimeError: Rank {rank}, node nid{rank:06d}, device {rank % 4}, iteration {iteration + 1}: "
        f"Unexpected result {value} (message='{message}')"
    )


def set_lm_loss(log: Path, iteration: int, value: str) -> Path:
    """Print one iteration's lm loss as ``value``, as the log prints a non-finite loss (``INF``, ``NAN``)."""
    pattern = re.compile(rf"iteration\s+{iteration}/")
    lines = [
        re.sub(r"lm loss: [\dE.+-]+", f"lm loss: {value}", line) if pattern.search(line) else line
        for line in log.read_text().splitlines()
    ]
    log.write_text("\n".join(lines) + "\n")
    return log


def run(spec: Path, logs: list[Path], capsys, *extra: str) -> tuple[int, str]:
    status = rw.main(["--spec", str(spec), *[arg for log in logs for arg in ("--log", str(log))], *extra])
    return status, capsys.readouterr().out


# --------------------------------------------------------------------------------------
# Stop conditions
# --------------------------------------------------------------------------------------


def test_a_clean_stage_passes_and_says_how_far_it_checked(tmp_path, capsys):
    status, out = run(write_watch(tmp_path, STOPS), [write_run(tmp_path, "seg1")], capsys)
    assert status == 0
    assert "STOP" not in out and "checked through iteration 60: 0 stop conditions, 0 gates due" in out


def test_a_non_finite_grad_norm_stops_the_stage_at_its_first_iteration(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", grad_scale={33: float("inf"), 34: float("nan")})
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1 and "STOP non-finite grad norm at iteration 33 (inf); no save yet" in out


def test_an_iteration_without_lm_loss_stops_the_stage(tmp_path, capsys):
    """With the loss NaN check off, a missing field is how the log shows a NaN loss."""
    log = drop_lm_loss(write_run(tmp_path, "seg1"), 34)
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1 and "STOP iteration 34 logged no lm loss" in out


def test_an_infinite_lm_loss_stops_the_stage(tmp_path, capsys):
    """An infinite loss is printed (``INF``), not left out, so it parses as a value."""
    log = set_lm_loss(write_run(tmp_path, "seg1"), 34, "INF")
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1 and "STOP iteration 34 logged a non-finite lm loss (inf)" in out


@pytest.mark.parametrize("counter", ["nan", "skipped"])
def test_an_iteration_counted_as_nan_or_skipped_stops_the_stage(tmp_path, capsys, counter):
    log = write_run(tmp_path, "seg1", **{counter: {34: 1}})
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1 and f"STOP iteration 34 counts {1 if counter == 'nan' else 0} nan and " in out


@pytest.mark.parametrize(
    "saves, note",
    [
        ([20], "latest save iteration 20, before it"),
        ([20, 40], "latest save iteration 40 holds the bad step's weights; resume from iteration 20"),
        ([40], "latest save iteration 40 holds the bad step's weights; no earlier save: restart from scratch"),
    ],
)
def test_a_stop_says_whether_the_latest_save_holds_the_bad_step(tmp_path, capsys, saves, note):
    """A save written after the first bad step holds its weights, so the stage resumes from the save before it."""
    log = write_run(tmp_path, "seg1", grad_scale={33: float("inf")})
    for save in saves:
        append_line(log, saved_line(save))
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1 and f"STOP non-finite grad norm at iteration 33 (inf); {note}" in out


def test_a_segment_resumed_past_no_longer_stops_on_its_allocator_retries(tmp_path, capsys):
    """The resumed segment trains on; the retries were the stopped run's, and the operator resumed past them."""
    first = append_line(write_run(tmp_path, "seg1", drop=set(range(41, 61))), peak_memory_line(3))
    second = write_run(tmp_path, "seg2", drop=set(range(1, 41)))
    status, out = run(write_watch(tmp_path, STOPS), [first, second], capsys)
    assert status == 0 and "STOP" not in out


def test_every_peak_memory_summary_of_a_segment_counts(tmp_path, capsys):
    """Two summaries in one log are both read, and retries in either stop the stage."""
    log = append_line(append_line(write_run(tmp_path, "seg1"), peak_memory_line(0)), peak_memory_line(3))
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1 and "STOP seg1.out: 3 allocator retries on one rank, limit 0" in out


def malformed(log: Path, iteration: int) -> Path:
    """The log with one iteration line missing a required field."""
    lines = log.read_text().splitlines(keepends=True)
    (index,) = [i for i, line in enumerate(lines) if f"iteration {iteration:8d}/" in line]
    lines[index] = lines[index].replace("elapsed time per iteration (ms)", "elapsed time (ms)")
    log.write_text("".join(lines))
    return log


def test_an_iteration_line_that_cannot_be_parsed_leaves_the_stops_not_evaluated(tmp_path, capsys):
    """The stops cannot pass over an iteration they never read."""
    log = malformed(write_run(tmp_path, "seg1"), 12)
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 2
    assert "NOT EVALUATED stops on seg1.out: 1 line(s) could not be parsed, the first at iteration 12:" in out


def test_a_stop_elsewhere_still_stops_beside_a_line_that_cannot_be_parsed(tmp_path, capsys):
    log = malformed(write_run(tmp_path, "seg1", grad_scale={33: float("inf")}), 12)
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1 and "STOP non-finite grad norm at iteration 33" in out


def test_a_line_that_cannot_be_parsed_in_a_superseded_tail_is_dropped(tmp_path, capsys):
    """A later segment re-ran that iteration and logged it whole."""
    first = malformed(write_run(tmp_path, "seg1", drop=set(range(51, 61))), 45)
    second = write_run(tmp_path, "seg2", drop=set(range(1, 41)))
    status, out = run(write_watch(tmp_path, STOPS), [first, second], capsys)
    assert status == 0 and "NOT EVALUATED" not in out


@pytest.mark.parametrize("retries, status", [(0, 0), (3, 1)])
def test_allocator_retries_over_the_limit_stop_the_stage(tmp_path, capsys, retries, status):
    log = append_line(write_run(tmp_path, "seg1"), peak_memory_line(retries))
    got_status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert got_status == status
    assert ("STOP seg1" in out and "3 allocator retries on one rank, limit 0" in out) == (retries > 0)


MEMORY_STOPS = {"stop": {**STOPS["stop"], "max_allocated_gb": 93, "max_reserved_gb": 99}}


@pytest.mark.parametrize(
    "allocated_gb, reserved_gb, stop",
    [
        (93, 99, None),
        (93.4, 95, "STOP seg1.out: 93.4 GB peak allocated memory on one rank, limit 93"),
        (90, 99.2, "STOP seg1.out: 99.2 GB peak reserved memory on one rank, limit 99"),
    ],
    ids=["at-the-limits", "allocated-over", "reserved-over"],
)
def test_peak_memory_over_a_limit_stops_the_stage(tmp_path, capsys, allocated_gb, reserved_gb, stop):
    """A peak equal to its limit passes: the limits are the largest values the stage may reach."""
    log = append_line(write_run(tmp_path, "seg1"), peak_memory_line(0, allocated_gb, reserved_gb))
    status, out = run(write_watch(tmp_path, MEMORY_STOPS), [log], capsys)
    if stop is None:
        assert status == 0 and "STOP" not in out
    else:
        assert status == 1 and stop in out


def test_a_progress_line_over_a_limit_stops_a_run_that_has_not_ended(tmp_path, capsys):
    """The run is cut off from an end-of-training line: only the lines it logged on the way can stop it."""
    log = write_run(tmp_path, "seg1")
    append_line(log, peak_memory_line(0, allocated_gb=92, tag=PEAK_MEMORY_PROGRESS_TAG))
    append_line(log, peak_memory_line(0, allocated_gb=93.4, tag=PEAK_MEMORY_PROGRESS_TAG))
    status, out = run(write_watch(tmp_path, MEMORY_STOPS), [log], capsys)
    assert status == 1 and "STOP seg1.out: 93.4 GB peak allocated memory on one rank, limit 93" in out


def test_progress_lines_within_the_limits_beside_an_end_of_training_line_pass(tmp_path, capsys):
    log = write_run(tmp_path, "seg1")
    for gb in (80, 90):
        append_line(log, peak_memory_line(0, allocated_gb=gb, tag=PEAK_MEMORY_PROGRESS_TAG))
    append_line(log, peak_memory_line(0, allocated_gb=90))
    status, out = run(write_watch(tmp_path, MEMORY_STOPS), [log], capsys)
    assert status == 0 and "STOP" not in out


def test_a_peak_memory_limit_left_out_of_the_spec_is_not_checked(tmp_path, capsys):
    log = append_line(write_run(tmp_path, "seg1"), peak_memory_line(0, allocated_gb=101, reserved_gb=102))
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 0 and "STOP" not in out


def test_the_spec_reads_the_peak_memory_limits(tmp_path):
    spec = rw.load_watch_spec(write_watch(tmp_path, MEMORY_STOPS))
    assert (spec.max_allocated_gb, spec.max_reserved_gb) == (93.0, 99.0)
    spec = rw.load_watch_spec(write_watch(tmp_path, STOPS))
    assert (spec.max_allocated_gb, spec.max_reserved_gb) == (None, None)


def test_a_resumed_segment_supersedes_the_iterations_it_re_logs(tmp_path, capsys):
    """A segment resuming from a checkpoint before a bad step re-runs it; the latest record of an iteration counts."""
    first = write_run(tmp_path, "seg1", grad_scale={59: float("inf")}, drop={60})
    second = write_run(tmp_path, "seg2")
    status, out = run(write_watch(tmp_path, STOPS), [first, second], capsys)
    assert status == 0 and "STOP" not in out


def test_a_partial_resume_drops_the_earlier_segments_records_from_its_first_iteration(tmp_path, capsys):
    """A segment resuming from a save has re-logged only the iterations it has reached so far; the earlier segment's
    records past the resume point belong to a superseded run, and must neither stop the resumed one nor count as
    how far the stage has trained."""
    first = append_line(write_run(tmp_path, "seg1", grad_scale={50: float("inf")}), saved_line(40))
    second = write_run(tmp_path, "seg2", drop=set(range(1, 41)) | set(range(56, 61)))
    status, out = run(write_watch(tmp_path, STOPS), [first, second], capsys)
    assert status == 0 and "STOP" not in out
    assert "checked through iteration 55" in out


def test_a_stop_after_a_resume_ignores_the_saves_the_resume_superseded(tmp_path, capsys):
    first = write_run(tmp_path, "seg1")
    for save in (20, 50):
        append_line(first, saved_line(save))
    second = write_run(tmp_path, "seg2", grad_scale={33: float("inf")}, drop=set(range(1, 21)))
    status, out = run(write_watch(tmp_path, STOPS), [first, second], capsys)
    assert (
        status == 1 and "STOP non-finite grad norm at iteration 33 (inf); latest save iteration 20, before it" in out
    )


# --------------------------------------------------------------------------------------
# A run ended by a rejected result
# --------------------------------------------------------------------------------------


def test_a_rejected_result_that_ended_the_run_stops_the_stage(tmp_path, capsys):
    """With the gradient NaN check on, a non-finite gradient ends the run before that iteration's line is written."""
    log = append_line(write_run(tmp_path, "seg1", drop=set(range(41, 61))), saved_line(20))
    for rank, value, kind in ((3, "nan", "NaN"), (1, "inf", "Inf"), (3, "nan", "NaN")):
        append_line(log, rejected_result_line(rank, 41, value, kind))
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1
    assert (
        "STOP rank 3 on nid000003 rejected a result at iteration 41 (2 ranks in all): Unexpected result nan "
        "(message='found NaN in local grad norm for bucket #0 in backward pass before data-parallel communication "
        "collective'); latest save iteration 20, before it"
    ) in out


def test_a_rejected_result_is_reported_at_the_iteration_that_failed(tmp_path, capsys):
    """The run logged iterations 1-40 and failed training 41, which the message calls iteration 42."""
    log = append_line(write_run(tmp_path, "seg1", drop=set(range(41, 61))), rejected_result_line(0, 41))
    assert "iteration 42: Unexpected result" in log.read_text()
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 1 and "rejected a result at iteration 41 (1 rank in all)" in out
    assert "iteration 42" not in out.split("Unexpected result")[0]


def test_a_resume_from_before_a_rejected_result_supersedes_it(tmp_path, capsys):
    first = append_line(write_run(tmp_path, "seg1", drop=set(range(41, 61))), rejected_result_line(3, 41))
    second = write_run(tmp_path, "seg2", drop=set(range(1, 21)) | set(range(31, 61)))
    status, out = run(write_watch(tmp_path, STOPS), [first, second], capsys)
    assert status == 0 and "STOP" not in out


def test_a_successor_that_has_not_trained_does_not_supersede_a_rejected_result(tmp_path, capsys):
    """A successor queued behind the failed segment starts on its own; until it logs an iteration, the stop stands."""
    first = append_line(write_run(tmp_path, "seg1", drop=set(range(41, 61))), rejected_result_line(3, 41))
    starting = tmp_path / "seg2.out"
    starting.write_text("[probe] starting\n")
    status, out = run(write_watch(tmp_path, STOPS), [first, starting], capsys)
    assert status == 1 and "STOP rank 3 on nid000003 rejected a result at iteration 41" in out


# --------------------------------------------------------------------------------------
# A watch that cannot run
# --------------------------------------------------------------------------------------


def test_a_half_written_last_line_of_a_live_log_is_not_read(tmp_path, capsys):
    log = write_run(tmp_path, "seg1")
    (line,) = [line for line in log.read_text().splitlines() if re.search(r"iteration\s+60/", line)]
    log.write_text(log.read_text() + re.sub(r"iteration\s+60/", "iteration       61/", line)[: len(line) // 2])
    status, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert status == 0 and "checked through iteration 60" in out


def test_a_watch_that_cannot_read_its_logs_is_not_evaluated_rather_than_a_stop(tmp_path, capsys):
    """Exit status 1 cancels the run, so a failure of the watch itself must not read as a stop."""
    status, out = run(write_watch(tmp_path, STOPS), [tmp_path / "missing.out"], capsys)
    assert status == 2 and re.search(r"NOT EVALUATED watch: FileNotFoundError: .*missing\.out", out)


def test_a_flag_that_cannot_be_computed_is_reported_and_leaves_the_status(tmp_path, capsys):
    spec = envelope_watch(tmp_path, 0.02)
    (tmp_path / "broad.out").unlink()
    status, out = run(spec, [write_run(tmp_path, "seg1")], capsys)
    assert status == 0 and re.search(r"FLAG block_envelope not computed: FileNotFoundError: .*broad\.out", out)


# --------------------------------------------------------------------------------------
# Loss spikes
# --------------------------------------------------------------------------------------


def test_a_loss_spike_is_flagged_without_stopping(tmp_path, capsys):
    spec = write_watch(tmp_path, {"flags": {"loss_spike": {"above_trailing_mean": 0.1, "trailing_iterations": 10}}})
    status, out = run(spec, [write_run(tmp_path, "seg1", loss_offset={40: 0.5})], capsys)
    assert status == 0
    assert re.search(r"FLAG loss spike at iteration 40: [\d.]+ against a trailing mean of [\d.]+", out)


def test_the_rise_above_the_trailing_mean_is_measured_on_logged_losses(tmp_path):
    def rise_at_40(run: Path) -> float:
        records = rw.latest_records(rw.read_segments([run]))
        (rise,) = [loss - mean for it, loss, mean in rw.rises_above_trailing_mean(records, 10) if it == 40]
        return rise

    unmodified = rise_at_40(write_run(tmp_path, "seg1"))
    assert rise_at_40(write_run(tmp_path, "seg2", loss_offset={40: 0.5})) - unmodified == pytest.approx(0.5, abs=1e-5)


# --------------------------------------------------------------------------------------
# Grad-norm spikes
# --------------------------------------------------------------------------------------

# The fixture logs 60 iterations, so the windows are short: a spike at 30 is compared at iteration 45 with the means of
# iterations 36 to 45 and 20 to 29.
SPIKE_RULE = {"ratio": 10, "trailing_iterations": 10, "recovery_iterations": 15, "recovery_above": 0.1}


def spike_watch(tmp_path: Path, **changes) -> Path:
    return write_watch(tmp_path, {"grad_norm_spikes": {**SPIKE_RULE, **changes}})


def test_every_grad_norm_spike_is_reported_with_its_grad_norm_and_loss(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", grad_scale={30: 50.0, 45: 50.0})
    status, out = run(spike_watch(tmp_path), [log], capsys)
    assert status == 0
    assert "TREND grad norm spikes: 2 through iteration 60" in out
    for iteration in (30, 45):
        assert re.search(
            rf"^FLAG grad norm spike at iteration {iteration}: grad norm [\d.]+, [\d.]+ times the median of the "
            r"previous 10, lm loss [\d.]+$",
            out,
            re.MULTILINE,
        )
    assert "STOP" not in out


def test_a_stage_without_a_spike_reports_a_count_of_none(tmp_path, capsys):
    status, out = run(spike_watch(tmp_path), [write_run(tmp_path, "seg1")], capsys)
    assert status == 0
    assert "TREND grad norm spikes: 0 through iteration 60" in out and "FLAG" not in out


def test_the_ratio_decides_what_a_spike_is(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", grad_scale={30: 50.0})
    _, out = run(spike_watch(tmp_path, ratio=1000), [log], capsys)
    assert "TREND grad norm spikes: 0 through iteration 60" in out


def test_a_spike_is_measured_against_the_median_of_the_iterations_before_it():
    records = rw.latest_records(rw.read_segments([FIXTURE]))
    rule = rw.GradNormSpikes(ratio=10, trailing_iterations=10, recovery_iterations=15, recovery_above=0.1)
    assert rw.grad_norm_spikes(records, rule) == []
    quiet = [replace(r, grad_norm=1.0) for r in records]
    quiet[30] = replace(quiet[30], grad_norm=10.5)
    quiet[40] = replace(quiet[40], grad_norm=9.5)
    assert [(r.iteration, multiple) for r, multiple in rw.grad_norm_spikes(quiet, rule)] == [
        (quiet[30].iteration, pytest.approx(10.5))
    ]


def test_a_spike_whose_loss_has_not_recovered_stops_the_stage(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", grad_scale={30: 50.0}, loss_offset=over(31, 60, 5.0))
    status, out = run(spike_watch(tmp_path), [log], capsys)
    assert status == 1
    assert re.search(
        r"^STOP grad norm spike at iteration 30 has not recovered: the mean lm loss of iterations 36 to 45 is "
        r"[\d.]+, \+[\d.]+ against [\d.]+ before the spike \(limit 0.1\); ",
        out,
        re.MULTILINE,
    )


def test_a_spike_is_not_checked_before_it_is_old_enough(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", grad_scale={55: 50.0}, loss_offset=over(56, 60, 5.0))
    status, out = run(spike_watch(tmp_path), [log], capsys)
    assert status == 0
    assert "STOP" not in out and "lm loss " in out and "; its recovery is checked at iteration 70" in out


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (
            lambda tmp_path: drop_lm_loss(write_run(tmp_path, "seg1", grad_scale={30: 50.0}), 25),
            "iteration 25 logged no lm loss",
        ),
        (
            lambda tmp_path: set_lm_loss(write_run(tmp_path, "seg1", grad_scale={30: 50.0}), 25, "NAN"),
            r"iteration 25 logged a non-finite lm loss \(nan\)",
        ),
        (
            lambda tmp_path: write_run(tmp_path, "seg1", grad_scale={30: 50.0}, drop={25}),
            r"every iteration must be logged exactly once; missing \[25\]",
        ),
    ],
    ids=["no loss", "non-finite loss", "iteration not logged"],
)
def test_a_spike_whose_window_misses_a_loss_leaves_the_stage_not_evaluated(tmp_path, capsys, damage, message):
    status, out = run(spike_watch(tmp_path), [damage(tmp_path)], capsys)
    assert status == 2
    assert re.search(rf"NOT EVALUATED stop grad_norm_spikes: ValueError: .*{message}", out)


# --------------------------------------------------------------------------------------
# The newest segment's activity
# --------------------------------------------------------------------------------------


def last_timestamp(log: Path) -> str:
    return rw.read_segments([log])[0].records[-1].timestamp


def test_the_watch_reports_when_the_newest_segment_logged_its_last_iteration(tmp_path, capsys):
    first, newest = write_run(tmp_path, "seg1"), write_run(tmp_path, "seg2", drop=set(range(41, 61)))
    _, out = run(write_watch(tmp_path, STOPS), [first, newest], capsys)
    assert f"ACTIVITY seg2.out: last iteration 40 logged {last_timestamp(newest)}\n" in out


def test_a_save_begun_after_the_last_iteration_is_reported_in_progress_then_finished(tmp_path, capsys):
    """The time since the last iteration line includes the save until the next iteration is logged, finished or
    not."""
    log = append_line(write_run(tmp_path, "seg1"), saving_line(60))
    _, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert f"ACTIVITY seg1.out: last iteration 60 logged {last_timestamp(log)}; save in progress\n" in out
    _, out = run(write_watch(tmp_path, STOPS), [append_line(log, saved_line(60))], capsys)
    assert f"ACTIVITY seg1.out: last iteration 60 logged {last_timestamp(log)}; save finished\n" in out


def test_a_save_before_the_last_iteration_is_not_reported(tmp_path, capsys):
    log = write_run(tmp_path, "seg1")
    lines = log.read_text().splitlines()
    at = next(index for index, line in enumerate(lines) if "iteration       60/" in line)
    log.write_text("\n".join([*lines[:at], saving_line(59), saved_line(59), *lines[at:]]) + "\n")
    _, out = run(write_watch(tmp_path, STOPS), [log], capsys)
    assert f"ACTIVITY seg1.out: last iteration 60 logged {last_timestamp(log)}\n" in out


def test_a_newest_segment_that_has_logged_no_iteration_says_so(tmp_path, capsys):
    newest = write_run(tmp_path, "seg2", drop=set(range(1, 61)))
    _, out = run(write_watch(tmp_path, STOPS), [write_run(tmp_path, "seg1"), newest], capsys)
    assert "ACTIVITY seg2.out: no iteration logged\n" in out


# --------------------------------------------------------------------------------------
# Limits on the mean lm loss
# --------------------------------------------------------------------------------------

# The fixture's loss falls from 12.2 to 6.4, so its 10-iteration means are above 8 until about iteration 23 and below
# it after.
LIMIT = {"window_iterations": 10, "first_end": 40, "below": 8.0}


def limits_watch(tmp_path: Path, *limits: dict) -> Path:
    return write_watch(tmp_path, {"stop": {"lm_loss_limits": list(limits)}})


def test_the_trailing_means_are_the_means_of_the_windows_ending_at_each_iteration():
    records = rw.latest_records(rw.read_segments([FIXTURE]))
    losses = {r.iteration: r.lm_loss for r in records}
    means = rw.trailing_mean_losses(records, 10, 40, 60)
    assert [end for end, _ in means] == list(range(40, 61))
    assert means[0][1] == pytest.approx(window_mean(losses, 31, 40))
    assert means[-1][1] == pytest.approx(window_mean(losses, 51, 60))


def test_a_stage_whose_means_stay_below_the_limit_passes(tmp_path, capsys):
    status, out = run(limits_watch(tmp_path, LIMIT), [write_run(tmp_path, "seg1")], capsys)
    assert status == 0 and "STOP" not in out


def test_the_first_window_whose_mean_is_not_below_the_limit_stops_the_stage(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", loss_offset={50: 20.0})
    status, out = run(limits_watch(tmp_path, LIMIT), [log], capsys)
    assert status == 1
    assert re.search(
        r"^STOP the mean lm loss of iterations 41 to 50 is [\d.]+, not below 8.0; no save yet$", out, re.MULTILINE
    )
    assert out.count("STOP the mean lm loss") == 1


def test_only_windows_ending_from_the_first_end_to_the_last_are_checked(tmp_path, capsys):
    raised = write_run(tmp_path, "seg1", loss_offset={50: 20.0})
    early = {**LIMIT, "first_end": 20}
    assert run(limits_watch(tmp_path, early), [write_run(tmp_path, "seg2")], capsys)[0] == 1
    before = {**LIMIT, "first_end": 30, "last_end": 49}
    assert run(limits_watch(tmp_path, before), [raised], capsys)[0] == 0
    after = {**LIMIT, "first_end": 51, "last_end": 60}
    assert run(limits_watch(tmp_path, after), [raised], capsys)[0] == 1


def test_a_window_is_checked_once_every_iteration_of_it_is_logged(tmp_path, capsys):
    at_60 = {**LIMIT, "first_end": 60, "last_end": 60, "below": 6.0}
    status, _ = run(limits_watch(tmp_path, at_60), [write_run(tmp_path, "seg1", drop=set(range(56, 61)))], capsys)
    assert status == 0
    status, out = run(limits_watch(tmp_path, at_60), [write_run(tmp_path, "seg2")], capsys)
    assert status == 1 and "STOP the mean lm loss of iterations 51 to 60 is " in out


def test_each_limit_is_its_own_stop_check(tmp_path, capsys):
    broken = {**LIMIT, "first_end": 30, "last_end": 30}
    log = drop_lm_loss(write_run(tmp_path, "seg1", loss_offset={50: 20.0}), 25)
    status, out = run(limits_watch(tmp_path, broken, LIMIT), [log], capsys)
    assert status == 1
    assert "NOT EVALUATED stop lm_loss_limits[0]: ValueError: iteration 25 logged no lm loss" in out
    assert "STOP the mean lm loss of iterations 41 to 50 is " in out


# --------------------------------------------------------------------------------------
# A trend in the mean lm loss
# --------------------------------------------------------------------------------------

# None of the fixture's 5-iteration means stands more than 0.1 above the lowest before it. Raising the losses of
# iterations 41 to 60 by 2 lifts every mean ending from 41 on more than 0.1 above the lowest, which ends at 40.
TREND = {"window_iterations": 5, "above_minimum": 0.1, "consecutive_iterations": 10}


def trend_watch(tmp_path: Path, **changes) -> Path:
    return write_watch(tmp_path, {"stop": {"lm_loss_trend": {**TREND, **changes}}})


def test_a_falling_loss_never_trips_the_trend(tmp_path, capsys):
    status, out = run(trend_watch(tmp_path), [write_run(tmp_path, "seg1")], capsys)
    assert status == 0 and "STOP" not in out


def test_a_mean_that_stays_above_its_running_minimum_stops_the_stage(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", loss_offset=over(41, 60, 2.0))
    status, out = run(trend_watch(tmp_path), [log], capsys)
    assert status == 1
    assert re.search(
        r"^STOP the mean lm loss of 5 iterations stood more than 0.1 above its lowest earlier value \([\d.]+, "
        r"iterations 36 to 40\) at 10 consecutive iterations, 41 to 50, reaching [\d.]+; no save yet$",
        out,
        re.MULTILINE,
    )


def test_a_rise_shorter_than_the_consecutive_iterations_does_not_stop(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", loss_offset=over(41, 60, 2.0))
    assert run(trend_watch(tmp_path, consecutive_iterations=21), [log], capsys)[0] == 0


def test_a_mean_back_within_the_bound_starts_the_count_again(tmp_path, capsys):
    # The means stand above the bound at 41 to 49 and 51 to 60, runs of 9 and 10.
    log = write_run(tmp_path, "seg1", loss_offset={**over(41, 45, 3.0), **over(51, 60, 3.0)})
    assert run(trend_watch(tmp_path, consecutive_iterations=11), [log], capsys)[0] == 0
    assert run(trend_watch(tmp_path, consecutive_iterations=10), [log], capsys)[0] == 1


def test_a_trend_whose_window_misses_a_loss_leaves_the_stage_not_evaluated(tmp_path, capsys):
    status, out = run(trend_watch(tmp_path), [write_run(tmp_path, "seg1", drop={25})], capsys)
    assert status == 2
    assert re.search(r"NOT EVALUATED stop lm_loss_trend: ValueError: .*missing \[25\]", out)


SETTINGS = {"ISAMBARD_FP32_SSM_STATE": "0", "ISAMBARD_CUDA_MAX_CONNECTIONS": "32"}


@pytest.fixture()
def settings_watch(tmp_path) -> Path:
    """A watch spec whose launch settings are a .env file of SETTINGS, written where the spec resolves it."""
    env = tmp_path / "stage.env"
    env.write_text("# the stage's settings\n" + "".join(f"{key}={value}\n" for key, value in SETTINGS.items()))
    return write_watch(tmp_path, {"stop": {"launch_settings": str(env)}})


def test_segments_that_logged_exactly_the_launch_settings_pass(tmp_path, capsys, settings_watch):
    logs = [
        prepend_lines(write_run(tmp_path, f"seg{n}"), [env_overrides_line(r, SETTINGS) for r in (0, 4)])
        for n in (1, 2)
    ]
    status, out = run(settings_watch, logs, capsys)
    assert status == 0 and "STOP" not in out


@pytest.mark.parametrize(
    "logged, difference",
    [
        (None, "no [env-overrides] line"),
        ({"ISAMBARD_FP32_SSM_STATE": "0"}, "ISAMBARD_CUDA_MAX_CONNECTIONS missing (expected 32)"),
        ({**SETTINGS, "ISAMBARD_FP32_SSM_STATE": "checkpoint"}, "ISAMBARD_FP32_SSM_STATE=checkpoint (expected 0)"),
        ({**SETTINGS, "TRAIN_X": "1"}, "TRAIN_X=1 extra"),
    ],
)
def test_a_segment_that_trained_without_exactly_the_launch_settings_stops(
    tmp_path, capsys, settings_watch, logged, difference
):
    seg1 = prepend_lines(write_run(tmp_path, "seg1"), [env_overrides_line(0, SETTINGS)])
    seg2 = write_run(tmp_path, "seg2")
    if logged is not None:
        seg2 = prepend_lines(seg2, [env_overrides_line(0, SETTINGS), env_overrides_line(4, logged)])
    status, out = run(settings_watch, [seg1, seg2], capsys)
    assert status == 1
    assert f"STOP seg2.out: trained without stage.env: {difference}" in out
    assert "STOP seg1.out" not in out


def test_a_segment_that_has_not_reached_its_first_iteration_is_not_judged(tmp_path, capsys, settings_watch):
    starting = tmp_path / "seg2.out"
    starting.write_text("[probe] starting\n")
    seg1 = prepend_lines(write_run(tmp_path, "seg1"), [env_overrides_line(0, SETTINGS)])
    status, out = run(settings_watch, [seg1, starting], capsys)
    assert status == 0 and "STOP" not in out


def test_a_launch_settings_stop_says_whether_a_save_came_after_the_segment_began(tmp_path, capsys, settings_watch):
    """A save written by a segment launched without the settings was trained in another posture."""
    seg1 = prepend_lines(write_run(tmp_path, "seg1", drop=set(range(31, 61))), [env_overrides_line(0, SETTINGS)])
    append_line(seg1, saved_line(20))
    seg2 = append_line(write_run(tmp_path, "seg2", drop=set(range(1, 21))), saved_line(40))
    status, out = run(settings_watch, [seg1, seg2], capsys)
    assert status == 1
    assert (
        "STOP seg2.out: trained without stage.env: no [env-overrides] line; latest save iteration 40 holds the bad "
        "step's weights; resume from iteration 20"
    ) in out


def test_launch_settings_the_launcher_refuses_leave_the_stops_not_evaluated(tmp_path, capsys):
    env = tmp_path / "stage.env"
    env.write_text("NOT A SETTING\n")
    spec = write_watch(tmp_path, {"stop": {"launch_settings": str(env)}})
    status, out = run(spec, [write_run(tmp_path, "seg1")], capsys)
    assert status == 2 and re.search(r"NOT EVALUATED stop launch_settings: ValueError: .*the launcher refuses", out)


MALFORMED_ENV_OVERRIDES = f"INFO:{env_overrides.logger.name}:[env-overrides] rank=0 host=nid000000 NOT_A_SETTING"


def test_an_env_overrides_line_that_cannot_be_parsed_leaves_only_the_settings_check_unevaluated(
    settings_watch, tmp_path, capsys
):
    log = prepend_lines(write_run(tmp_path, "seg1"), [MALFORMED_ENV_OVERRIDES])
    status, out = run(settings_watch, [log], capsys)
    assert status == 2
    assert "NOT EVALUATED stop launch_settings: ValueError: env-overrides field is not KEY=value" in out
    assert "checked through iteration 60" in out


def test_a_stop_still_stops_beside_an_env_overrides_line_that_cannot_be_parsed(tmp_path, capsys):
    """One unreadable line must not blind the watch to a non-finite gradient."""
    env = tmp_path / "stage.env"
    env.write_text("\n".join(f"{key}={value}" for key, value in SETTINGS.items()) + "\n")
    spec = write_watch(tmp_path, {"stop": {**STOPS["stop"], "launch_settings": str(env)}})
    log = prepend_lines(write_run(tmp_path, "seg1", grad_scale={33: float("inf")}), [MALFORMED_ENV_OVERRIDES])
    status, out = run(spec, [log], capsys)
    assert status == 1
    assert "STOP non-finite grad norm at iteration 33 (inf)" in out
    assert "NOT EVALUATED stop launch_settings" in out


# --------------------------------------------------------------------------------------
# The lm loss against its segment's start
# --------------------------------------------------------------------------------------

# The fixture's first three losses are 12.19820, 12.19759 and 11.82711 (median 12.19759, so a bound of 36.59277 at a
# ratio of 3). A segment resuming at iteration 41 starts at 6.971948, 6.938251 and 6.875891 (median 6.938251, a bound
# of 20.81475). Iteration 40 logs 6.992506 and iteration 50 logs 6.681113.
SEGMENT_START = {"ratio": 3.0, "start_iterations": 3}


def segment_start_watch(tmp_path: Path, **changes) -> Path:
    return write_watch(tmp_path, {"stop": {"lm_loss_segment_start_ratio": {**SEGMENT_START, **changes}}})


def test_a_loss_within_the_ratio_of_its_segments_start_passes(tmp_path, capsys):
    status, out = run(segment_start_watch(tmp_path), [write_run(tmp_path, "seg1")], capsys)
    assert status == 0 and "STOP" not in out


def test_a_loss_above_the_ratio_of_its_segments_start_stops_the_stage(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", loss_offset={40: 30.0, 45: 30.0})
    status, out = run(segment_start_watch(tmp_path), [log], capsys)
    assert status == 1
    assert (
        "STOP seg1.out: the lm loss of iteration 40 is 36.9925, above 3 times 12.1976, the median lm loss of the "
        "segment's first 3 iterations (1 to 3); no save yet"
    ) in out
    assert out.count("STOP seg1.out") == 1


def test_a_resumed_segment_is_measured_against_its_own_start(tmp_path, capsys):
    """21.68 at iteration 50 is over three times the resumed segment's start (20.81) and under three times the
    run's start (36.59)."""
    first = append_line(write_run(tmp_path, "seg1"), saved_line(40))
    second = write_run(tmp_path, "seg2", drop=set(range(1, 41)), loss_offset={50: 15.0})
    status, out = run(segment_start_watch(tmp_path), [first, second], capsys)
    assert status == 1
    assert (
        "STOP seg2.out: the lm loss of iteration 50 is 21.6811, above 3 times 6.9383, the median lm loss of the "
        "segment's first 3 iterations (41 to 43); latest save iteration 40, before it"
    ) in out
    assert "STOP seg1.out" not in out


def test_the_ratio_and_the_start_window_come_from_the_spec(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", loss_offset={40: 30.0})
    status, _ = run(segment_start_watch(tmp_path, ratio=4.0), [log], capsys)
    assert status == 0
    # Over the first 5 iterations the median is 11.82711, so 36.99 at iteration 40 is above 3 times it (35.48) too,
    # and the window's last iteration is named.
    status, out = run(segment_start_watch(tmp_path, start_iterations=5), [log], capsys)
    assert status == 1 and "the median lm loss of the segment's first 5 iterations (1 to 5)" in out


def test_a_segment_is_not_checked_before_it_has_logged_its_start_window(tmp_path, capsys):
    log = write_run(tmp_path, "seg1", drop=set(range(3, 61)))
    status, out = run(segment_start_watch(tmp_path), [log], capsys)
    assert status == 0 and "STOP" not in out and "NOT EVALUATED" not in out


def test_a_start_iteration_without_a_finite_loss_leaves_the_rule_not_evaluated(tmp_path, capsys):
    log = drop_lm_loss(write_run(tmp_path, "seg1", loss_offset={40: 30.0}), 2)
    status, out = run(segment_start_watch(tmp_path), [log], capsys)
    assert "STOP seg1.out" not in out
    assert (
        "NOT EVALUATED stop lm_loss_segment_start_ratio: ValueError: seg1.out: iteration 2 logged no lm loss, so the "
        "segment's start level is unknown"
    ) in out


def test_a_later_non_finite_loss_is_left_to_the_non_finite_rule(tmp_path, capsys):
    log = set_lm_loss(write_run(tmp_path, "seg1"), 30, "INF")
    status, out = run(segment_start_watch(tmp_path), [log], capsys)
    assert status == 0 and "STOP" not in out


@pytest.mark.parametrize(
    "rule, error",
    [
        ({**SEGMENT_START, "window": 3}, ValueError),
        ({"ratio": 3.0}, KeyError),
        ({**SEGMENT_START, "ratio": 1.0}, ValueError),
        ({**SEGMENT_START, "start_iterations": 0}, ValueError),
    ],
)
def test_the_spec_refuses_a_malformed_segment_start_rule(tmp_path, rule, error):
    with pytest.raises(error):
        rw.load_watch_spec(write_watch(tmp_path, {"stop": {"lm_loss_segment_start_ratio": rule}}))


# --------------------------------------------------------------------------------------
# Loss gates and the offset trend
# --------------------------------------------------------------------------------------


@pytest.fixture()
def gated(tmp_path) -> Path:
    """A watch spec on gate G of a loss-gate spec over two reference runs 0.01 apart, in 20-iteration windows."""
    refs = {"a": write_run(tmp_path, "ref_a"), "b": write_run(tmp_path, "ref_b", loss_offset=over(1, 60, 0.01))}
    gate_spec = tmp_path / "gate.yaml"
    gate_spec.write_text(
        yaml.safe_dump(
            {
                "wandb": False,
                "references": {name: str(path) for name, path in refs.items()},
                "gates": {"G": {"references": ["a", "b"], "iterations": [1, 60], "window": 20, "lm_loss_delta": 0.01}},
            }
        )
    )
    watch = {
        "loss_gates": {"spec": str(gate_spec), "gates": ["G"]},
        "flags": {"growing_offset": {"gate": "G", "windows": 1, "above": 0.004}},
    }
    return write_watch(tmp_path, watch)


def test_a_gate_is_evaluated_once_the_log_covers_it(tmp_path, capsys, gated):
    log = write_run(tmp_path, "seg1", loss_offset=over(1, 60, 0.005))
    status, out = run(gated, [log], capsys)
    assert status == 0 and f"GATE G: PASS on {log}\n" in out and "undecided gates: none" in out


def test_a_gate_not_yet_passed_is_named_undecided(tmp_path, capsys, gated):
    status, out = run(gated, [write_run(tmp_path, "seg1", drop=set(range(41, 61)))], capsys)
    assert status == 0 and "undecided gates: G\n" in out


def test_a_gate_passed_on_a_log_is_not_evaluated_again_on_that_log(tmp_path, capsys, gated):
    """Its range is fixed, so a reference that can no longer be read (W&B down, say) cannot unsettle it."""
    log = write_run(tmp_path, "seg1", loss_offset=over(1, 60, 0.005))
    (tmp_path / "ref_a.out").unlink()
    status, out = run(gated, [log], capsys, "--decided", f"G={log}")
    assert status == 0
    assert f"GATE G: PASS (passed at an earlier check on this log) on {log}" in out
    assert "undecided gates: none" in out


def test_a_decided_gate_is_evaluated_anew_once_another_log_covers_it(tmp_path, capsys, gated):
    """A segment restarted from scratch re-runs the gate's whole range: the earlier decision was on another run."""
    first = write_run(tmp_path, "seg1", loss_offset=over(1, 60, 0.005))
    second = write_run(tmp_path, "seg2", loss_offset=over(41, 60, 0.05))
    status, out = run(gated, [first, second], capsys, "--decided", f"G={first}")
    assert status == 1 and f"GATE G: FAIL on {second}" in out and "undecided gates: G" in out


@pytest.mark.parametrize("value", ["H=/x.out", "G"])
def test_a_decided_value_that_names_no_watched_gate_leaves_the_watch_unevaluated(tmp_path, capsys, gated, value):
    status, out = run(gated, [write_run(tmp_path, "seg1")], capsys, "--decided", value)
    assert status == 2 and "NOT EVALUATED watch: ValueError: --decided" in out


def test_a_gate_the_logs_have_not_reached_is_not_due(tmp_path, capsys, gated):
    status, out = run(gated, [write_run(tmp_path, "seg1", drop=set(range(41, 61)))], capsys)
    assert status == 0 and "GATE" not in out and "0 gates due" in out


def test_a_failing_gate_fails_the_check(tmp_path, capsys, gated):
    status, out = run(gated, [write_run(tmp_path, "seg1", loss_offset=over(41, 60, 0.05))], capsys)
    assert status == 1 and "GATE G: FAIL" in out


def test_a_gate_whose_range_spans_a_restart_is_not_evaluated(tmp_path, capsys, gated):
    first = write_run(tmp_path, "seg1", drop=set(range(31, 61)))
    second = write_run(tmp_path, "seg2", drop=set(range(1, 31)))
    status, out = run(gated, [first, second], capsys)
    assert status == 2 and "GATE G: NOT EVALUATED (no single log covers iterations 1-60" in out


def test_a_gate_is_not_evaluated_on_a_segment_a_resume_superseded(tmp_path, capsys, gated):
    """The first segment logged the whole range, but a resume re-ran its tail: the range now spans a restart."""
    first = write_run(tmp_path, "seg1", loss_offset=over(41, 60, 0.05))
    second = write_run(tmp_path, "seg2", drop=set(range(1, 41)))
    status, out = run(gated, [first, second], capsys)
    assert status == 2 and "GATE G: NOT EVALUATED (no single log covers iterations 1-60" in out


def test_the_offsets_and_their_slope_are_printed_once_the_gate_has_run(tmp_path, capsys, gated):
    status, out = run(gated, [write_run(tmp_path, "seg1", loss_offset=over(1, 60, 0.004))], capsys)
    assert status == 0
    assert re.search(
        r"TREND G: offsets from the references' mean -0\.0010, -0\.0010, -0\.0010; slope [+-]0\.0000", out
    )


def test_an_offset_risen_by_more_than_the_rule_allows_is_flagged(tmp_path, capsys, gated):
    offsets = {**over(1, 20, -0.004), **over(21, 40, 0.0), **over(41, 60, 0.004)}
    status, out = run(gated, [write_run(tmp_path, "seg1", loss_offset=offsets)], capsys)
    assert status == 0 and "FLAG G: the last 1 windows' offset is +0.0080 above the first's" in out


def test_a_steady_offset_is_not_flagged(tmp_path, capsys, gated):
    status, out = run(gated, [write_run(tmp_path, "seg1", loss_offset=over(1, 60, 0.004))], capsys)
    assert status == 0 and "FLAG" not in out


# --------------------------------------------------------------------------------------
# The block envelope
# --------------------------------------------------------------------------------------


WANDB_REFERENCE = "geodesic/megatron_training/ref"


def envelope_watch(
    tmp_path: Path,
    envelope_offset: float,
    reference_drop: set[int] | None = None,
    reference_wandb_blocks: dict[int, str] | None = None,
) -> Path:
    """A watch spec whose reference run is the fixture (without the ``reference_drop`` iterations, and with the
    ``reference_wandb_blocks`` read from W&B) and whose envelope run sits ``envelope_offset`` above it, in
    20-iteration blocks, two consecutive blocks outside to flag."""
    reference = {"logs": [str(write_run(tmp_path, "baseline", drop=reference_drop))]}
    if reference_wandb_blocks is not None:
        reference["wandb_blocks"] = reference_wandb_blocks
    envelope = {"logs": [str(write_run(tmp_path, "broad", loss_offset=over(1, 60, envelope_offset)))]}
    rule = {"reference": reference, "envelope": envelope, "block_iterations": 20, "consecutive_blocks": 2}
    return write_watch(tmp_path, {"flags": {"block_envelope": rule}})


def test_a_candidate_within_the_envelope_is_reported_not_flagged(tmp_path, capsys):
    spec = envelope_watch(tmp_path, 0.02)
    status, out = run(spec, [write_run(tmp_path, "seg1", loss_offset=over(1, 60, -0.01))], capsys)
    assert status == 0 and "FLAG" not in out
    assert "TREND blocks (candidate - reference against envelope - reference): block 1: -0.0100 against +0.0200" in out


def test_two_consecutive_blocks_outside_the_envelope_are_flagged(tmp_path, capsys):
    spec = envelope_watch(tmp_path, 0.02)
    offsets = {**over(1, 20, 0.01), **over(21, 60, 0.03)}
    status, out = run(spec, [write_run(tmp_path, "seg1", loss_offset=offsets)], capsys)
    assert status == 0 and "FLAG outside the envelope in 2 consecutive blocks of 20 iterations" in out


def test_a_candidate_below_the_reference_by_more_than_the_envelope_is_flagged(tmp_path, capsys):
    """The envelope is a distance from the reference, so a candidate outside it on the low side is flagged too."""
    spec = envelope_watch(tmp_path, 0.02)
    status, out = run(spec, [write_run(tmp_path, "seg1", loss_offset=over(21, 60, -0.03))], capsys)
    assert status == 0 and "FLAG outside the envelope in 2 consecutive blocks of 20 iterations: blocks 2-3" in out


def test_one_block_outside_the_envelope_is_not_flagged(tmp_path, capsys):
    spec = envelope_watch(tmp_path, 0.02)
    offsets = {**over(1, 20, 0.03), **over(21, 60, 0.01)}
    status, out = run(spec, [write_run(tmp_path, "seg1", loss_offset=offsets)], capsys)
    assert status == 0 and "FLAG" not in out


def test_an_incomplete_block_is_not_compared(tmp_path, capsys):
    spec = envelope_watch(tmp_path, 0.02)
    status, out = run(spec, [write_run(tmp_path, "seg1", drop=set(range(51, 61)))], capsys)
    assert "block 3" not in out and "block 2:" in out


def test_a_block_the_reference_does_not_cover_is_reported_as_not_compared(tmp_path, capsys):
    spec = envelope_watch(tmp_path, 0.02, reference_drop=set(range(25, 41)))
    status, out = run(spec, [write_run(tmp_path, "seg1")], capsys)
    assert "block 2: not compared (the reference logs 4 of 20 iterations)" in out
    assert "block 1: +0.0000 against +0.0200" in out and "block 3: +0.0000 against +0.0200" in out


def test_blocks_on_either_side_of_one_not_compared_are_not_consecutive(tmp_path, capsys):
    spec = envelope_watch(tmp_path, 0.02, reference_drop=set(range(21, 41)))
    status, out = run(spec, [write_run(tmp_path, "seg1", loss_offset=over(1, 60, 0.03))], capsys)
    assert status == 0 and "FLAG" not in out


# The W&B client is test_loss_parity's fake: the real one reads W&B's service, which unit tests must not depend on.


def test_a_block_read_from_wandb_names_its_source(tmp_path, capsys, monkeypatch):
    install_fake_wandb(monkeypatch, history_rows(21, 40))
    spec = envelope_watch(tmp_path, 0.02, set(range(21, 41)), {2: WANDB_REFERENCE})
    status, out = run(spec, [write_run(tmp_path, "seg1")], capsys)
    assert f"block 2: -0.0000 against +0.0200 (reference from wandb:{WANDB_REFERENCE})" in out
    assert "block 1: +0.0000 against +0.0200;" in out
    assert [(r["min_step"], r["max_step"]) for r in FakeRun.requests] == [(21, 41)]


def test_a_wandb_block_its_history_does_not_cover_is_not_compared(tmp_path, capsys, monkeypatch):
    install_fake_wandb(monkeypatch, history_rows(21, 39))
    spec = envelope_watch(tmp_path, 0.02, set(range(21, 41)), {2: WANDB_REFERENCE})
    status, out = run(spec, [write_run(tmp_path, "seg1")], capsys)
    assert re.search(r"block 2: not compared \(the reference's W&B history: ValueError: .*missing \[40\]", out)


def test_a_flag_names_its_blocks_and_where_each_came_from(tmp_path, capsys, monkeypatch):
    install_fake_wandb(monkeypatch, history_rows(21, 40))
    spec = envelope_watch(tmp_path, 0.02, set(range(21, 41)), {2: WANDB_REFERENCE})
    status, out = run(spec, [write_run(tmp_path, "seg1", loss_offset=over(21, 60, 0.03))], capsys)
    assert status == 0
    assert (
        "FLAG outside the envelope in 2 consecutive blocks of 20 iterations: blocks 2-3 "
        f"(block 2: reference from wandb:{WANDB_REFERENCE})"
    ) in out


# --------------------------------------------------------------------------------------
# The spec
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, error, message",
    [
        ({"stops": {}}, ValueError, "unknown sections"),
        ({"stop": {"nan": True}}, ValueError, "unknown stop keys"),
        ({"flags": {"spike": {}}}, ValueError, "unknown flags keys"),
        ({"flags": {"loss_spike": {"above_trailing_mean": 0.1}}}, KeyError, "trailing_iterations"),
        ({"grad_norm_spikes": {"ratio": 10}}, KeyError, "trailing_iterations"),
        ({"grad_norm_spikes": {**SPIKE_RULE, "window": 5}}, ValueError, "unknown grad_norm_spikes keys"),
        ({"stop": {"lm_loss_limits": [{**LIMIT, "last": 50}]}}, ValueError, "unknown stop.lm_loss_limits keys"),
        ({"stop": {"lm_loss_limits": [{"window_iterations": 10, "first_end": 40}]}}, KeyError, "below"),
        (
            {"stop": {"lm_loss_limits": [{**LIMIT, "last_end": 39}]}},
            ValueError,
            "lm_loss_limits last_end 39 is before first_end 40",
        ),
        ({"stop": {"lm_loss_trend": {**TREND, "until": 50}}}, ValueError, "unknown stop.lm_loss_trend keys"),
        ({"stop": {"lm_loss_trend": {"window_iterations": 5}}}, KeyError, "above_minimum"),
        (
            {"grad_norm_spikes": {**SPIKE_RULE, "trailing_iterations": 20, "recovery_iterations": 15}},
            ValueError,
            "recovery_iterations 15 is below trailing_iterations 20",
        ),
        (
            {
                "flags": {
                    "block_envelope": {
                        "reference": {"logs": ["a.out"], "wandb": {}},
                        "envelope": {"logs": ["b.out"]},
                        "block_iterations": 20,
                        "consecutive_blocks": 2,
                    }
                }
            },
            ValueError,
            "unknown block_envelope.reference keys",
        ),
        (
            {
                "loss_gates": {"spec": "x.yaml", "gates": ["L1"]},
                "flags": {"growing_offset": {"gate": "L2", "windows": 3, "above": 0.01}},
            },
            ValueError,
            "not a watched loss gate",
        ),
    ],
)
def test_a_spec_that_cannot_be_watched_as_written_is_refused(tmp_path, raw, error, message):
    with pytest.raises(error, match=message):
        rw.load_watch_spec(write_watch(tmp_path, raw))


# --------------------------------------------------------------------------------------
# The count-prediction stop
# --------------------------------------------------------------------------------------

POSITIONS = 2_097_152
PREDICTION_INPUTS = {"config": "stage.yaml", "gpus": 64}
SEGMENT_HOSTS = ("nid000001", "nid000002")


def data_counts(iteration: int, **edits: int) -> TokenMaskingCounts:
    """A run that measures an id and masks nothing: a listed count that varies with the iteration, every position
    trainable."""
    listed = 450_000 + iteration
    counts = dict(
        listed=listed,
        listed_trainable=listed,
        masked=0,
        trained_listed=listed,
        trainable=POSITIONS,
        positions=POSITIONS,
    )
    return TokenMaskingCounts(**{**counts, **edits})


def write_predictions(directory: Path, ranges: list[tuple[int, int]], **inputs) -> Path:
    """The stage's counts as the predictor's own writer writes them, one file per range of iterations."""
    for first, last in ranges:
        write_prediction(
            directory / f"{first}-{last}.jsonl",
            {**PREDICTION_INPUTS, **inputs, "iterations": [first, last]},
            ((iteration, data_counts(iteration)) for iteration in range(first, last + 1)),
        )
    return directory


def with_counts(
    log: Path,
    iterations,
    edits: dict[int, dict[str, int]] | None = None,
    unreadable: frozenset[int] = frozenset(),
    banners: bool = True,
) -> Path:
    """Give a segment log its nodes' token-masking banners (unless ``banners`` is False) and a counts line for each
    of ``iterations``, those of ``unreadable`` with a count that is not an integer."""
    if banners:
        prepend_lines(
            log, [token_masking_banner(False, [500], host, 4 * index) for index, host in enumerate(SEGMENT_HOSTS)]
        )
    for iteration in iterations:
        counts = data_counts(iteration, **(edits or {}).get(iteration, {}))
        line = token_masking_counts_line(iteration, **asdict(counts))
        if iteration in unreadable:
            assert f" positions={POSITIONS}" in line
            line = line.replace(f" positions={POSITIONS}", " positions=lots")
        append_line(log, line)
    return log


def counts_watch(tmp_path: Path, predictions: Path) -> Path:
    return write_watch(tmp_path, {"stop": {**STOPS["stop"], "count_prediction": str(predictions)}})


def test_a_stage_whose_counts_equal_their_prediction_passes(tmp_path, capsys):
    predictions = write_predictions(tmp_path / "predicted", [(1, 30), (31, 60)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61))
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 0 and "STOP" not in out and "NOT EVALUATED" not in out


def test_a_count_that_differs_from_its_prediction_stops_the_stage_and_names_the_segments_nodes(tmp_path, capsys):
    """Four positions of one iteration's loss mask lost on one node change no loss anyone would notice; the exact
    count shows it, and the stop names the nodes the segment trained on."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    edits = {34: {"trainable": POSITIONS - 4}, 51: {"trainable": POSITIONS - 1, "listed": 1}}
    log = append_line(with_counts(write_run(tmp_path, "seg1"), range(1, 61), edits), saved_line(30))
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 1
    assert (
        "iteration 34: trainable 2097148 against the predicted 2097152 "
        "(2 iteration(s) differ from the prediction in all)"
    ) in out
    assert f"{log.name} trained on nid000001, nid000002; latest save iteration 30, before it" in out


def test_an_iteration_the_predictions_do_not_cover_leaves_the_check_not_evaluated(tmp_path, capsys):
    """Counts with no prediction to compare them with have not been checked, which is neither a pass nor a stop."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 30)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61))
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 2 and "STOP" not in out
    assert f"predicts no counts for 30 iterations {log.name} has logged, from 31" in out


def test_predictions_made_from_other_inputs_leave_the_check_not_evaluated(tmp_path, capsys):
    predictions = write_predictions(tmp_path / "predicted", [(1, 30)])
    write_predictions(predictions, [(31, 60)], gpus=128)
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61))
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 2 and "was predicted from other inputs" in out


def test_a_segment_resumed_past_a_differing_count_no_longer_stops(tmp_path, capsys):
    """A resume from the save before the bad step re-runs it: the earlier segment's counts from the resume point on
    belong to a superseded run."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    first = with_counts(write_run(tmp_path, "seg1"), range(1, 61), {50: {"trainable": POSITIONS - 4}})
    append_line(first, saved_line(40))
    second = with_counts(write_run(tmp_path, "seg2", drop=set(range(1, 41))), range(41, 61))
    watch = counts_watch(tmp_path, predictions)
    assert run(watch, [first], capsys)[0] == 1
    status, out = run(watch, [first, second], capsys)
    assert status == 0 and "STOP" not in out


@pytest.mark.parametrize(
    ("counted", "reason"),
    [
        ((), "prints no counts line for 59 iterations, from 1"),
        ([i for i in range(1, 61) if i != 30], "prints no counts line for 1 iterations, from 30"),
        (range(1, 31), "prints no counts line for 29 iterations, from 31"),
        (range(11, 61), "prints no counts line for 10 iterations, from 1"),
    ],
    ids=[
        "no counts line at all",
        "a counts line missing between two others",
        "counts lines that stop part-way",
        "counts lines that start late",
    ],
)
def test_a_segment_whose_counts_lines_are_incomplete_is_not_evaluated(tmp_path, capsys, counted, reason):
    """A run that prints no counts measures no token id, and a gap is a lost line: either way the counts of the
    iterations in question were not compared with anything."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    log = with_counts(write_run(tmp_path, "seg1"), counted)
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 2 and "STOP" not in out and reason in out


def test_a_differing_count_still_stops_beside_a_check_that_cannot_be_evaluated(tmp_path, capsys):
    """Each stop check stands on its own: an unreadable launch-settings file leaves the count stop standing."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61), {12: {"masked": 3}})
    stop = {**STOPS["stop"], "count_prediction": str(predictions), "launch_settings": "no/such/settings.env"}
    status, out = run(write_watch(tmp_path, {"stop": stop}), [log], capsys)
    assert status == 1 and "iteration 12: masked 3 against the predicted 0" in out


def test_a_differing_count_stops_the_stage_while_later_iterations_are_not_predicted_yet(tmp_path, capsys):
    """The predictions are written in ranges that may trail a running stage: a count that differs where a prediction
    exists is a stop, whatever iterations beyond them have not been compared."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 30)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61), {12: {"masked": 3}})
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 1
    assert "iteration 12: masked 3 against the predicted 0 (1 iteration(s) differ from the prediction in all)" in out
    assert f"not compared: {predictions} predicts no counts for 30 iterations {log.name} has logged, from 31" in out


def test_two_different_counts_lines_for_one_iteration_are_not_compared_and_name_the_iteration(tmp_path, capsys):
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61))
    append_line(log, token_masking_counts_line(7, **asdict(data_counts(7, trainable=POSITIONS - 1))))
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 2 and "STOP" not in out
    assert f"{log.name} prints two different counts lines for 1 iterations, from 7" in out


def test_a_conflicting_counts_line_does_not_hide_a_count_that_differs_elsewhere(tmp_path, capsys):
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61), {12: {"masked": 3}})
    append_line(log, token_masking_counts_line(7, **asdict(data_counts(7, trainable=POSITIONS - 1))))
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 1 and "iteration 12: masked 3 against the predicted 0" in out
    assert "not compared: " in out and "prints two different counts lines for 1 iterations, from 7" in out


def test_a_counts_line_that_cannot_be_parsed_leaves_the_stops_not_evaluated_and_names_its_iteration(tmp_path, capsys):
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61), unreadable=frozenset({40}))
    for stop in ({**STOPS["stop"], "count_prediction": str(predictions)}, STOPS["stop"]):
        status, out = run(write_watch(tmp_path, {"stop": stop}), [log], capsys)
        assert status == 2 and "STOP" not in out
        assert f"stops on {log.name}: 1 line(s) could not be parsed, the first at iteration 40" in out


def test_an_unreadable_counts_line_of_an_earlier_segment_is_dropped_only_where_a_later_one_re_ran_its_iteration(
    tmp_path, capsys
):
    """Like an unparseable iteration line: a counts line the later segment did not re-run was never compared."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    first = with_counts(write_run(tmp_path, "seg1", drop=set(range(41, 61))), range(1, 41), unreadable=frozenset({40}))
    append_line(first, saved_line(40))
    after_the_save = with_counts(write_run(tmp_path, "seg2", drop=set(range(1, 41))), range(41, 61))
    status, out = run(counts_watch(tmp_path, predictions), [first, after_the_save], capsys)
    assert status == 2 and f"stops on {first.name}: 1 line(s) could not be parsed, the first at iteration 40" in out
    before_it = with_counts(write_run(tmp_path, "seg3", drop=set(range(1, 31))), range(31, 61))
    status, out = run(counts_watch(tmp_path, predictions), [first, before_it], capsys)
    assert status == 0 and "NOT EVALUATED" not in out


def test_a_segments_first_iteration_line_may_reach_the_log_before_its_counts_line(tmp_path, capsys):
    """The counts line goes through the logging handler and the iteration line through print: a read between them
    sees one iteration line and no counts line, which is not yet a missing counts line."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    status, out = run(
        counts_watch(tmp_path, predictions), [write_run(tmp_path, "one", drop=set(range(2, 61)))], capsys
    )
    assert status == 0 and "NOT EVALUATED" not in out
    two = write_run(tmp_path, "two", drop=set(range(3, 61)))
    status, out = run(counts_watch(tmp_path, predictions), [two], capsys)
    assert status == 2 and f"{two.name} prints no counts line for 1 iterations, from 1" in out


def test_a_stop_says_when_its_segment_logged_no_token_masking_banner(tmp_path, capsys):
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 61), {12: {"masked": 3}}, banners=False)
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 1 and f"{log.name} logged no token-masking banner; no save yet" in out


def test_a_differing_count_still_stops_the_stage_when_the_counts_lines_stop_part_way(tmp_path, capsys):
    """A count that differs is a stop even when the lines after it are missing: the stop names what it could not
    compare."""
    predictions = write_predictions(tmp_path / "predicted", [(1, 60)])
    log = with_counts(write_run(tmp_path, "seg1"), range(1, 31), {12: {"masked": 3}})
    status, out = run(counts_watch(tmp_path, predictions), [log], capsys)
    assert status == 1 and "iteration 12: masked 3 against the predicted 0" in out
    assert f"not compared: {log.name} prints no counts line for 29 iterations, from 31" in out


RETRIES_RISE = {"stop": {"max_alloc_retries_rise": {"rise": 5, "lines": 10}}}


def progress_lines(log: Path, counts: list[int]) -> Path:
    """One ``[peak-memory-progress]`` line per count, each the busiest rank's running count of allocator retries."""
    for count in counts:
        append_line(log, peak_memory_line(count, tag=PEAK_MEMORY_PROGRESS_TAG))
    return log


def test_the_spec_reads_the_retries_rise_and_refuses_a_rise_or_lines_below_1(tmp_path):
    assert rw.load_watch_spec(write_watch(tmp_path, RETRIES_RISE)).max_alloc_retries_rise == rw.RetriesRise(5, 10)
    assert rw.load_watch_spec(write_watch(tmp_path, STOPS)).max_alloc_retries_rise is None
    for rule in ({"rise": 0, "lines": 10}, {"rise": 5, "lines": 0}):
        with pytest.raises(ValueError, match="max_alloc_retries_rise needs a rise and lines of at least 1"):
            rw.load_watch_spec(write_watch(tmp_path, {"stop": {"max_alloc_retries_rise": rule}}))
    with pytest.raises(ValueError, match=r"unknown stop.max_alloc_retries_rise keys \['window'\]"):
        rw.load_watch_spec(
            write_watch(tmp_path, {"stop": {"max_alloc_retries_rise": {"rise": 5, "lines": 10, "window": 3}}})
        )


RISE_STOP = "STOP seg1.out: max_alloc_retries rose by {}, from 0 to {}, over its peak-memory lines {} to {}"


@pytest.mark.parametrize(
    ("counts", "stop"),
    [
        # A rise of 5 within 10 lines stops the stage, and a rise of 1 every three lines does not.
        ([0] * 12 + [5], RISE_STOP.format(5, 5, 3, 13)),
        ([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5], None),
        # A rise of 5 exactly 10 lines apart stops it, and a rise of 4 does not.
        ([0] + [1] * 9 + [5], RISE_STOP.format(5, 5, 1, 11)),
        ([0] + [1] * 9 + [4], None),
        # Until a segment has 11 lines, its first line is the one each line is compared with.
        ([0, 4, 5], RISE_STOP.format(5, 5, 1, 3)),
    ],
)
def test_a_fast_rise_of_the_allocator_retries_stops_the_stage(tmp_path, capsys, counts, stop):
    log = progress_lines(write_run(tmp_path, "seg1"), counts)
    status, out = run(write_watch(tmp_path, RETRIES_RISE), [log], capsys)
    if stop is None:
        assert status == 0 and "STOP" not in out
    else:
        assert status == 1 and stop + "; limit a rise of 5 over 10 lines" in out.splitlines()


def test_the_end_of_training_summary_is_the_last_line_of_its_segments_rise(tmp_path, capsys):
    log = append_line(progress_lines(write_run(tmp_path, "seg1"), [0, 2]), peak_memory_line(7))
    status, out = run(write_watch(tmp_path, RETRIES_RISE), [log], capsys)
    assert status == 1 and RISE_STOP.format(7, 7, 1, 3) in out


def test_each_segment_counts_its_retries_from_0_and_is_judged_alone(tmp_path, capsys):
    """Read as one run, the lines 0, 4, 3, 7 would rise by 7. Each segment's processes count from 0, and the resumed
    segment rose by 4."""
    first = progress_lines(write_run(tmp_path, "seg1"), [0, 4])
    second = progress_lines(write_run(tmp_path, "seg2"), [3, 7])
    status, out = run(write_watch(tmp_path, RETRIES_RISE), [first, second], capsys)
    assert status == 0 and "STOP" not in out


NUMA_ALERTS = {"stop": {"non_finite_grad_norm": True}, "alerts": {"numa_host_pages": True}}


def numa_alert_log(tmp_path: Path, name: str, host: str, readings: list) -> tuple[Path, list[str]]:
    """A segment log ending in the lines a real NUMA reader on ``host`` writes over ``readings``, and its ALERT lines
    from their tag on."""
    log = write_run(tmp_path, name)
    lines = logged_reader_lines(tmp_path / f"sys-{name}", host, readings)
    for line in lines:
        append_line(log, line)
    return log, [line[line.index(LINE_TAG) :] for line in lines if " ALERT " in line]


def test_each_host_and_node_the_numa_reader_alerted_on_is_one_alert_line_that_leaves_the_status_alone(
    tmp_path, capsys
):
    readings = [{12: 14_912_110}, {12: 15_000_000, 20: 2_000_000}, None]
    log, alerts = numa_alert_log(tmp_path, "seg1", "nid7", readings)
    status, out = run(write_watch(tmp_path, NUMA_ALERTS), [log], capsys)
    assert status == 0
    assert [line for line in out.splitlines() if line.startswith("ALERT ")] == [
        f"ALERT numa-host-pages nid7 NUMA node 12: 2 ALERT line(s) in seg1.out, the latest: {alerts[1]}",
        f"ALERT numa-host-pages nid7 NUMA node 20: 1 ALERT line(s) in seg1.out, the latest: {alerts[2]}",
        f"ALERT numa-host-pages nid7 the reading: 1 ALERT line(s) in seg1.out, the latest: {alerts[3]}",
    ]


def test_a_spec_without_the_numa_alerts_prints_none(tmp_path, capsys):
    log, _ = numa_alert_log(tmp_path, "seg1", "nid7", [{12: 14_912_110}])
    status, out = run(write_watch(tmp_path, {"stop": {"non_finite_grad_norm": True}}), [log], capsys)
    assert status == 0 and "ALERT" not in out


def test_only_the_newest_segments_numa_alerts_stand(tmp_path, capsys):
    first, _ = numa_alert_log(tmp_path, "seg1", "nid7", [{12: 14_912_110}])
    second, alerts = numa_alert_log(tmp_path, "seg2", "nid8", [{4: 3_000_000}])
    status, out = run(write_watch(tmp_path, NUMA_ALERTS), [first, second], capsys)
    assert [line for line in out.splitlines() if line.startswith("ALERT ")] == [
        f"ALERT numa-host-pages nid8 NUMA node 4: 1 ALERT line(s) in seg2.out, the latest: {alerts[0]}"
    ]
    third = write_run(tmp_path, "seg3")
    status, out = run(write_watch(tmp_path, NUMA_ALERTS), [first, second, third], capsys)
    assert status == 0 and "ALERT" not in out
