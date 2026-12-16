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

"""Unit tests for scripts/training/stage_guard.py (a training stage guarded by its watch spec while it trains).

The watch's output is run_watch.py's own, produced here by running it on the loss-parity tests' fixture logs; only
SLURM (sacct, squeue, scancel, a submission) and the container launch are stood in for, by ``FakeCluster``: the real
commands would query, submit and cancel jobs on the cluster and start the container, which a unit test must not do.
A save check's job is run as the job runs it, by save_maxabs.py on real DCP saves.
"""

import hashlib
import re
import shlex
import subprocess
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

import pytest
import yaml
from scripts.checkpoint import save_maxabs as sm
from scripts.telemetry import run_watch as rw
from scripts.telemetry.code_revision import code_revision
from scripts.training import save_check
from scripts.training import stage_guard as sg

from pipeline.checkpoint_tracker import LATEST_FILE
from tests.unit_tests.test_loss_parity import over, write_run
from tests.unit_tests.test_numa_host_pages import logged_reader_lines
from tests.unit_tests.test_run_watch import (  # noqa: F401 - gated is a fixture
    append_line,
    gated,
    progress_lines,
    rejected_result_line,
    saved_line,
    saving_line,
)
from tests.unit_tests.test_save_maxabs import write_save, write_spec


JOB_NAME = "cp-stage"
# The time a tick judges at, where a test does not judge a stall.
NOW = datetime(2026, 10, 1, 7, 0, 0)
# Every segment sacct_line reports started at this time.
STARTED = datetime(2026, 10, 1, 6, 0, 0)


def write_config(tmp_path: Path, **overrides) -> Path:
    raw = {
        "watch": str(tmp_path / "watch.yaml"),
        "job_name": JOB_NAME,
        "since": "2026-10-01",
        "interval_seconds": 1,
        "command_timeout_seconds": 60,
        "record": str(tmp_path / "guard" / "record.log"),
        "hold": {"from_iteration": 40},
        "final_iteration": 60,
        **overrides,
    }
    path = tmp_path / "guard.yaml"
    path.write_text(yaml.safe_dump(raw))
    if "watch" not in overrides:
        (tmp_path / "watch.yaml").write_text(
            yaml.safe_dump({"stop": {"non_finite_grad_norm": True, "rejected_result": True}})
        )
    return path


def sacct_line(job_id: int, state: str, log_dir: Path, started: bool = True, name: str = JOB_NAME) -> str:
    start = STARTED.strftime("%Y-%m-%dT%H:%M:%S") if started else "Unknown"
    return f"{job_id}|{name}|{state}|{start}|{log_dir}/train-%j.out"


LIVE = ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED")


class FakeCluster:
    """sacct, squeue, scancel and the container launch, recorded; the container runs run_watch.py in this process.

    Like the real ``sacct -S <date>``, the fake omits a job that has not started (one pending on
    ``--dependency=singleton`` has no eligible time); ``squeue`` lists every live job of the name, pending or not.
    """

    def __init__(self, sacct_lines: list[str], watch_status: int | None = None, watch_output: str = ""):
        self.sacct_lines = sacct_lines
        self.watch_status = watch_status
        self.watch_output = watch_output
        self.commands: list[list[str]] = []
        self.scancel_status = 0
        self.squeue_status = 0
        self.timing_out: set[str] = set()
        self.nodes = "node-[1-2]"
        # Save checks: the status of a submission, the next job id, and each submitted check's command by job id.
        self.submit_status = 0
        self.next_job_id = 900
        self.checks: dict[int, list[str]] = {}

    def __call__(self, command):
        command = list(command)
        self.commands.append(command)
        if Path(command[0]).name in self.timing_out:
            raise subprocess.TimeoutExpired(command, 600)
        if command[0] == "sacct":
            started = [line for line in self.sacct_lines if line.split("|")[3] != "Unknown"]
            return subprocess.CompletedProcess(command, 0, "\n".join(started) + "\n")
        if command[0] == "squeue":
            if self.squeue_status:
                return subprocess.CompletedProcess(command, self.squeue_status, "slurm_load_jobs error")
            if "--jobs" in command:
                return subprocess.CompletedProcess(command, 0, f"{self.nodes}\n")
            name = command[command.index("--name") + 1]
            live = [
                line.split("|")[0]
                for line in self.sacct_lines
                if line.split("|")[1] == name and line.split("|")[2].split()[0] in LIVE
            ]
            return subprocess.CompletedProcess(command, 0, "".join(f"{job_id}\n" for job_id in live))
        if command[0] == "scancel":
            return subprocess.CompletedProcess(command, self.scancel_status, "")
        if command[0] == "env":
            if self.submit_status:
                return subprocess.CompletedProcess(command, self.submit_status, "refused: the storage stop is on")
            job_id, self.next_job_id = self.next_job_id, self.next_job_id + 1
            self.checks[job_id] = command
            output = next(word for word in command if word.startswith("--output="))[len("--output=") :]
            self.sacct_lines.append(f"{job_id}|{JOB_NAME}-maxabs|PENDING|Unknown|{output}")
            return subprocess.CompletedProcess(command, 0, f"quota report\nSubmitted batch job {job_id}\n")
        if command[0].endswith("pipeline_env_exec.sh"):
            if self.watch_status is not None:
                return subprocess.CompletedProcess(command, self.watch_status, self.watch_output)
            return self._run_watch(command[1])
        raise AssertionError(f"unexpected command {command}")

    @staticmethod
    def _run_watch(payload: str):
        args = shlex.split(payload.split("python scripts/telemetry/run_watch.py ", 1)[1])
        out = StringIO()
        with redirect_stdout(out):
            status = rw.main(args)
        return subprocess.CompletedProcess(args, status, out.getvalue())

    def end_check(self, job_id: int, state: str) -> None:
        """Take a check job off the queue in ``state``."""
        self.sacct_lines = [
            "|".join([*fields[:2], state, *fields[3:]]) if fields[0] == str(job_id) else line
            for line, fields in ((line, line.split("|")) for line in self.sacct_lines)
        ]

    def run_checks(self) -> dict[int, int]:
        """Run each queued save check as its job runs it, the tool job's tool (save_maxabs.py) on the arguments the
        job forwards, and end it; return each job's status."""
        statuses = {}
        live = [int(line.split("|")[0]) for line in self.sacct_lines if line.split("|")[2] == "PENDING"]
        for job_id in [job_id for job_id in self.checks if job_id in live]:
            statuses[job_id] = sm.main(tool_arguments(self.checks[job_id]))
            self.end_check(job_id, "COMPLETED")
        return statuses

    def cancelled(self) -> list[list[str]]:
        return [command for command in self.commands if command[0] == "scancel"]

    def watch_arguments(self) -> list[list[str]]:
        return [
            shlex.split(command[1].split("run_watch.py ", 1)[1])
            for command in self.commands
            if command[0].endswith("pipeline_env_exec.sh")
        ]


def failing_sacct(command):
    """sacct and squeue when the SLURM daemons cannot be reached."""
    if command[0] not in ("sacct", "squeue"):
        raise AssertionError(f"unexpected command {command}")
    return subprocess.CompletedProcess(command, 1, f"{command[0]}: error: slurm daemon unreachable")


def segment(tmp_path: Path, job_id: int, **write_run_args) -> Path:
    """A segment log at the path sacct's StdOut pattern expands to."""
    log = write_run(tmp_path, f"train-{job_id}", **write_run_args)
    assert log == tmp_path / f"train-{job_id}.out"
    return log


# --------------------------------------------------------------------------------------
# Reading sacct and the watch
# --------------------------------------------------------------------------------------


def test_the_stages_jobs_are_read_in_submission_order_with_their_logs(tmp_path):
    output = "\n".join(
        [
            sacct_line(12, "PENDING", tmp_path, started=False),
            sacct_line(10, "COMPLETED", tmp_path),
            sacct_line(11, "RUNNING", tmp_path),
            sacct_line(13, "RUNNING", tmp_path, name="another"),
        ]
    )
    jobs = sg.parse_jobs(output, JOB_NAME)
    assert [(j.job_id, j.state, j.started) for j in jobs] == [
        (10, "COMPLETED", True),
        (11, "RUNNING", True),
        (12, "PENDING", False),
    ]
    assert jobs[0].log == tmp_path / "train-10.out"


def test_a_cancelled_state_with_its_actor_is_read_as_cancelled(tmp_path):
    (job,) = sg.parse_jobs(sacct_line(10, "CANCELLED by 1483801259", tmp_path), JOB_NAME)
    assert job.state == "CANCELLED"


@pytest.mark.parametrize("status", [0, 1, 2])
def test_a_watch_status_counts_only_beside_its_summary_line(status):
    """A container or activation failure can exit 1; only the watch's summary line makes 1 a stop."""
    assert sg.parse_watch(status, "checked through iteration 55: 0 stop conditions, 0 gates due\n").ran
    assert not sg.parse_watch(status, "FATAL [env-config]: SIF not found\n").ran


def test_the_watch_names_the_gates_it_passed_and_those_still_undecided():
    output = (
        "GATE L1: PASS (passed at an earlier check on this log) on /logs/train-10.out\n"
        "GATE L2: PASS on /logs/train-10.out\nGATE L2b: NOT EVALUATED (x)\n"
        "undecided gates: L2b\nchecked through iteration 2210: 0 stop conditions, 3 gates due\n"
    )
    result = sg.parse_watch(2, output)
    assert result.passed == {"L1": "/logs/train-10.out", "L2": "/logs/train-10.out"}
    assert result.undecided == ("L2b",)
    assert (
        sg.parse_watch(0, "undecided gates: none\nchecked through iteration 1: 0 stop conditions, 0 gates due\n")[5]
        == ()
    )
    assert sg.parse_watch(0, "checked through iteration 1: 0 stop conditions, 0 gates due\n").undecided is None


# --------------------------------------------------------------------------------------
# What a tick does
# --------------------------------------------------------------------------------------


def test_a_clean_stage_is_left_alone(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path))
    segment(tmp_path, 10, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path), sacct_line(11, "PENDING", tmp_path, started=False)])
    action, state, done = sg.tick(config, sg.START, cluster, NOW)
    assert (action, state.last_iteration, done) == ("continue", 30, False)
    assert not cluster.cancelled()


def test_a_stop_cancels_the_running_segment_and_its_queued_successor_by_id(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path))
    segment(tmp_path, 10, grad_scale={20: float("inf")}, drop=set(range(31, 61)))
    cluster = FakeCluster(
        [
            sacct_line(9, "COMPLETED", tmp_path),
            sacct_line(10, "RUNNING", tmp_path),
            sacct_line(11, "PENDING", tmp_path, started=False),
        ]
    )
    segment(tmp_path, 9, drop=set(range(1, 61)))
    action, _, _ = sg.tick(config, sg.START, cluster, NOW)
    assert action == "stop"
    assert cluster.cancelled() == [["scancel", "10", "11"]]
    record = config.record.read_text()
    assert "STOP: watch exit 1" in record and "STOP non-finite grad norm at iteration 20" in record
    assert "STOP: cancelled [10, 11]" in record


def test_a_run_ended_by_a_rejected_result_is_stopped_before_its_successor_trains(tmp_path):
    """The failed segment has ended; its successor has started but not yet logged an iteration."""
    config = sg.load_guard_config(write_config(tmp_path))
    failed = segment(tmp_path, 10, drop=set(range(31, 61)))
    failed.write_text(failed.read_text() + rejected_result_line(3, 31) + "\n")
    (tmp_path / "train-11.out").write_text("[launcher] starting\n")
    cluster = FakeCluster([sacct_line(10, "FAILED", tmp_path), sacct_line(11, "RUNNING", tmp_path)])
    action, _, _ = sg.tick(config, sg.START, cluster, NOW)
    assert action == "stop" and cluster.cancelled() == [["scancel", "11"]]


@pytest.mark.parametrize("iteration, action", [(39, "alert"), (40, "hold"), (60, "hold"), (1000, "hold")])
def test_an_unevaluated_gate_holds_the_stage_from_its_hold_iteration_on(tmp_path, iteration, action):
    """From there the next save would be written past the unevaluated gate; a tick that comes late, past the first
    save, still holds."""
    config = sg.load_guard_config(write_config(tmp_path))
    output = (
        f"GATE L1: NOT EVALUATED (x)\nundecided gates: L1\n"
        f"checked through iteration {iteration}: 0 stop conditions, 1 gates due\n"
    )
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)], watch_status=2, watch_output=output)
    got, _, _ = sg.tick(config, sg.START, cluster, NOW)
    assert got == action
    assert bool(cluster.cancelled()) == (action == "hold")


def test_inside_the_window_an_unevaluated_stop_check_alone_does_not_hold(tmp_path):
    """Every gate has passed, so no save can be written past an undecided one."""
    config = sg.load_guard_config(write_config(tmp_path))
    output = (
        "NOT EVALUATED stop launch_settings: ValueError: x\nundecided gates: none\n"
        "checked through iteration 45: 0 stop conditions, 1 gates due\n"
    )
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)], watch_status=2, watch_output=output)
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "alert" and not cluster.cancelled()


@pytest.mark.parametrize(
    "last_iteration, undecided, action",
    [
        (None, None, "alert"),
        (30, None, "alert"),
        (45, None, "hold"),
        (45, ("L1",), "hold"),
        (45, (), "alert"),
        (5000, ("L1",), "hold"),
    ],
)
def test_a_watch_that_could_not_run_holds_only_inside_the_window_while_a_gate_is_undecided(
    tmp_path, last_iteration, undecided, action
):
    """Never a stop: an activation failure exits 3 (and could exit 1); the last iteration a tick read, and the gates
    the last watch left undecided (unknown before any watch has run), decide."""
    config = sg.load_guard_config(write_config(tmp_path))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)], watch_status=1, watch_output="FATAL: no SIF\n")
    state = sg.GuardState(last_iteration, {}, undecided)
    got, after, _ = sg.tick(config, state, cluster, NOW)
    assert got == action and after == state


def test_jobs_that_cannot_be_listed_inside_the_window_hold_the_stage(tmp_path):
    """The same rule as a watch that could not run; the cancellation then needs sacct too, and says it failed."""
    config = sg.load_guard_config(write_config(tmp_path))
    with pytest.raises(sg.CancelFailed, match="could not cancel the stage's jobs: SlurmError: squeue exited 1"):
        sg.tick(config, sg.GuardState(45, {}, ("L1",)), failing_sacct, NOW)
    assert "HOLD: could not evaluate: RuntimeError: sacct failed" in config.record.read_text()


def test_jobs_that_cannot_be_listed_once_every_gate_has_passed_alert(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path))
    action, _, _ = sg.tick(config, sg.GuardState(45, {"L1": "/x.out"}, ()), failing_sacct, NOW)
    assert action == "alert"


def test_a_gate_passed_once_is_not_evaluated_again_on_its_log(tmp_path, gated):
    """The second tick names the gate decided, so a reference that can no longer be read cannot unsettle it."""
    config = sg.load_guard_config(write_config(tmp_path, watch=str(gated)))
    log = segment(tmp_path, 10, loss_offset={it: 0.005 for it in range(1, 61)})
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    action, state, _ = sg.tick(config, sg.START, cluster, NOW)
    assert action == "continue" and state.decided == {"G": str(log)} and state.undecided == ()
    (tmp_path / "ref_a.out").unlink()
    action, state, _ = sg.tick(config, state, cluster, NOW)
    assert action == "continue"
    assert cluster.watch_arguments()[-1][-2:] == ["--decided", f"G={log}"]


def test_only_a_tick_whose_watch_ran_seeds_the_decided_gates_and_a_later_tick_wins(tmp_path):
    record = tmp_path / "record.log"
    assert sg.decided_in_record(record, "y") == {}
    record.write_text(
        "2026-10-01T06:00:00Z START guard g.yaml (sha256 x); watch spec w.yaml (sha256 y); code z\n"
        "2026-10-01T06:02:00Z CONTINUE: watch exit 0 through iteration 60; undecided gates none [10:RUNNING] spec y\n"
        "GATE G: PASS on /a.out\nundecided gates: none\nchecked through iteration 60: 0 stop conditions, 1 gates due\n"
        "2026-10-01T06:04:00Z ALERT: watch could not run (exit 3); undecided gates none [10:RUNNING] spec y\n"
        "GATE H: PASS on /b.out\nchecked through iteration 60: 0 stop conditions, 1 gates due\n"
        "2026-10-01T06:06:00Z CONTINUE: watch exit 0 through iteration 62; undecided gates none [11:RUNNING] spec y\n"
        "GATE G: PASS (passed at an earlier check on this log) on /c.out\nundecided gates: none\n"
        "checked through iteration 62: 0 stop conditions, 1 gates due\n"
    )
    assert sg.decided_in_record(record, "y") == {"G": "/c.out"}


def test_a_gate_passed_under_another_watch_spec_is_not_seeded(tmp_path):
    """A gate redefined under its old name in an edited spec must be judged again, not carried over."""
    record = tmp_path / "record.log"
    record.write_text(
        "2026-10-01T06:02:00Z CONTINUE: watch exit 0 through iteration 60; undecided gates none [10:RUNNING] spec old\n"
        "GATE G: PASS on /a.out\nundecided gates: none\nchecked through iteration 60: 0 stop conditions, 1 gates due\n"
        "2026-10-01T06:04:00Z CONTINUE: watch exit 0 through iteration 62; undecided gates none [10:RUNNING] spec new\n"
        "GATE H: PASS on /a.out\nundecided gates: none\nchecked through iteration 62: 0 stop conditions, 1 gates due\n"
    )
    assert sg.decided_in_record(record, "new") == {"H": "/a.out"}


def test_a_log_path_with_a_space_reaches_the_watch_whole(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path))
    log_dir = tmp_path / "with space"
    log_dir.mkdir()
    write_run(log_dir, "train-10", drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", log_dir)])
    action, state, _ = sg.tick(config, sg.START, cluster, NOW)
    assert (action, state.last_iteration) == ("continue", 30)


def test_the_stage_is_done_once_its_final_iteration_is_checked_and_no_job_is_live(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path))
    segment(tmp_path, 10)
    cluster = FakeCluster([sacct_line(10, "COMPLETED", tmp_path)])
    action, state, done = sg.tick(config, sg.START, cluster, NOW)
    assert (action, state.last_iteration, done) == ("continue", 60, True)


def test_a_stage_with_no_started_segment_fails_the_guard(tmp_path):
    """The guard is started once a segment trains, so finding none means a wrong name or user, not a wait."""
    config = sg.load_guard_config(write_config(tmp_path))
    cluster = FakeCluster([sacct_line(10, "PENDING", tmp_path, started=False)])
    with pytest.raises(sg.NoStartedSegment, match="no segment of cp-stage has started"):
        sg.tick(config, sg.START, cluster, NOW)


def test_a_stop_cancels_before_it_records(tmp_path):
    """A record that cannot be written must not keep the stage's jobs alive."""
    (tmp_path / "not-a-directory").write_text("")
    config = sg.load_guard_config(write_config(tmp_path, record=str(tmp_path / "not-a-directory" / "record.log")))
    segment(tmp_path, 10, grad_scale={20: float("inf")}, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path), sacct_line(11, "PENDING", tmp_path, started=False)])
    with pytest.raises(OSError):
        sg.tick(config, sg.START, cluster, NOW)
    assert cluster.cancelled() == [["scancel", "10", "11"]]


def test_a_failing_squeue_fails_the_cancellation_rather_than_reading_as_no_jobs(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path))
    segment(tmp_path, 10, grad_scale={20: float("inf")}, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    cluster.squeue_status = 1
    with pytest.raises(sg.CancelFailed, match="squeue exited 1"):
        sg.tick(config, sg.START, cluster, NOW)
    assert not cluster.cancelled()


def test_a_watch_past_its_timeout_counts_as_not_evaluated(tmp_path):
    """Outside the hold it alerts; it is never read as a stop."""
    config = sg.load_guard_config(write_config(tmp_path))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    cluster.timing_out.add("pipeline_env_exec.sh")
    action, state, _ = sg.tick(config, sg.START, cluster, NOW)
    assert action == "alert" and state == sg.START and not cluster.cancelled()
    assert "could not evaluate: TimeoutExpired" in config.record.read_text()


@pytest.mark.parametrize("command", ["squeue", "scancel"])
def test_a_cancellation_whose_command_times_out_fails(tmp_path, command):
    config = sg.load_guard_config(write_config(tmp_path))
    segment(tmp_path, 10, grad_scale={20: float("inf")}, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    cluster.timing_out.add(command)
    with pytest.raises(sg.CancelFailed, match="TimeoutExpired"):
        sg.tick(config, sg.START, cluster, NOW)


def test_a_command_past_its_timeout_is_killed():
    with pytest.raises(subprocess.TimeoutExpired):
        sg.run_command(["sleep", "30"], 1)


# --------------------------------------------------------------------------------------
# Stalls
# --------------------------------------------------------------------------------------

STALL = {"iteration_minutes": 20, "first_iteration_minutes": 15, "save_minutes": 60}


def logged_at(log: Path) -> datetime:
    return datetime.strptime(rw.read_segments([log])[0].records[-1].timestamp, "%Y-%m-%d %H:%M:%S")


def stalling(tmp_path: Path, state: str = "RUNNING", **write_run_args):
    """A stage under a stall rule whose segment 10 is in ``state``, with segment 11 queued behind it."""
    config = sg.load_guard_config(write_config(tmp_path, stall=STALL))
    log = segment(tmp_path, 10, **write_run_args)
    cluster = FakeCluster([sacct_line(10, state, tmp_path), sacct_line(11, "PENDING", tmp_path, started=False)])
    return config, log, cluster


def test_a_segment_silent_past_the_limit_after_its_last_iteration_is_cancelled_alone(tmp_path):
    config, log, cluster = stalling(tmp_path, drop=set(range(31, 61)))
    action, _, done = sg.tick(config, sg.START, cluster, logged_at(log) + timedelta(minutes=21))
    assert (action, done) == ("stall", False)
    assert cluster.cancelled() == [["scancel", "10"]]
    record = config.record.read_text()
    assert re.search(
        r"STALL: train-10\.out has logged no iteration for 21 min after iteration 30 \(limit 20\); cancelled 10 "
        r"on node-\[1-2\]; its successor resumes from the latest save",
        record,
    )
    assert log.read_text().splitlines()[-1] in record


def test_a_segment_inside_the_limit_is_left_alone(tmp_path):
    config, log, cluster = stalling(tmp_path, drop=set(range(31, 61)))
    action, _, _ = sg.tick(config, sg.START, cluster, logged_at(log) + timedelta(minutes=19))
    assert action == "continue" and not cluster.cancelled()


def test_a_save_in_progress_has_the_save_limit(tmp_path):
    config, log, cluster = stalling(tmp_path, drop=set(range(31, 61)))
    append_line(log, saving_line(30))
    assert sg.tick(config, sg.START, cluster, logged_at(log) + timedelta(minutes=59))[0] == "continue"
    assert not cluster.cancelled()
    assert sg.tick(config, sg.START, cluster, logged_at(log) + timedelta(minutes=61))[0] == "stall"
    assert re.search(
        r"STALL: train-10\.out has been saving iteration 30 for 61 min \(limit 60\)", config.record.read_text()
    )


def test_a_finished_save_keeps_the_save_limit_until_the_next_iteration_is_logged(tmp_path):
    """The time since the last iteration line includes the save, so a long save must not read as a stall."""
    config, log, cluster = stalling(tmp_path, drop=set(range(31, 61)))
    append_line(append_line(log, saving_line(30)), saved_line(30))
    assert sg.tick(config, sg.START, cluster, logged_at(log) + timedelta(minutes=30))[0] == "continue"
    assert not cluster.cancelled()
    assert sg.tick(config, sg.START, cluster, logged_at(log) + timedelta(minutes=61))[0] == "stall"
    assert re.search(
        r"STALL: train-10\.out has logged no iteration for 61 min after iteration 30 and its save \(limit 60\)",
        config.record.read_text(),
    )


def test_a_watch_that_reports_no_activity_says_the_stall_was_not_judged(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path, stall=STALL))
    segment(tmp_path, 10)
    cluster = FakeCluster(
        [sacct_line(10, "RUNNING", tmp_path)],
        watch_status=0,
        watch_output="undecided gates: none\nchecked through iteration 60: 0 stop conditions, 0 gates due\n",
    )
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "continue"
    assert "stall not judged: the watch reported no activity" in config.record.read_text()


def test_a_segment_with_no_iteration_has_the_first_iteration_limit_from_its_start(tmp_path):
    config, _, cluster = stalling(tmp_path, drop=set(range(1, 61)))
    assert sg.tick(config, sg.START, cluster, STARTED + timedelta(minutes=14))[0] == "continue"
    assert sg.tick(config, sg.START, cluster, STARTED + timedelta(minutes=16))[0] == "stall"
    assert cluster.cancelled() == [["scancel", "10"]]
    assert re.search(
        r"STALL: train-10\.out has logged no iteration in the 16 min since it started \(limit 15\)",
        config.record.read_text(),
    )


def test_a_segment_that_is_not_running_is_never_stalled(tmp_path):
    config, log, cluster = stalling(tmp_path, state="COMPLETING", drop=set(range(31, 61)))
    action, _, _ = sg.tick(config, sg.START, cluster, logged_at(log) + timedelta(hours=3))
    assert action == "continue" and not cluster.cancelled()


def test_without_a_stall_rule_a_silent_segment_is_left_alone(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path))
    log = segment(tmp_path, 10, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    assert sg.tick(config, sg.START, cluster, logged_at(log) + timedelta(hours=3))[0] == "continue"


# --------------------------------------------------------------------------------------
# The loop's exit statuses
# --------------------------------------------------------------------------------------


@pytest.fixture()
def cluster_command(monkeypatch):
    """Route the guard's commands to a FakeCluster the test sets."""
    holder = {}
    # The guard runs each command with the config's timeout; the stand-in cluster ignores it.
    monkeypatch.setattr(sg, "run_command", lambda command, timeout_seconds: holder["cluster"](command))
    return holder


def test_a_stop_ends_the_guard_with_status_1(tmp_path, cluster_command):
    segment(tmp_path, 10, grad_scale={20: float("inf")}, drop=set(range(31, 61)))
    cluster_command["cluster"] = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    assert sg.main(["--config", str(write_config(tmp_path))]) == 1


def test_a_cancellation_that_fails_ends_the_guard_with_its_own_status(tmp_path, cluster_command):
    segment(tmp_path, 10, grad_scale={20: float("inf")}, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    cluster.scancel_status = 1
    cluster_command["cluster"] = cluster
    config = write_config(tmp_path)
    assert sg.main(["--config", str(config)]) == sg.CANCEL_FAILED
    assert "CANCEL FAILED: scancel [10] failed" in (tmp_path / "guard" / "record.log").read_text()


def test_a_guard_that_cannot_list_the_jobs_outside_the_window_alerts_and_keeps_going(tmp_path, cluster_command):
    cluster_command["cluster"] = failing_sacct
    assert sg.main(["--config", str(write_config(tmp_path)), "--once"]) == 2
    assert "ALERT: could not evaluate: RuntimeError: sacct failed" in (tmp_path / "guard" / "record.log").read_text()


def test_the_record_names_the_config_the_spec_and_the_code_and_each_tick_the_spec(tmp_path, cluster_command):
    segment(tmp_path, 10, drop=set(range(31, 61)))
    cluster_command["cluster"] = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    config = write_config(tmp_path)
    assert sg.main(["--config", str(config), "--once"]) == 0
    start, tick_line = (tmp_path / "guard" / "record.log").read_text().splitlines()[:2]
    spec_sha = hashlib.sha256((tmp_path / "watch.yaml").read_bytes()).hexdigest()
    assert f"START guard {config} (sha256 {hashlib.sha256(config.read_bytes()).hexdigest()})" in start
    assert (
        f"watch spec {tmp_path / 'watch.yaml'} (sha256 {spec_sha}); code {code_revision(str(sg.REPO_ROOT))}" in start
    )
    assert tick_line.endswith(f"spec {spec_sha[:12]}")


def test_a_restarted_guard_does_not_hold_the_stage_over_a_gate_its_record_saw_pass(tmp_path, gated, cluster_command):
    """Restarted inside the hold window with the gate's reference unreadable (W&B down, say), a guard that had to
    evaluate the gate again would cancel a stage whose gates have all passed."""
    log = segment(tmp_path, 10, loss_offset={it: 0.005 for it in range(1, 61)})
    config = write_config(tmp_path, watch=str(gated))
    cluster_command["cluster"] = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    assert sg.main(["--config", str(config), "--once"]) == 0
    (tmp_path / "ref_a.out").unlink()
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    cluster_command["cluster"] = cluster
    assert sg.main(["--config", str(config), "--once"]) == 0
    assert cluster.cancelled() == []
    assert cluster.watch_arguments()[-1][-2:] == ["--decided", f"G={log}"]
    starts = [line for line in (tmp_path / "guard" / "record.log").read_text().splitlines() if " START guard " in line]
    assert starts[0].endswith("; decided from the record: none")
    assert starts[1].endswith(f"; decided from the record: G={log}")


def test_a_guard_that_finds_no_segment_records_its_failure_and_exits_with_its_own_status(tmp_path, cluster_command):
    cluster_command["cluster"] = FakeCluster([sacct_line(10, "PENDING", tmp_path, started=False)])
    assert sg.main(["--config", str(write_config(tmp_path)), "--once"]) == sg.GUARD_FAILED
    record = (tmp_path / "guard" / "record.log").read_text()
    assert "GUARD FAILED: NoStartedSegment: no segment of cp-stage has started; the stage is unguarded" in record


def test_a_guard_that_fails_itself_exits_with_its_own_status(tmp_path, cluster_command):
    """A traceback would exit 1, which reads as a stop."""
    (tmp_path / "not-a-directory").write_text("")
    config = write_config(tmp_path, record=str(tmp_path / "not-a-directory" / "record.log"))
    cluster_command["cluster"] = FakeCluster([])
    assert sg.main(["--config", str(config), "--once"]) == sg.GUARD_FAILED


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"jobname": "x"}, "unknown keys"),
        ({"hold": {"from_iteration": 1, "until_iteration": 2}}, "hold needs exactly from_iteration"),
        ({"stall": {"iteration_minutes": 20}}, "stall needs exactly"),
        ({"stall": {**STALL, "hours": 1}}, "stall needs exactly"),
    ],
)
def test_a_config_that_cannot_guard_as_written_is_refused(tmp_path, raw, message):
    path = write_config(tmp_path)
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **raw}))
    with pytest.raises(ValueError, match=message):
        sg.load_guard_config(path)


# --------------------------------------------------------------------------------------
# The save check
# --------------------------------------------------------------------------------------

EMBEDDING = "embedding.word_embeddings.weight"


def tool_arguments(command: list[str]) -> list[str]:
    """The arguments that a check job's submission hands save_maxabs.py: those after the tool job and its tool."""
    at = command.index(str(sg.REPO_ROOT / save_check.TOOL_JOB))
    assert command[at + 1] == str(sg.REPO_ROOT / save_check.SAVE_MAXABS)
    return command[at + 2 :]


def check_argument(command: list[str], flag: str) -> str:
    """The value a check job's submission gives save_maxabs.py's ``flag``."""
    arguments = tool_arguments(command)
    return arguments[arguments.index(flag) + 1]


def save_check_section(tmp_path: Path, first_reference: str = "none") -> dict:
    """A save_check section over the saves under tmp_path/run, its training config stating that folder."""
    training = tmp_path / "train.yaml"
    training.write_text(yaml.safe_dump({"checkpoint": {"save": str(tmp_path / "run")}}))
    return {
        "spec": str(write_spec(tmp_path)),
        "training_config": str(training),
        "records": str(tmp_path / "records"),
        "first_reference": first_reference,
        "submit": ["isambard_sbatch", "--time=00:30:00", "--exclude=nid1"],
    }


def checked_stage(tmp_path: Path, first_reference: str = "none"):
    """A guard config with a save check, and a running segment through iteration 30 that the watch passes."""
    config = sg.load_guard_config(
        write_config(tmp_path, save_check=save_check_section(tmp_path, first_reference))
    )  # fmt: skip
    segment(tmp_path, 10, drop=set(range(31, 61)))
    return config, FakeCluster([sacct_line(10, "RUNNING", tmp_path)])


def saved(root: Path, iteration: int, scale: dict[str, float] | None = None) -> Path:
    """A complete save: a real DCP save, then Megatron's tracker naming it."""
    save = write_save(root, iteration, scale)
    (root / LATEST_FILE).write_text(f"{iteration}\n")
    return save


def record_of(tmp_path: Path) -> str:
    return (tmp_path / "guard" / "record.log").read_text()


def test_each_save_is_judged_against_the_save_before_it(tmp_path):
    """The embedding's largest value is 3, then 3/64, then 12: 256 times the save before, though 4 times the first."""
    config, cluster = checked_stage(tmp_path)
    saves = {10: None, 20: {EMBEDDING: 1 / 64}, 30: {EMBEDDING: 4.0}}
    statuses = []
    for iteration, scale in saves.items():
        saved(tmp_path / "run", iteration, scale)
        action, _, _ = sg.tick(config, sg.START, cluster, NOW)
        assert action == "continue" and not cluster.cancelled()
        statuses += cluster.run_checks().values()
    assert statuses == [0, 0, 1]
    references = [check_argument(command, "--reference") for command in cluster.checks.values()]
    assert references == [
        "none",
        str(tmp_path / "records/iter_0000010.json"),
        str(tmp_path / "records/iter_0000020.json"),
    ]
    action, _, _ = sg.tick(config, sg.START, cluster, NOW)
    assert action == "stop" and cluster.cancelled() == [["scancel", "10"]]
    record = record_of(tmp_path)
    assert "; save check: FAIL iteration 30 against the save of iteration 20 (" in record
    assert f"{EMBEDDING} 12 vs 0.04688" in record and "STOP: cancelled [10]" in record


def test_the_submission_is_forced_names_the_check_job_and_writes_its_log_beside_the_verdict(tmp_path):
    config, cluster = checked_stage(tmp_path)
    save = saved(tmp_path / "run", 10)
    sg.tick(config, sg.START, cluster, NOW)
    (command,) = cluster.checks.values()
    records = tmp_path / "records"
    assert command == [
        "env", f"GEODESIC_REPO_DIR={sg.REPO_ROOT}", "ISAMBARD_SBATCH_FORCE=1",
        "isambard_sbatch", "--time=00:30:00", "--exclude=nid1",
        "--job-name=cp-stage-maxabs", f"--output={records}/iter_0000010-%j.out",
        str(sg.REPO_ROOT / "configs/control_pretraining/corpus_job.sbatch"),
        str(sg.REPO_ROOT / "scripts/checkpoint/save_maxabs.py"),
        "--spec", str(tmp_path / "spec.yaml"), "--save", str(save), "--reference", "none",
        "--table", f"{records}/iter_0000010.json", "--verdict", f"{records}/iter_0000010.verdict",
    ]  # fmt: skip
    assert (records / "iter_0000010.job").read_text() == "900\n"
    assert "SAVE CHECK: submitted job 900 for iteration 10 against none" in record_of(tmp_path)


def test_one_check_runs_at_a_time_in_iteration_order(tmp_path):
    config, cluster = checked_stage(tmp_path)
    saved(tmp_path / "run", 10)
    saved(tmp_path / "run", 20)
    sg.tick(config, sg.START, cluster, NOW)
    sg.tick(config, sg.START, cluster, NOW)
    assert [check_argument(command, "--save") for command in cluster.checks.values()] == [
        str(tmp_path / "run/iter_0000010")
    ]
    cluster.run_checks()
    sg.tick(config, sg.START, cluster, NOW)
    assert check_argument(list(cluster.checks.values())[1], "--reference") == str(
        tmp_path / "records/iter_0000010.json"
    )


def test_a_save_above_the_tracker_is_still_being_written_and_is_not_checked(tmp_path):
    config, cluster = checked_stage(tmp_path)
    saved(tmp_path / "run", 10)
    write_save(tmp_path / "run", 20)
    sg.tick(config, sg.START, cluster, NOW)
    cluster.run_checks()
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "continue"
    assert len(cluster.checks) == 1


def test_a_check_that_ended_without_a_verdict_alerts_and_holds_back_later_saves_until_a_verdict_is_written(tmp_path):
    config, cluster = checked_stage(tmp_path)
    saved(tmp_path / "run", 10)
    sg.tick(config, sg.START, cluster, NOW)
    cluster.end_check(900, "FAILED")
    saved(tmp_path / "run", 20)
    action, _, _ = sg.tick(config, sg.START, cluster, NOW)
    assert action == "alert" and len(cluster.checks) == 1 and not cluster.cancelled()
    record = record_of(tmp_path)
    assert (
        f"the check of iteration 10 (job 900) ended without a verdict; see {tmp_path}/records/iter_0000010-900.out"
        in (record)
    )
    assert "the check of iteration 20 waits: no earlier save of the stage has a passing verdict" in record
    # A person runs the check by hand, writing the files the job would have written.
    records = tmp_path / "records"
    sm.main(
        ["--spec", str(tmp_path / "spec.yaml"), "--save", str(tmp_path / "run/iter_0000010"), "--reference", "none",
         "--table", str(records / "iter_0000010.json"), "--verdict", str(records / "iter_0000010.verdict")]
    )  # fmt: skip
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "continue"
    assert check_argument(list(cluster.checks.values())[1], "--reference") == str(records / "iter_0000010.json")


def test_a_submission_that_is_refused_alerts_and_is_made_again_on_the_next_tick(tmp_path):
    config, cluster = checked_stage(tmp_path)
    saved(tmp_path / "run", 10)
    cluster.submit_status = 1
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "alert"
    assert "the check of iteration 10 was not submitted: SlurmError: isambard_sbatch exited 1: refused" in (
        record_of(tmp_path)
    )
    assert not (tmp_path / "records" / "iter_0000010.job").exists()
    cluster.submit_status = 0
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "continue" and len(cluster.checks) == 1


def start_from(tmp_path: Path, scale: dict[str, float] | None, run: bool) -> Path:
    """The final save of the stage before, and its table and verdict when ``run``; return the table's path."""
    previous = tmp_path / "previous"
    save = write_save(previous / "run", 60, scale)
    table = previous / "records" / "iter_0000060.json"
    if run:
        table.parent.mkdir(parents=True)
        sm.main(
            ["--spec", str(write_spec(previous)), "--save", str(save), "--reference", "none", "--table", str(table),
             "--verdict", str(table.with_suffix(".verdict"))]
        )  # fmt: skip
    return table


def test_the_first_save_of_a_later_stage_is_judged_against_the_save_it_starts_from(tmp_path):
    table = start_from(tmp_path, None, run=True)
    config, cluster = checked_stage(tmp_path, first_reference=str(table))
    saved(tmp_path / "run", 10, {EMBEDDING: 256.0})
    sg.tick(config, sg.START, cluster, NOW)
    assert [check_argument(command, "--reference") for command in cluster.checks.values()] == [str(table)]
    assert cluster.run_checks() == {900: 1}


def test_a_later_stage_waits_for_a_verdict_on_the_save_it_starts_from(tmp_path):
    config, cluster = checked_stage(tmp_path, first_reference=str(start_from(tmp_path, None, run=False)))
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "continue"
    saved(tmp_path / "run", 10)
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "alert" and not cluster.checks
    assert "the check of iteration 10 waits for a passing verdict on the save the stage starts from" in record_of(
        tmp_path
    )


def test_a_later_stage_whose_starting_save_failed_its_check_is_stopped_before_its_first_save(tmp_path):
    """The stage gate passes the final save of the stage before once it is on disk, before its check ends."""
    previous = tmp_path / "previous"
    earlier = write_save(previous / "run", 50)
    (previous / "records").mkdir(parents=True)
    common = ["--spec", str(write_spec(previous))]
    sm.main(
        [*common, "--save", str(earlier), "--reference", "none", "--table", str(previous / "records/iter_0000050.json"),
         "--verdict", str(previous / "records/iter_0000050.verdict")]
    )  # fmt: skip
    table = start_from(tmp_path, {EMBEDDING: 1024.0}, run=False)
    sm.main(
        [*common, "--save", str(previous / "run/iter_0000060"), "--reference", str(previous / "records/iter_0000050.json"),
         "--table", str(table), "--verdict", str(table.with_suffix(".verdict"))]
    )  # fmt: skip
    config, cluster = checked_stage(tmp_path, first_reference=str(table))
    action, _, _ = sg.tick(config, sg.START, cluster, NOW)
    assert action == "stop" and cluster.cancelled() == [["scancel", "10"]]
    assert "; save check: the save the stage starts from failed its check: FAIL iteration 60" in record_of(tmp_path)


def test_the_stage_is_done_only_once_its_final_save_is_checked(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path, save_check=save_check_section(tmp_path)))
    segment(tmp_path, 10)
    cluster = FakeCluster([sacct_line(10, "COMPLETED", tmp_path)])
    saved(tmp_path / "run", 60)
    assert sg.tick(config, sg.START, cluster, NOW)[::2] == ("continue", False)
    cluster.run_checks()
    assert sg.tick(config, sg.START, cluster, NOW)[::2] == ("continue", True)


def test_a_save_check_that_cannot_list_its_jobs_alerts_and_never_stops(tmp_path):
    config, cluster = checked_stage(tmp_path)
    saved(tmp_path / "run", 10)

    def squeue_fails(command):
        if command[0] == "squeue" and command[-1] == "cp-stage-maxabs":
            return subprocess.CompletedProcess(command, 1, "slurm_load_jobs error")
        return cluster(command)

    assert sg.tick(config, sg.START, squeue_fails, NOW)[0] == "alert"
    assert "SAVE CHECK ALERT: not evaluated: SlurmError: squeue exited 1" in record_of(tmp_path)
    assert not cluster.cancelled() and not cluster.checks


def test_the_plan_names_each_save_and_the_submission_and_acts_on_nothing(tmp_path, cluster_command, capsys):
    config = write_config(tmp_path, save_check=save_check_section(tmp_path))
    saved(tmp_path / "run", 10)
    cluster = FakeCluster([])
    cluster_command["cluster"] = cluster
    assert sg.main(["--config", str(config), "--plan-save-checks"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[1] == "iteration 10: not checked"
    assert printed[2].startswith("due: env GEODESIC_REPO_DIR=")
    assert printed[2].endswith(
        f"--reference none --table {tmp_path}/records/iter_0000010.json --verdict {tmp_path}/records/iter_0000010.verdict"
    )
    assert printed[3] == "every save checked: no"
    assert not cluster.checks and not (tmp_path / "guard").exists() and not (tmp_path / "records").exists()


def test_a_plan_of_a_guard_that_checks_no_save_is_refused(tmp_path):
    with pytest.raises(ValueError, match="has no save_check section"):
        sg.main(["--config", str(write_config(tmp_path)), "--plan-save-checks"])


def test_a_check_that_could_not_judge_its_save_alerts_and_its_save_is_no_reference(tmp_path):
    config, cluster = checked_stage(tmp_path)
    saved(tmp_path / "run", 10)
    sg.tick(config, sg.START, cluster, NOW)
    cluster.end_check(900, "FAILED")
    (tmp_path / "records" / "iter_0000010.verdict").write_text("NOT EVALUATED run/iter_0000010: OSError: gone\n")
    saved(tmp_path / "run", 20)
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "alert" and len(cluster.checks) == 1
    record = record_of(tmp_path)
    assert (
        "the check of iteration 10 could not judge the save: NOT EVALUATED run/iter_0000010: OSError: gone" in record
    )
    assert "the check of iteration 20 waits: no earlier save of the stage has a passing verdict" in record


def test_a_tracker_that_names_no_iteration_leaves_the_save_check_not_evaluated(tmp_path):
    config, cluster = checked_stage(tmp_path)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / LATEST_FILE).write_text("release\n")
    assert sg.tick(config, sg.START, cluster, NOW)[0] == "alert"
    assert "SAVE CHECK ALERT: not evaluated: ValueError: invalid literal for int()" in record_of(tmp_path)


def test_the_record_names_the_save_check(tmp_path, cluster_command):
    segment(tmp_path, 10, drop=set(range(31, 61)))
    cluster_command["cluster"] = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    config = write_config(tmp_path, save_check=save_check_section(tmp_path))
    assert sg.main(["--config", str(config), "--once"]) == 0
    spec_sha = hashlib.sha256((tmp_path / "spec.yaml").read_bytes()).hexdigest()
    assert (
        record_of(tmp_path)
        .splitlines()[0]
        .endswith(
            f"; save check spec {tmp_path}/spec.yaml (sha256 {spec_sha}) of {tmp_path}/run into {tmp_path}/records, "
            "first reference none, submitted with isambard_sbatch --time=00:30:00 --exclude=nid1"
        )
    )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"submit": []}, "save_check.submit must be a non-empty list"),
        ({"first_reference": "/x/iter_0000060.verdict"}, "first_reference must be none or a save's .json table"),
        (
            {"records": None, "extra": 1},
            r"save_check: expected exactly the keys .*; unknown keys \['extra'\], missing",
        ),
        ({"submit": ["isambard_sbatch", ""]}, r"save_check.submit\[1\] must be a non-empty string"),
    ],
)
def test_a_save_check_that_cannot_check_as_written_is_refused(tmp_path, change, message):
    section = {key: value for key, value in {**save_check_section(tmp_path), **change}.items() if value is not None}
    with pytest.raises(ValueError, match=message):
        sg.load_guard_config(write_config(tmp_path, save_check=section))


@pytest.mark.parametrize(
    "checkpoint, message",
    [
        ({"load": "/x"}, "must be a non-empty string, not None"),
        ({"save": "run"}, "must be an absolute path, not 'run'"),
    ],
)
def test_a_save_check_whose_training_config_states_no_absolute_save_folder_is_refused(tmp_path, checkpoint, message):
    section = save_check_section(tmp_path)
    (tmp_path / "train.yaml").write_text(yaml.safe_dump({"checkpoint": checkpoint}))
    with pytest.raises(ValueError, match="the checkpoint.save of .*train.yaml " + message):
        sg.load_guard_config(write_config(tmp_path, save_check=section))


def test_a_save_check_without_a_final_iteration_is_refused(tmp_path):
    path = write_config(tmp_path, save_check=save_check_section(tmp_path))
    raw = yaml.safe_load(path.read_text())
    del raw["final_iteration"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="save_check needs final_iteration"):
        sg.load_guard_config(path)


# --------------------------------------------------------------------------------------
# Mail
# --------------------------------------------------------------------------------------


def notify_section(tmp_path: Path) -> dict:
    (tmp_path / "inbox").mkdir(exist_ok=True)
    return {"inbox": str(tmp_path / "inbox"), "to": "lead", "from": "megatron", "repeat_minutes": 60}


def mailed(tmp_path: Path) -> list[str]:
    """Each message in the inbox, oldest first."""
    return [path.read_text() for path in sorted((tmp_path / "inbox").glob("*.md"))]


def test_a_stop_is_mailed_once_with_the_verdict_and_what_was_cancelled(tmp_path):
    table = start_from(tmp_path, None, run=True)
    table.with_suffix(".verdict").write_text("FAIL iteration 60 against the save of iteration 50: blown\n")
    config = sg.load_guard_config(
        write_config(
            tmp_path, save_check=save_check_section(tmp_path, str(table)), notify=notify_section(tmp_path)
        )
    )  # fmt: skip
    segment(tmp_path, 10, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    assert sg.tick(config, sg.START, cluster, NOW, sg.notifier_for(config))[0] == "stop"
    (message,) = mailed(tmp_path)
    assert "subject: cp-stage guard STOP\n" in message and "to: lead" in message and "from: megatron" in message
    assert "save check: the save the stage starts from failed its check: FAIL iteration 60" in message
    assert "STOP: cancelled [10]" in message and f"Record: {tmp_path / 'guard' / 'record.log'}" in message
    assert f"NOTIFIED STOP: {tmp_path / 'inbox'}/" in record_of(tmp_path)


def test_a_standing_save_check_alert_is_mailed_when_it_appears_and_again_after_an_hour(tmp_path):
    config = sg.load_guard_config(
        write_config(tmp_path, save_check=save_check_section(tmp_path), notify=notify_section(tmp_path))
    )
    segment(tmp_path, 10, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    notifier = sg.notifier_for(config)
    saved(tmp_path / "run", 10)
    sg.tick(config, sg.START, cluster, NOW, notifier)
    cluster.end_check(900, "FAILED")
    for minutes, count in [(1, 1), (59, 1), (61, 2)]:
        assert sg.tick(config, sg.START, cluster, NOW + timedelta(minutes=minutes), notifier)[0] == "alert"
        assert len(mailed(tmp_path)) == count
    assert all(
        "the check of iteration 10 (job 900) ended without a verdict" in message for message in mailed(tmp_path)
    )
    assert all("subject: cp-stage guard ALERT\n" in message for message in mailed(tmp_path))


def test_a_watch_alert_is_mailed_once_while_ticks_alert_and_again_when_it_comes_back(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path, notify=notify_section(tmp_path)))
    segment(tmp_path, 10, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    notifier = sg.notifier_for(config)
    for minutes, runner, count in [
        (0, failing_sacct, 1),
        (1, failing_sacct, 1),
        (2, cluster, 1),
        (3, failing_sacct, 2),
    ]:
        sg.tick(config, sg.START, runner, NOW + timedelta(minutes=minutes), notifier)
        assert len(mailed(tmp_path)) == count
    assert "ALERT: could not evaluate: RuntimeError: sacct failed" in mailed(tmp_path)[-1]


def test_a_numa_alert_of_the_watch_is_mailed_when_new_and_hourly_until_a_newer_segment_holds_none(tmp_path):
    config = sg.load_guard_config(write_config(tmp_path, notify=notify_section(tmp_path)))
    watch = {"stop": {"non_finite_grad_norm": True}, "alerts": {"numa_host_pages": True}}
    (tmp_path / "watch.yaml").write_text(yaml.safe_dump(watch))
    log = segment(tmp_path, 10, drop=set(range(31, 61)))
    for line in logged_reader_lines(tmp_path / "sys", "nid7", [{12: 14_912_110}]):
        append_line(log, line)
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    notifier = sg.notifier_for(config)
    for minutes, count in [(0, 1), (1, 1), (59, 1), (61, 2)]:
        assert sg.tick(config, sg.START, cluster, NOW + timedelta(minutes=minutes), notifier)[0] == "continue"
        assert len(mailed(tmp_path)) == count
    for message in mailed(tmp_path):
        assert "subject: cp-stage guard ALERT\n" in message
        assert "ALERT numa-host-pages nid7 NUMA node 12: 1 ALERT line(s) in train-10.out, the latest: " in message
    # The segment ends and its successor, resumed from the start, logs no alert: the alert stands no longer.
    segment(tmp_path, 11, drop=set(range(31, 61)))
    cluster.sacct_lines = [sacct_line(10, "FAILED", tmp_path), sacct_line(11, "RUNNING", tmp_path)]
    assert sg.tick(config, sg.START, cluster, NOW + timedelta(minutes=125), notifier)[0] == "continue"
    assert len(mailed(tmp_path)) == 2


def test_a_fast_rise_of_the_allocator_retries_stops_the_stage_as_a_failed_save_check_does(tmp_path):
    """The watch's stop takes the path of a save check's FAIL: every live job of the stage's name is cancelled by ID
    (the segment, its successors and the stage gate, which carries the stage's name), and the stop is mailed with the
    watch's reason."""
    config = sg.load_guard_config(write_config(tmp_path, notify=notify_section(tmp_path)))
    (tmp_path / "watch.yaml").write_text(
        yaml.safe_dump({"stop": {"max_alloc_retries_rise": {"rise": 5, "lines": 10}}})
    )
    progress_lines(segment(tmp_path, 10, drop=set(range(31, 61))), [0] * 12 + [5])
    cluster = FakeCluster(
        [
            sacct_line(10, "RUNNING", tmp_path),
            sacct_line(11, "PENDING", tmp_path, started=False),
            sacct_line(12, "PENDING", tmp_path, started=False),
        ]
    )
    assert sg.tick(config, sg.START, cluster, NOW, sg.notifier_for(config))[0] == "stop"
    assert cluster.cancelled() == [["scancel", "10", "11", "12"]]
    (message,) = mailed(tmp_path)
    assert "subject: cp-stage guard STOP\n" in message and "STOP: cancelled [10, 11, 12]" in message
    assert "STOP train-10.out: max_alloc_retries rose by 5, from 0 to 5, over its peak-memory lines 3 to 13" in message


def watch_result(spec: Path, logs: list[Path]) -> sg.WatchResult:
    """The real watch's outcome on ``logs``, as the guard reads it."""
    out = StringIO()
    with redirect_stdout(out):
        status = rw.main(["--spec", str(spec), *[arg for log in logs for arg in ("--log", str(log))]])
    return sg.parse_watch(status, out.getvalue())


def test_the_reasons_of_a_stop_name_the_failed_gate(tmp_path, gated):
    log = write_run(tmp_path, "seg1", loss_offset=over(41, 60, 0.05))
    result = watch_result(gated, [log])
    assert result.status == 1
    assert sg.watch_reasons(result) == [f"GATE G: FAIL on {log}"]


def test_the_reasons_name_a_stop_check_the_watch_could_not_evaluate_and_a_clean_watch_has_none(tmp_path):
    watch = tmp_path / "watch.yaml"
    watch.write_text(yaml.safe_dump({"stop": {"max_alloc_retries_rise": {"rise": 5, "lines": 10}}}))
    unreadable = append_line(write_run(tmp_path, "seg1"), "[peak-memory-progress] ranks")
    result = watch_result(watch, [unreadable])
    assert result.status == 2
    (reason,) = sg.watch_reasons(result)
    assert reason.startswith("NOT EVALUATED stops on seg1.out: 1 line(s) could not be parsed, the first a peak-memory")
    assert sg.watch_reasons(watch_result(watch, [write_run(tmp_path, "seg2")])) == []


def test_a_hold_mail_names_the_gate_the_watch_could_not_evaluate(tmp_path, gated):
    """Gate G covers iterations 1-60, which a restart at iteration 31 splits, and the stage has passed its hold
    iteration (40): the guard cancels the live segment and mails the gate's NOT EVALUATED line."""
    config = sg.load_guard_config(write_config(tmp_path, watch=str(gated), notify=notify_section(tmp_path)))
    segment(tmp_path, 10, drop=set(range(31, 61)))
    segment(tmp_path, 11, drop=set(range(1, 31)))
    cluster = FakeCluster([sacct_line(10, "FAILED", tmp_path), sacct_line(11, "RUNNING", tmp_path)])
    assert sg.tick(config, sg.START, cluster, NOW, sg.notifier_for(config))[0] == "hold"
    assert cluster.cancelled() == [["scancel", "11"]]
    (message,) = mailed(tmp_path)
    assert "subject: cp-stage guard HOLD\n" in message
    assert "GATE G: NOT EVALUATED (no single log covers iterations 1-60" in message


def test_the_reasons_name_the_loss_gates_when_the_watch_could_not_read_their_spec(tmp_path):
    """The watch then reports the gates as one, named ``loss gates``, with the error."""
    watch = tmp_path / "watch.yaml"
    watch.write_text(yaml.safe_dump({"loss_gates": {"spec": str(tmp_path / "absent.yaml"), "gates": ["G"]}}))
    result = watch_result(watch, [write_run(tmp_path, "seg1")])
    assert result.status == 2
    (reason,) = sg.watch_reasons(result)
    assert reason.startswith("GATE loss gates: NOT EVALUATED (FileNotFoundError: ")


def test_a_watch_that_did_not_run_gives_no_reasons():
    assert sg.watch_reasons(sg.could_not_evaluate("RuntimeError: sacct failed")) == []


def test_a_message_that_cannot_be_written_is_recorded_and_the_stop_still_cancels(tmp_path):
    section = {**notify_section(tmp_path), "inbox": str(tmp_path / "absent")}
    config = sg.load_guard_config(write_config(tmp_path, notify=section))
    segment(tmp_path, 10, grad_scale={20: float("inf")}, drop=set(range(31, 61)))
    cluster = FakeCluster([sacct_line(10, "RUNNING", tmp_path)])
    assert sg.tick(config, sg.START, cluster, NOW, sg.notifier_for(config))[0] == "stop"
    assert cluster.cancelled() == [["scancel", "10"]]
    assert f"NOTIFY FAILED: STOP not written to {tmp_path / 'absent'}" in record_of(tmp_path)


def test_the_guards_own_failure_is_mailed_and_the_record_names_where_it_mails(tmp_path, cluster_command):
    cluster_command["cluster"] = FakeCluster([sacct_line(10, "PENDING", tmp_path, started=False)])
    config = write_config(tmp_path, notify=notify_section(tmp_path))
    assert sg.main(["--config", str(config), "--once"]) == sg.GUARD_FAILED
    (message,) = mailed(tmp_path)
    assert "subject: cp-stage guard GUARD FAILED\n" in message and "NoStartedSegment" in message
    assert (
        record_of(tmp_path)
        .splitlines()[0]
        .endswith(f"; mails lead at {tmp_path / 'inbox'}, standing alerts every 60 min")
    )


def test_without_notify_nothing_is_mailed(tmp_path):
    config, cluster = checked_stage(tmp_path)
    saved(tmp_path / "run", 10)
    sg.tick(config, sg.START, cluster, NOW, sg.notifier_for(config))
    cluster.end_check(900, "FAILED")
    assert sg.tick(config, sg.START, cluster, NOW, sg.notifier_for(config))[0] == "alert"
    assert "NOTIFIED" not in record_of(tmp_path) and not (tmp_path / "inbox").exists()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"repeat_minutes": 0}, "notify.repeat_minutes must be an integer >= 1, not 0"),
        ({"to": ""}, "notify.to must be a non-empty string"),
        ({"cc": "x"}, r"notify: expected exactly the keys .*; unknown keys \['cc'\]"),
    ],
)
def test_a_notify_section_that_cannot_mail_as_written_is_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        sg.load_guard_config(write_config(tmp_path, notify={**notify_section(tmp_path), **change}))


def test_an_inbox_under_the_home_folder_is_the_home_folder_of_the_user_the_guard_runs_as(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = sg.load_guard_config(write_config(tmp_path, notify={**notify_section(tmp_path), "inbox": "~/inbox"}))
    assert config.notify.inbox == tmp_path / "home" / "inbox"
