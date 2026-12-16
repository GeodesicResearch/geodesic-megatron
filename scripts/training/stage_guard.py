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

"""Guard a training stage while it trains: on a timer, judge its segments with run_watch.py and act on the outcome.

A guard config (YAML) names the stage's watch spec, its SLURM job name, the interval, the timeout of each command
it runs, the record file and, optionally, the iteration a hold starts at, the stage's final iteration and a stall
rule. Each tick finds the stage's segments (``sacct``: every job of that name that has started, in submission order,
its log being the job's own ``StdOut``), runs ``scripts/telemetry/run_watch.py`` on them inside the container, and
acts:

- **stop** (the watch exits 1 with its summary line: a stop condition or a failed loss gate): cancel every live job
  of the stage by job ID (``squeue``, which lists the running segment and the successors pending on its singleton
  dependency, where ``sacct -S`` lists no job that has not started), then exit 1;
- **hold** (the watch exits 2, or the tick could not be evaluated, e.g. the watch could not run or ``sacct`` could not
  list the jobs, once the stage has reached ``hold.from_iteration`` while a watched loss gate is still undecided):
  cancel the same way, so no save is written past an unevaluated gate, then exit 3. The iteration is the watch's own,
  or the last one a tick read when this tick's watch could not run; a gate is undecided until a watch has named it
  passed, so before any watch has run every gate is;
- **alert** (any other exit 2 or failure to evaluate): the record and the printed line say so, and the guard keeps
  going; a tick that could not be evaluated is never read as a stop;
- **stall** (under the config's ``stall``, when the newest segment is running and the watch neither stopped nor held
  the stage): the guard measures how long the segment has logged no iteration. Its limit is ``iteration_minutes``
  after its last iteration. After an iteration whose save it began, in progress or finished, the limit is
  ``save_minutes``. Before its first iteration, the limit is ``first_iteration_minutes`` after its job started. The
  times come from the watch's ``ACTIVITY`` line and from ``sacct``. Past its limit, the segment is cancelled alone,
  by ID, so the next segment of the singleton chain resumes from the latest save. The record names its nodes and its
  log's last lines, and the guard keeps going. A tick whose watch reports no activity says the stall was not judged;
- **save check** (under the config's ``save_check``, on a tick the watch neither stopped nor held): a FAIL verdict
  from the check of a save (``scripts/training/save_check.py``) stops the stage, as a watch stop does. An alert of
  that check is an alert of the tick;
- the guard exits 0 once the watch has checked the final iteration, no job of the stage is live and, under
  ``save_check``, the final save and every save of the stage on disk have a PASS.

Under the config's ``notify``, the guard mails a person what it finds, as ``scripts/training/guard_notify.py``
describes. A stop or hold mail holds the watch's lines that say why: its stop conditions, the gates it failed or
could not evaluate, and its other NOT EVALUATED lines. A watch alert stands while consecutive ticks alert. A
save-check alert stands while its line recurs. A watch line ``ALERT <subject>: ...`` (an alert the watch read in the
training log, such as the NUMA reader's) stands while the watch prints a line of that subject, and never stops or
holds the stage.

Each tick appends its line and the watch's output to the record, after cancelling on a stop or hold so a record that
cannot be written cannot keep the jobs alive. A stop or hold whose cancellation fails exits 4. The guard is started
once the stage's newest segment has logged its first iteration, so a tick that finds no started segment of the
stage (a wrong job name, say) is a failure of the guard itself; that, and any other such failure, is written to the
record when it can be and exits 5, so neither reads as a stop.

A gate the watch has passed on a log is passed to later ticks as ``--decided GATE=LOG``, so the watch does not
evaluate it again while that log still covers its range, and a transient failure to read a reference (W&B, say)
cannot unsettle it. A guard started again takes as decided the gates its record shows the watch passing under the
same watch spec, so a restart inside the hold window does not re-read a reference for a gate an earlier guard saw
pass, while a gate passed under an edited spec is judged again. The record starts
with the guard config, the watch spec and its sha256, the code revision and the gates decided from the record, and
every tick names the watch spec's sha256, so each verdict can be traced to the spec it was judged by.

The guard acts only on jobs that carry the stage's name and belong to the user running it, and only by ID. After
a stop or a hold it does not resume: whoever resolves the cause starts it again. It runs under the host Python, on a
login or tunnel node or as a job on a compute node (scripts/training/stage_guard.sbatch), because SLURM's commands do
not exist inside the container. It therefore keeps to the standard library and PyYAML and stays Python 3.6-compatible.

USAGE
    python3 scripts/training/stage_guard.py --config <guard.yaml> [--once | --plan-save-checks]

``--plan-save-checks`` prints each save's state and the check that is due now. It only reads the queue and the
records.
"""

import argparse
import getpass
import hashlib
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
# Run as a script, only scripts/training/ is on sys.path; the repo root makes the shared modules importable.
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from scripts.slurm_jobs import queued_job_ids  # noqa: E402
from scripts.telemetry.code_revision import code_revision  # noqa: E402
from scripts.training.guard_notify import Notifier, Notify, load_notify  # noqa: E402
from scripts.training.save_check import (  # noqa: E402
    NO_REFERENCE,
    NO_SAVE_CHECK,
    SaveCheck,
    check_saves,
    load_save_check,
    print_save_plan,
)


# The watch's own summary line; its presence is what tells a watch that ran from one that could not.
_SUMMARY_RE = re.compile(r"^checked through iteration (\S+): ", re.M)
# A gate the watch passed, and the log it passed on (the line's last field).
_PASSED_RE = re.compile(r"^GATE (\S+): PASS(?: \(.*\))? on (.+)$", re.M)
_UNDECIDED_RE = re.compile(r"^undecided gates: (.*)$", re.M)
# The newest segment's activity: its log's name, and the timestamp of its last iteration line with any save it began
# then, or that it has logged no iteration.
_ACTIVITY_RE = re.compile(
    r"^ACTIVITY (?P<log>.+?): (?:last iteration (?P<iteration>\d+) logged "
    r"(?P<logged>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:; save (?P<save>in progress|finished))?|no iteration logged)$",
    re.M,
)
_LOGGED_FORMAT = "%Y-%m-%d %H:%M:%S"
_SACCT_FORMAT = "%Y-%m-%dT%H:%M:%S"
# The timestamp that opens every line the guard writes; a watch's output follows its tick's line unstamped.
_STAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z ", re.M)
# An alert the watch read in the training log: its subject, which names the alert while it stands, and the whole line.
_WATCH_ALERT_RE = re.compile(r"^ALERT (?P<subject>[^:\n]+): .*$", re.M)
# The watch lines that say why a tick stopped or held the stage: its stop conditions, the gates it failed or could not
# evaluate, and its other NOT EVALUATED lines (a stop check, or the watch as a whole).
_WATCH_REASON_RE = re.compile(r"^(?:STOP .*|GATE [^:\n]+: (?:FAIL|NOT EVALUATED).*|NOT EVALUATED .*)$", re.M)
# A tick whose watch ran: the watch's exit status, and the leading sha256 of the spec the tick judged by.
_RAN_TICK_RE = re.compile(r"^\S+ [A-Z]+: watch exit (\d+) through iteration .* spec (\S+)$")
# A container or activation failure must not exit 1, which reads as a stop.
_ACTIVATION_FAILED = 3


class Stall(NamedTuple):
    """How long the running segment may log no iteration before the guard cancels it (see the module docstring)."""

    iteration_minutes: int
    first_iteration_minutes: int
    save_minutes: int


class GuardConfig(NamedTuple):
    """A stage's guard config (see the module docstring); ``hold_from`` is None when the config holds nowhere,
    ``stall`` None when it cancels no stalled segment, ``save_check`` None when it checks no save, and ``notify``
    None when it mails no one."""

    watch: Path
    job_name: str
    since: str
    interval_seconds: int
    record: Path
    command_timeout_seconds: int
    hold_from: Optional[int]
    final_iteration: Optional[int]
    stall: Optional[Stall]
    save_check: Optional[SaveCheck]
    notify: Optional[Notify]


class Job(NamedTuple):
    """One job of the stage: its state, whether it has started and when (None when it has not), and its log."""

    job_id: int
    state: str
    started: bool
    start: Optional[datetime]
    log: Path


class Activity(NamedTuple):
    """The newest segment's activity as the watch reports it: its log's name, its last iteration and that line's
    time (both None when it has logged none), and a save it began then: "in progress", "finished" or None."""

    log_name: str
    iteration: Optional[int]
    logged: Optional[datetime]
    save: Optional[str]


class WatchResult(NamedTuple):
    """One run of the watch: its exit status (None when it was not run), the iteration it checked through, whether
    it ran, its output, the gates it passed with the log each passed on, the gates it names undecided (None when
    it names none, which leaves them unknown), and the newest segment's activity (None when it reports none)."""

    status: Optional[int]
    checked_iteration: Optional[int]
    ran: bool
    output: str
    passed: Dict[str, str]
    undecided: Optional[Tuple[str, ...]]
    activity: Optional[Activity]


class GuardState(NamedTuple):
    """What the guard carries from tick to tick: the last iteration a watch checked, the gates passed and the log
    each passed on, and the gates still undecided (None until a watch has run)."""

    last_iteration: Optional[int]
    decided: Dict[str, str]
    undecided: Optional[Tuple[str, ...]]


START = GuardState(last_iteration=None, decided={}, undecided=None)


def load_guard_config(path: Path) -> GuardConfig:
    """Read a guard config; the watch spec and record paths resolve against the repository root.

    Raises ValueError on an unknown key, a hold other than ``from_iteration``, a stall other than its three limits, or
    a malformed ``save_check`` or ``notify`` section, a ``save_check`` without ``final_iteration``; KeyError on a missing
    required key.
    """
    raw = yaml.safe_load(Path(path).read_text())
    keys = {
        "watch", "job_name", "since", "interval_seconds", "command_timeout_seconds", "record", "hold", "final_iteration",
        "stall", "save_check", "notify",
    }  # fmt: skip
    unknown = sorted(set(raw) - keys)
    if unknown:
        raise ValueError("{}: unknown keys {}".format(path, unknown))
    hold = raw.get("hold") or {}
    if hold and set(hold) != {"from_iteration"}:
        raise ValueError("{}: hold needs exactly from_iteration".format(path))
    stall = raw.get("stall") or {}
    if stall and set(stall) != set(Stall._fields):
        raise ValueError("{}: stall needs exactly {}".format(path, ", ".join(Stall._fields)))
    if "save_check" in raw and "final_iteration" not in raw:
        raise ValueError("{}: save_check needs final_iteration, the save the guard must see checked".format(path))
    return GuardConfig(
        watch=REPO_ROOT / raw["watch"],
        job_name=str(raw["job_name"]),
        since=str(raw["since"]),
        interval_seconds=int(raw["interval_seconds"]),
        command_timeout_seconds=int(raw["command_timeout_seconds"]),
        record=REPO_ROOT / raw["record"],
        hold_from=int(hold["from_iteration"]) if hold else None,
        final_iteration=int(raw["final_iteration"]) if "final_iteration" in raw else None,
        stall=Stall(**{field: int(stall[field]) for field in Stall._fields}) if stall else None,
        save_check=load_save_check(str(path), raw["save_check"]) if "save_check" in raw else None,
        notify=load_notify(str(path), raw["notify"]) if "notify" in raw else None,
    )


def parse_jobs(sacct_output: str, job_name: str) -> List[Job]:
    """The stage's jobs from ``sacct -X -n -P -o JobID,JobName,State,Start,StdOut`` output, in submission order,
    each log path expanded from its ``%j`` and ``%x`` patterns. Raises ValueError on a malformed line."""
    jobs = []
    for line in sacct_output.splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) != 5:
            raise ValueError("sacct line is not JobID|JobName|State|Start|StdOut: {!r}".format(line))
        job_id, name, state, start, stdout = fields
        if name != job_name:
            continue
        state = state.split()[0]
        log = stdout.replace("%j", job_id).replace("%x", name)
        started = start not in ("Unknown", "None", "")
        started_at = datetime.strptime(start, _SACCT_FORMAT) if started else None
        jobs.append(Job(int(job_id), state, started, started_at, Path(log)))
    return sorted(jobs, key=lambda job: job.job_id)


def parse_watch(status: int, output: str) -> WatchResult:
    """The watch's outcome from its exit status and output. A status of 0, 1 or 2 counts only beside the watch's
    summary line: without it the watch did not run (the container or the activation failed) and ``ran`` is False."""
    match = _SUMMARY_RE.search(output)
    ran = match is not None and status in (0, 1, 2)
    checked = None
    if match is not None and match.group(1) != "None":
        checked = int(match.group(1))
    undecided_match = _UNDECIDED_RE.search(output)
    undecided = None
    if undecided_match is not None:
        listed = undecided_match.group(1)
        undecided = () if listed == "none" else tuple(name.strip() for name in listed.split(","))
    passed = dict(_PASSED_RE.findall(output)) if ran else {}
    return WatchResult(status, checked, ran, output, passed, undecided, parse_activity(output) if ran else None)


def parse_activity(output: str) -> Optional[Activity]:
    """The newest segment's activity from the watch's ``ACTIVITY`` line, or None when the output holds none."""
    match = _ACTIVITY_RE.search(output)
    if match is None:
        return None
    if match.group("iteration") is None:
        return Activity(match.group("log"), None, None, None)
    logged = datetime.strptime(match.group("logged"), _LOGGED_FORMAT)
    return Activity(match.group("log"), int(match.group("iteration")), logged, match.group("save"))


def decided_in_record(record: Path, spec: str) -> Dict[str, str]:
    """The gates the watch passed in the ticks ``record`` holds that judged by the watch spec whose sha256 begins
    ``spec``, each with the log it passed on (a later tick's winning), read from each such tick whose watch ran as
    that tick read it; empty when there is no record. A gate passed under another spec is judged again."""
    if not record.exists():
        return {}
    text = record.read_text()
    starts = [match.start() for match in _STAMP_RE.finditer(text)] + [len(text)]
    decided: Dict[str, str] = {}
    for begin, end in zip(starts, starts[1:]):
        line, _, output = text[begin:end].partition("\n")
        ran = _RAN_TICK_RE.match(line)
        if ran is not None and ran.group(2) == spec:
            decided.update(parse_watch(int(ran.group(1)), output).passed)
    return decided


def watch_reasons(result: WatchResult) -> List[str]:
    """The lines of the watch's output that say why it stopped or held the stage: its stop conditions, the gates it
    failed or could not evaluate, and its other NOT EVALUATED lines; none when the watch did not run."""
    return _WATCH_REASON_RE.findall(result.output) if result.ran else []


def could_not_evaluate(reason: str) -> WatchResult:
    """The result of a tick that could not be evaluated: the stage's jobs could not be listed, or the watch could
    not be run."""
    return WatchResult(None, None, False, reason, {}, None, None)


def advance(state: GuardState, result: WatchResult) -> GuardState:
    """The state after a tick's watch result: a watch that ran replaces the undecided gates and adds the gates it
    passed; one that did not leaves both as they were."""
    if not result.ran:
        return state
    iteration = result.checked_iteration if result.checked_iteration is not None else state.last_iteration
    decided = dict(state.decided)
    decided.update(result.passed)
    return GuardState(iteration, decided, result.undecided)


def decide(result: WatchResult, state: GuardState, config: GuardConfig) -> str:
    """``continue``, ``alert``, ``stop`` or ``hold`` for one tick's watch result, ``state`` being the guard's state
    after it (see ``advance``)."""
    if result.ran and result.status == 0:
        return "continue"
    if result.ran and result.status == 1:
        return "stop"
    iteration = state.last_iteration
    holding = config.hold_from is not None and iteration is not None and iteration >= config.hold_from
    gate_open = state.undecided is None or bool(state.undecided)
    return "hold" if holding and gate_open else "alert"


Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess"]


def run_command(command: Sequence[str], timeout_seconds: int) -> "subprocess.CompletedProcess":
    """Run a command, its stderr merged into its stdout (Python 3.6 has no ``capture_output``). Raises
    subprocess.TimeoutExpired, after killing it, when it outlives ``timeout_seconds``."""
    return subprocess.run(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        check=False,
        timeout=timeout_seconds,
    )


def stage_jobs(config: GuardConfig, run: Runner) -> List[Job]:
    """Every job of the stage's name the current user has submitted since ``config.since``.

    Raises RuntimeError when sacct fails, ValueError on output it cannot read."""
    result = run(
        [
            "sacct", "-X", "-n", "-P", "-u", getpass.getuser(), "--name", config.job_name, "-S", config.since,
            "-o", "JobID,JobName,State,Start,StdOut",
        ]
    )  # fmt: skip
    if result.returncode != 0:
        raise RuntimeError("sacct failed ({}): {}".format(result.returncode, result.stdout.strip()))
    return parse_jobs(result.stdout, config.job_name)


def run_watch(config: GuardConfig, logs: List[Path], decided: Dict[str, str], run: Runner) -> WatchResult:
    """run_watch.py on the logs inside the container, passing the gates already decided."""
    arguments = ["--spec", str(config.watch)]
    for log in logs:
        arguments += ["--log", str(log)]
    for gate, log in sorted(decided.items()):
        arguments += ["--decided", "{}={}".format(gate, log)]
    payload = (
        "cd {repo}; source pipeline_env_activate.sh || exit {failed}; python scripts/telemetry/run_watch.py {args}"
    )
    result = run(
        [
            str(REPO_ROOT / "pipeline_env_exec.sh"),
            payload.format(
                repo=shlex.quote(str(REPO_ROOT)),
                failed=_ACTIVATION_FAILED,
                args=" ".join(shlex.quote(argument) for argument in arguments),
            ),
        ]
    )
    return parse_watch(result.returncode, result.stdout)


def live_jobs(config: GuardConfig, run: Runner) -> List[int]:
    """The IDs of every job of the stage's name the current user has queued or running, the successors pending on
    a singleton dependency included. Raises SlurmError when squeue fails and ValueError on output it cannot read."""
    return queued_job_ids(config.job_name, run)


class CancelFailed(RuntimeError):
    """A stop or hold could not cancel the stage's live jobs."""


def cancel_jobs(job_ids: List[int], run: Runner) -> None:
    """Cancel jobs by ID. Raises CancelFailed when scancel fails or cannot run."""
    try:
        result = run(["scancel"] + [str(job_id) for job_id in job_ids])
    except subprocess.SubprocessError as error:
        raise CancelFailed("could not cancel {}: {}: {}".format(job_ids, type(error).__name__, error))
    if result.returncode != 0:
        raise CancelFailed("scancel {} failed: {}".format(job_ids, result.stdout.strip()))


def cancel_live_jobs(config: GuardConfig, run: Runner) -> List[int]:
    """Cancel, by job ID, every live job of the stage; return the IDs. Raises CancelFailed when the jobs cannot be
    listed or scancel fails."""
    try:
        live = live_jobs(config, run)
    except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise CancelFailed("could not cancel the stage's jobs: {}: {}".format(type(error).__name__, error))
    if live:
        cancel_jobs(live, run)
    return live


def stall_reason(job: Job, activity: Activity, stall: Stall, now: datetime) -> Optional[str]:
    """Why the running segment ``job`` counts as stalled at ``now``, given its activity, or None while it does not."""
    if activity.logged is None:
        minutes = (now - job.start).total_seconds() / 60
        if minutes <= stall.first_iteration_minutes:
            return None
        return "has logged no iteration in the {:.0f} min since it started (limit {})".format(
            minutes, stall.first_iteration_minutes
        )
    minutes = (now - activity.logged).total_seconds() / 60
    # The time since the last iteration line includes a save begun then, finished or not, until the next iteration.
    if activity.save is not None:
        if minutes <= stall.save_minutes:
            return None
        if activity.save == "in progress":
            return "has been saving iteration {} for {:.0f} min (limit {})".format(
                activity.iteration, minutes, stall.save_minutes
            )
        return "has logged no iteration for {:.0f} min after iteration {} and its save (limit {})".format(
            minutes, activity.iteration, stall.save_minutes
        )
    if minutes <= stall.iteration_minutes:
        return None
    return "has logged no iteration for {:.0f} min after iteration {} (limit {})".format(
        minutes, activity.iteration, stall.iteration_minutes
    )


def job_nodes(job_id: int, run: Runner) -> str:
    """The nodes a job runs on, as squeue names them, or why they could not be read."""
    try:
        result = run(["squeue", "--noheader", "--jobs", str(job_id), "--format", "%N"])
    except subprocess.SubprocessError as error:
        return "nodes not read ({})".format(type(error).__name__)
    if result.returncode != 0:
        return "nodes not read ({})".format(result.stdout.strip())
    return result.stdout.strip() or "no node listed"


def log_tail(log: Path, count: int) -> str:
    """The last ``count`` lines of a segment's log, where every rank's output lands, or why they could not be read."""
    try:
        lines = log.read_text(errors="replace").splitlines()
    except OSError as error:
        return "the log could not be read: {}".format(error)
    return "\n".join(lines[-count:])


def sha256_of(path: Path) -> str:
    """The hex sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spec_tag(watch: Path) -> str:
    """The leading 12 hex digits of the watch spec's sha256, which each tick line ends with."""
    return sha256_of(watch)[:12]


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _record(config: GuardConfig, line: str, detail: str = "") -> None:
    config.record.parent.mkdir(parents=True, exist_ok=True)
    with open(str(config.record), "a") as handle:
        handle.write("{} {}\n".format(_stamp(), line))
        if detail:
            handle.write(detail if detail.endswith("\n") else detail + "\n")
    print("{} {}".format(_stamp(), line), flush=True)


def _record_lines(config: GuardConfig, lines: List[str]) -> None:
    for line in lines:
        _record(config, line)


def notifier_for(config: GuardConfig) -> Notifier:
    """The notifier of the stage's ``notify`` section, which writes its lines to the guard's record."""
    return Notifier(config.notify, config.job_name, config.record, lambda line: _record(config, line))


class NoStartedSegment(RuntimeError):
    """No job of the stage's name has started: the guard was started too early, or under the wrong name or user."""


def tick(
    config: GuardConfig, state: GuardState, run: Runner, now: datetime, notifier: Optional[Notifier] = None
) -> Tuple[str, GuardState, bool]:
    """One evaluation at ``now`` (UTC, as the logs and sacct give times): (action, the guard's state after it, whether
    the stage is done). ``notifier``, when given, mails what the tick finds.

    Raises NoStartedSegment when the stage has no started segment, and CancelFailed when a stop, hold or stall could
    not cancel its jobs."""
    started, spec = [], "unread"
    try:
        spec = spec_tag(config.watch)
        started = [job for job in stage_jobs(config, run) if job.started]
    except Exception as error:  # noqa: BLE001 - judged by the hold window like a watch that could not run
        result = could_not_evaluate("{}: {}".format(type(error).__name__, error))
    else:
        if not started:
            raise NoStartedSegment("no segment of {} has started".format(config.job_name))
        try:
            result = run_watch(config, [job.log for job in started], state.decided, run)
        except Exception as error:  # noqa: BLE001 - judged by the hold window like a watch that could not run
            result = could_not_evaluate("{}: {}".format(type(error).__name__, error))
    state = advance(state, result)
    action = decide(result, state, config)
    watch_alerting = action == "alert"
    saves = NO_SAVE_CHECK
    if action in ("continue", "alert") and config.save_check is not None:
        saves = check_saves(config.save_check, config.job_name, config.final_iteration, run)
        if saves.stop is not None:
            action = "stop"
        elif saves.alerting:
            action = "alert"
    segments = ", ".join("{}:{}".format(job.job_id, job.state) for job in started)
    if result.ran:
        summary = "watch exit {} through iteration {}".format(result.status, result.checked_iteration)
    elif result.status is None:
        summary = "could not evaluate: {}".format(result.output)
    else:
        summary = "watch could not run (exit {})".format(result.status)
    undecided = "unknown" if state.undecided is None else ", ".join(state.undecided) or "none"
    line = "{}: {}; undecided gates {} [{}] spec {}".format(action.upper(), summary, undecided, segments, spec)
    if saves.stop is not None:
        line += "; save check: {}".format(saves.stop)
    detail = result.output if result.status is not None else ""
    stalled = None
    if action in ("continue", "alert") and config.stall is not None and result.ran and result.activity is None:
        line += "; stall not judged: the watch reported no activity"
    if action in ("continue", "alert") and config.stall is not None and result.activity is not None:
        newest = started[-1]
        if newest.state == "RUNNING" and newest.log.name == result.activity.log_name:
            reason = stall_reason(newest, result.activity, config.stall, now)
            stalled = (newest, reason) if reason is not None else None
    if stalled is not None:
        job, reason = stalled
        nodes = job_nodes(job.job_id, run)
        try:
            cancel_jobs([job.job_id], run)
        except CancelFailed:
            _record(config, line, detail)
            _record_lines(config, saves.lines)
            raise
        _record(config, line, detail)
        _record_lines(config, saves.lines)
        stall_line = "STALL: {} {}; cancelled {} on {}; its successor resumes from the latest save".format(
            job.log.name, reason, job.job_id, nodes
        )
        _record(config, stall_line, "last lines of {}:\n{}".format(job.log, log_tail(job.log, 20)))
        if notifier is not None:
            notifier.event("STALL", [stall_line], now)
        return "stall", state, False
    if action in ("stop", "hold"):
        try:
            cancelled = cancel_live_jobs(config, run)
        except CancelFailed:
            _record(config, line, detail)
            _record_lines(config, saves.lines)
            raise
        _record(config, line, detail)
        _record_lines(config, saves.lines)
        cancelled_line = "{}: cancelled {}".format(action.upper(), cancelled or "nothing (no live job)")
        _record(config, cancelled_line)
        if notifier is not None:
            notifier.event(action.upper(), [line, *watch_reasons(result), *saves.lines, cancelled_line], now)
        return action, state, False
    _record(config, line, detail)
    _record_lines(config, saves.lines)
    if notifier is not None:
        standing = {alert: [alert] for alert in saves.lines if alert.startswith("SAVE CHECK ALERT")}
        if watch_alerting:
            standing["watch"] = [line]
        if result.ran:
            for match in _WATCH_ALERT_RE.finditer(result.output):
                standing["ALERT " + match.group("subject")] = [match.group(0)]
        notifier.alerts(standing, now)
    done = (
        saves.complete
        and config.final_iteration is not None
        and result.ran
        and result.status == 0
        and state.last_iteration is not None
        and state.last_iteration >= config.final_iteration
        and not live_jobs(config, run)
    )
    return action, state, done


EXIT_STATUS = {"stop": 1, "hold": 3}
# A stop or hold whose cancellation failed: the stage may still be running, so a person must act now.
CANCEL_FAILED = 4
# The guard itself failed; the stage is no longer guarded.
GUARD_FAILED = 5


def guard(config_path: Path, config: GuardConfig, once: bool) -> int:
    """Guard the stage until a stop, a hold or its end (one tick when ``once``), and return its exit status.

    Raises CancelFailed when a stop, hold or stall could not cancel the stage's jobs."""
    decided = decided_in_record(config.record, spec_tag(config.watch))
    start = "START guard {} (sha256 {}); watch spec {} (sha256 {}); code {}; decided from the record: {}".format(
        config_path,
        sha256_of(config_path),
        config.watch,
        sha256_of(config.watch),
        code_revision(str(REPO_ROOT)),
        ", ".join("{}={}".format(gate, log) for gate, log in sorted(decided.items())) or "none",
    )
    check = config.save_check
    if check is not None:
        start += "; save check spec {} (sha256 {}) of {} into {}, first reference {}, submitted with {}".format(
            check.spec,
            sha256_of(check.spec),
            check.save_root,
            check.records,
            check.first_reference or NO_REFERENCE,
            " ".join(check.submit),
        )
    if config.notify is not None:
        start += "; mails {} at {}, standing alerts every {} min".format(
            config.notify.recipient, config.notify.inbox, config.notify.repeat_minutes
        )
    _record(config, start)
    state = START._replace(decided=decided)
    notifier = notifier_for(config)
    while True:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        try:
            action, state, done = tick(
                config, state, lambda command: run_command(command, config.command_timeout_seconds), now, notifier
            )
        except CancelFailed as error:
            line = "CANCEL FAILED: {}; the stage may still be running".format(error)
            _record(config, line)
            notifier.event("CANCEL FAILED", [line], now)
            raise
        if action in EXIT_STATUS:
            return EXIT_STATUS[action]
        if done:
            _record(config, "DONE: the watch checked iteration {} and no job is live".format(state.last_iteration))
            return 0
        if once:
            return 2 if action in ("alert", "stall") else 0
        time.sleep(config.interval_seconds)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the guard and return the exit status the module docstring names."""
    parser = argparse.ArgumentParser(description="Guard a training stage with its watch spec while it trains.")
    parser.add_argument("--config", type=Path, required=True, help="The stage's guard config YAML")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Evaluate once and exit with that tick's status")
    mode.add_argument(
        "--plan-save-checks", action="store_true", help="Print each save's state and the check due now, reading only"
    )
    args = parser.parse_args(argv)
    if args.plan_save_checks:
        config = load_guard_config(args.config)
        if config.save_check is None:
            raise ValueError("{} has no save_check section".format(args.config))
        run = lambda command: run_command(command, config.command_timeout_seconds)  # noqa: E731
        print_save_plan(config.save_check, config.job_name, config.final_iteration, run)
        return 0
    config = None
    try:
        config = load_guard_config(args.config)
        return guard(args.config, config, args.once)
    except CancelFailed:
        return CANCEL_FAILED
    except Exception as error:  # noqa: BLE001 - the guard's own failure has its own status, never a stop's
        line = "GUARD FAILED: {}: {}; the stage is unguarded".format(type(error).__name__, error)
        print(line, file=sys.stderr)
        if config is not None:
            try:
                _record(config, line)
                notifier_for(config).event("GUARD FAILED", [line], datetime.now(timezone.utc).replace(tzinfo=None))
            except OSError as record_error:
                print("GUARD FAILED: the record cannot be written: {}".format(record_error), file=sys.stderr)
        return GUARD_FAILED


if __name__ == "__main__":
    sys.exit(main())
