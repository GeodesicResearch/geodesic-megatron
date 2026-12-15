# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Check each complete save of a training stage with a one-node job, for the stage's guard.

A guard config's ``save_check`` section names ``spec``, ``training_config``, ``records``, ``first_reference`` and
``submit``. A save counts as complete once Megatron's tracker names its iteration or a later one. The check submits one
job for each complete save, in iteration order. It runs one job at a time. Each job runs
``scripts/checkpoint/save_maxabs.py`` through the one-node tool job (``configs/control_pretraining/corpus_job.sbatch``).
The check submits that job with the ``submit`` words.

The job tables the largest absolute value of each model tensor of the save. It then judges that table against the
table of the latest earlier save that passed. The check judges the stage's first save against ``first_reference``.
That is the table of the save the stage starts from, or ``none`` for random weights.

The ``records`` folder holds each save's job id, job log, table and verdict. A person can also write a verdict into
``records`` by hand. The check reads it as it reads the verdict of a job. The check is complete once the final save
and every save of the stage on disk have a PASS.

A FAIL verdict on a save of the stage stops the stage. A FAIL on the save the stage starts from stops the stage too.
The stage gate passes a final save before that save's check ends, so a stage can start from a failed save. A check
that ends without a PASS or a FAIL is an alert. A check that waits for a passing reference is an alert too.

The stage guard (``scripts/training/stage_guard.py``) runs under the host Python 3.6, so this module keeps to the
standard library, PyYAML and Python 3.6.
"""

import re
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
# Run as a script, only scripts/training/ is on sys.path; the repo root makes the shared modules importable.
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from scripts.mapping_keys import require_keys  # noqa: E402
from scripts.mapping_values import require_absolute_path, require_string  # noqa: E402
from scripts.slurm_jobs import Runner, forced_submission_env, queued_job_ids, submission_job_id  # noqa: E402

from pipeline.checkpoint_tracker import (  # noqa: E402
    CheckpointDirectoryMissing,
    completed_iterations,
    iteration_number,
)


# The one-node job that runs a repository tool, and the tool that checks a save.
TOOL_JOB = Path("configs/control_pretraining/corpus_job.sbatch")
SAVE_MAXABS = Path("scripts/checkpoint/save_maxabs.py")
# The reference that scripts/checkpoint/save_maxabs.py reads as "no earlier save".
NO_REFERENCE = "none"
# The first words of save_maxabs.py's verdict lines: scripts/telemetry/gate_outcome.py's OUTCOMES, which Python 3.6
# cannot import. tests/unit_tests/test_save_maxabs.py checks that both constants are equal to save_maxabs.py's own.
VERDICT_OUTCOMES = ("PASS", "FAIL", "NOT EVALUATED")
SAVE_CHECK_KEYS = frozenset({"spec", "training_config", "records", "first_reference", "submit"})
# The records of a save's check that the plan reads: its job id and its verdict.
_SAVE_RECORD_RE = re.compile(r"^iter_(\d{7})\.(job|verdict)$")


class SaveCheck(NamedTuple):
    """How the guard checks each save of the stage: save_maxabs.py's spec, the stage's ``checkpoint.save`` folder,
    the folder of each save's records, the table of the save the stage starts from (None for a stage that starts from
    random weights) and the words that submit a check job."""

    spec: Path
    save_root: Path
    records: Path
    first_reference: Optional[Path]
    submit: Tuple[str, ...]


class SaveRecords(NamedTuple):
    """What the check reads on one tick: the iterations of the stage's complete saves on disk, each check's job id
    and verdict line by iteration, and the verdict on the save the stage starts from (None when it has none, or when
    the stage starts from random weights)."""

    on_disk: List[int]
    jobs: Dict[int, int]
    verdicts: Dict[int, str]
    first_verdict: Optional[str]


class SavePlan(NamedTuple):
    """What the check decides on one tick: each save's state as (iteration, state) in iteration order, the verdict
    that stops the stage (None when none does), the alerts, the check due now as (iteration, reference) (None when
    none is due), and whether the final save and every save on disk have a passing verdict."""

    saves: List[Tuple[int, str]]
    stop: Optional[str]
    alerts: List[str]
    due: Optional[Tuple[int, str]]
    complete: bool


class SaveTick(NamedTuple):
    """One tick of the check: the verdict that stops the stage (None when none does), the lines to record, whether
    any of them is an alert, and whether the final save and every save on disk have a passing verdict."""

    stop: Optional[str]
    lines: List[str]
    alerting: bool
    complete: bool


# The tick of a guard that checks no save.
NO_SAVE_CHECK = SaveTick(None, [], False, True)


def load_save_check(where: str, raw: Any) -> SaveCheck:
    """A guard config's ``save_check`` section; ``where`` names the config in an error. The save folder is the
    ``checkpoint.save`` that the section's ``training_config`` states, read as raw YAML as the stage gate reads it.
    The spec, training config, records and first reference resolve against the repository root.

    Raises ValueError on a key other than ``SAVE_CHECK_KEYS``, a missing key, a training config whose
    ``checkpoint.save`` is not an absolute path, a first reference that is neither ``none`` nor a ``.json`` table, or
    ``submit`` words that are not a non-empty list of non-empty strings.
    """
    section = require_keys(raw, "{}: save_check".format(where), SAVE_CHECK_KEYS)
    training_config = require_string(section["training_config"], "{}: save_check.training_config".format(where))
    training = yaml.safe_load((REPO_ROOT / training_config).read_text())
    save = (training.get("checkpoint") or {}).get("save") if isinstance(training, dict) else None
    save_root = require_absolute_path(save, "{}: the checkpoint.save of {}".format(where, training_config))
    first = require_string(section["first_reference"], "{}: save_check.first_reference".format(where))
    if first != NO_REFERENCE and not first.endswith(".json"):
        raise ValueError(
            "{}: save_check.first_reference must be {} or a save's .json table, not {}".format(
                where, NO_REFERENCE, first
            )
        )
    submit = section["submit"]
    if not isinstance(submit, list) or not submit:
        raise ValueError("{}: save_check.submit must be a non-empty list of words, not {!r}".format(where, submit))
    return SaveCheck(
        spec=REPO_ROOT / require_string(section["spec"], "{}: save_check.spec".format(where)),
        save_root=Path(save_root),
        records=REPO_ROOT / require_string(section["records"], "{}: save_check.records".format(where)),
        first_reference=None if first == NO_REFERENCE else REPO_ROOT / first,
        submit=tuple(
            require_string(word, "{}: save_check.submit[{}]".format(where, index)) for index, word in enumerate(submit)
        ),
    )


def check_job_name(stage: str) -> str:
    """The name of the check jobs of the stage whose jobs are named ``stage``. It differs from the stage's name, so
    sacct and squeue list a check job apart from the stage's segments, and a stop or hold lets a running check end."""
    return "{}-maxabs".format(stage)


def save_record(records: Path, iteration: int, suffix: str) -> Path:
    """A record of the check of the save at ``iteration``: ``.job`` (its job id), ``.json`` (its table), ``.verdict``
    or ``-%j.out`` (its job log)."""
    return records / "iter_{:07d}{}".format(iteration, suffix)


def read_verdict(path: Path) -> Optional[str]:
    """The verdict line at ``path``, or None when there is no such file. Raises ValueError when the line starts with
    none of ``VERDICT_OUTCOMES``."""
    if not path.exists():
        return None
    line = path.read_text().strip()
    if not line.startswith(VERDICT_OUTCOMES):
        raise ValueError("{} holds no verdict: {!r}".format(path, line[:200]))
    return line


def read_save_records(check: SaveCheck) -> SaveRecords:
    """The check's records as they are now. A save folder that is not on disk yet holds no complete save.

    Raises ValueError when the tracker, a job id or a verdict cannot be read as one."""
    try:
        on_disk = [iteration_number(folder) for folder in completed_iterations(check.save_root)]
    except CheckpointDirectoryMissing:
        on_disk = []
    jobs: Dict[int, int] = {}
    verdicts: Dict[int, str] = {}
    if check.records.exists():
        for record in check.records.iterdir():
            match = _SAVE_RECORD_RE.match(record.name)
            if match is None:
                continue
            if match.group(2) == "job":
                jobs[int(match.group(1))] = int(record.read_text().strip())
            else:
                verdicts[int(match.group(1))] = read_verdict(record)
    first_verdict = None
    if check.first_reference is not None:
        first_verdict = read_verdict(check.first_reference.with_suffix(".verdict"))
    return SaveRecords(on_disk, jobs, verdicts, first_verdict)


def plan_save_checks(check: SaveCheck, records: SaveRecords, final_iteration: int, live: List[int]) -> SavePlan:
    """The check's plan from ``records`` and ``live``, the IDs of the stage's check jobs that squeue listed as queued
    or running before the records were read. A job missing from ``live`` that left no verdict had ended before its
    verdict was looked for.

    The check due is that of the stage's earliest complete save on disk with no job and no verdict, while no earlier
    save's check is live. Its reference is the table of the latest earlier save whose verdict passed. The stage's
    first save is judged against ``first_reference``. A later save with no passing save before it waits.
    """
    first = records.first_verdict
    if first is not None and first.startswith("FAIL"):
        return SavePlan([], "the save the stage starts from failed its check: " + first, [], None, False)
    failed = sorted(iteration for iteration, line in records.verdicts.items() if line.startswith("FAIL"))
    if failed:
        return SavePlan([], records.verdicts[failed[0]], [], None, False)
    passed = {iteration for iteration, line in records.verdicts.items() if line.startswith("PASS")}
    known = set(records.on_disk) | set(records.jobs) | set(records.verdicts)
    saves, alerts = [], []
    due_iteration, waiting = None, False
    for iteration in sorted(known):
        job = records.jobs.get(iteration)
        if iteration in records.verdicts:
            saves.append((iteration, records.verdicts[iteration]))
            if iteration not in passed:
                alerts.append("the check of iteration {} could not judge the save: {}".format(
                    iteration, records.verdicts[iteration]))  # fmt: skip
        elif job is not None and job in live:
            saves.append((iteration, "job {} queued or running".format(job)))
            waiting = True
        elif job is not None:
            log = save_record(check.records, iteration, "-{}.out".format(job))
            saves.append((iteration, "job {} ended without a verdict".format(job)))
            alerts.append("the check of iteration {} (job {}) ended without a verdict; see {}".format(
                iteration, job, log))  # fmt: skip
        else:
            saves.append((iteration, "not checked"))
            if due_iteration is None and not waiting:
                due_iteration = iteration
    due = None
    if due_iteration is not None:
        earlier = [iteration for iteration in passed if iteration < due_iteration]
        if earlier:
            due = (due_iteration, str(save_record(check.records, max(earlier), ".json")))
        elif any(iteration < due_iteration for iteration in known):
            alerts.append("the check of iteration {} waits: no earlier save of the stage has a passing verdict".format(
                due_iteration))  # fmt: skip
        elif check.first_reference is None:
            due = (due_iteration, NO_REFERENCE)
        elif first is not None and first.startswith("PASS"):
            due = (due_iteration, str(check.first_reference))
        else:
            alerts.append("the check of iteration {} waits for a passing verdict on the save the stage starts from "
                          "({})".format(due_iteration, check.first_reference.with_suffix(".verdict")))  # fmt: skip
    complete = final_iteration in passed and set(records.on_disk) | set(records.jobs) <= passed
    return SavePlan(saves, None, alerts, due, complete)


def save_check_command(check: SaveCheck, stage: str, iteration: int, reference: str) -> List[str]:
    """The submission of the check of the save at ``iteration`` against ``reference``. It is forced, as every
    one-node job of the campaign is (``slurm_jobs.forced_submission_env``). It carries the ``submit`` words, writes
    the job log into the records and names every path absolute, so the command runs from any folder."""
    environment = forced_submission_env(REPO_ROOT)
    return (
        ["env"]
        + ["{}={}".format(name, value) for name, value in sorted(environment.items())]
        + list(check.submit)
        + [
            "--job-name={}".format(check_job_name(stage)),
            "--output={}".format(save_record(check.records, iteration, "-%j.out")),
            str(REPO_ROOT / TOOL_JOB),
            str(REPO_ROOT / SAVE_MAXABS),
            "--spec", str(check.spec),
            "--save", str(check.save_root / "iter_{:07d}".format(iteration)),
            "--reference", reference,
            "--table", str(save_record(check.records, iteration, ".json")),
            "--verdict", str(save_record(check.records, iteration, ".verdict")),
        ]
    )  # fmt: skip


def submit_save_check(check: SaveCheck, stage: str, iteration: int, reference: str, run: Runner) -> int:
    """Submit the check of the save at ``iteration`` and record its job id; return the id. Raises SlurmError when
    the submission fails or names no single job."""
    check.records.mkdir(parents=True, exist_ok=True)
    result = run(save_check_command(check, stage, iteration, reference))
    job_id = int(submission_job_id(check.submit[0], result))
    save_record(check.records, iteration, ".job").write_text("{}\n".format(job_id))
    return job_id


def check_saves(check: SaveCheck, stage: str, final_iteration: int, run: Runner) -> SaveTick:
    """One tick of the check of the saves of the stage whose jobs are named ``stage``: plan it, and submit the check
    that is due. A check that cannot be evaluated or submitted is an alert."""
    try:
        live = queued_job_ids(check_job_name(stage), run)
        plan = plan_save_checks(check, read_save_records(check), final_iteration, live)
    except Exception as error:  # noqa: BLE001 - a save check that cannot be evaluated is an alert
        return SaveTick(
            None, ["SAVE CHECK ALERT: not evaluated: {}: {}".format(type(error).__name__, error)], True, False
        )
    lines = ["SAVE CHECK ALERT: {}".format(alert) for alert in plan.alerts]
    if plan.stop is not None:
        return SaveTick(plan.stop, lines, bool(lines), False)
    if plan.due is not None:
        iteration, reference = plan.due
        try:
            job_id = submit_save_check(check, stage, iteration, reference, run)
        except Exception as error:  # noqa: BLE001 - the next tick submits it again
            lines.append("SAVE CHECK ALERT: the check of iteration {} was not submitted: {}: {}".format(
                iteration, type(error).__name__, error))  # fmt: skip
        else:
            lines.append(
                "SAVE CHECK: submitted job {} for iteration {} against {}".format(job_id, iteration, reference)
            )
    return SaveTick(None, lines, any(line.startswith("SAVE CHECK ALERT") for line in lines), plan.complete)


def print_save_plan(check: SaveCheck, stage: str, final_iteration: int, run: Runner) -> None:
    """Print each save's state and the check that is due now. It only reads the queue and the records."""
    live = queued_job_ids(check_job_name(stage), run)
    plan = plan_save_checks(check, read_save_records(check), final_iteration, live)
    print("save check of {} into {}; live check jobs: {}".format(check.save_root, check.records, live or "none"))
    for iteration, state in plan.saves:
        print("iteration {}: {}".format(iteration, state))
    if plan.stop is not None:
        print("STOP: {}".format(plan.stop))
    for alert in plan.alerts:
        print("ALERT: {}".format(alert))
    submission = "nothing"
    if plan.due is not None:
        submission = " ".join(shlex.quote(word) for word in save_check_command(check, stage, *plan.due))
    print("due: {}".format(submission))
    print("every save checked: {}".format("yes" if plan.complete else "no"))
