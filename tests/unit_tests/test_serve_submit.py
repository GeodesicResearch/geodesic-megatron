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

"""A serve job is submitted from its configuration alone, and a bad configuration never reaches the queue.

`scripts/serve/serve_submit.py` reads the node count, walltime, job name and log directory from the configuration and
builds the `isambard_sbatch` command for `serve_job.sbatch`. A job can wait hours for its nodes, so everything that can
be checked before the wait must be. The tests build the command for configurations in `tmp_path` and run the batch
script itself with a stub interpreter, to see the arguments it hands the orchestrator. `isambard_sbatch` is not
called: it exists only on the cluster's login and compute nodes and would queue a real job.
"""

from __future__ import annotations

import importlib
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit_tests.serve_fixtures import SERVE_SCRIPTS, ULTRA_4NODE, write_serve_config


serve_submit = importlib.import_module("serve_submit")
serve_config = importlib.import_module("serve_config")


def test_the_submit_command_takes_its_shape_from_the_configuration(tmp_path):
    config = write_serve_config(tmp_path, ULTRA_4NODE)
    command = serve_submit.submit_command(serve_config.load_plan(config), config, "/opt/python3")
    assert command[:5] == [
        "isambard_sbatch",
        "--nodes=4",
        "--time=03:00:00",
        "--job-name=serve-ultra-4node",
        f"--output={tmp_path}/logs/%x-%j.out",
    ]
    assert command[5] == str(SERVE_SCRIPTS / "serve_job.sbatch")
    assert command[6:] == ["/opt/python3", str(SERVE_SCRIPTS), str(config.resolve())]
    assert not (tmp_path / "logs").exists()  # building the command touches nothing


def test_a_relative_configuration_path_reaches_the_job_as_an_absolute_one(tmp_path, monkeypatch):
    config = write_serve_config(tmp_path, ULTRA_4NODE)
    monkeypatch.chdir(tmp_path)
    plan = serve_config.load_plan(Path("serve.yaml"))
    assert serve_submit.submit_command(plan, Path("serve.yaml"), sys.executable)[-1] == str(config.resolve())


def submitted_nothing(monkeypatch) -> list:
    """Replace the isambard_sbatch call and return the list it appends to (see test_main_runs_the_command...)."""
    ran: list = []
    # subprocess.run is the boundary: the real call would queue a job through isambard_sbatch.
    monkeypatch.setattr(serve_submit.subprocess, "run", lambda command, check: ran.append(command))
    return ran


def test_a_configuration_that_fails_validation_is_not_submitted_and_leaves_no_directory(tmp_path, monkeypatch):
    config = write_serve_config(tmp_path, ULTRA_4NODE, mutate=lambda c: c["slurm"].update(nodes=3))
    ran = submitted_nothing(monkeypatch)
    with pytest.raises(serve_config.ConfigError, match="GPUs"):
        serve_submit.main(str(config))
    assert ran == [] and not (tmp_path / "logs").exists()


def test_a_missing_model_is_caught_before_the_queue_wait(tmp_path, monkeypatch):
    config = write_serve_config(tmp_path, ULTRA_4NODE)
    (tmp_path / "models" / "FAKE-MODEL" / "config.json").unlink()
    ran = submitted_nothing(monkeypatch)
    with pytest.raises(serve_config.ConfigError, match="no config.json"):
        serve_submit.main(str(config))
    assert ran == [] and not (tmp_path / "logs").exists()


def test_main_runs_the_command_and_returns_its_status(tmp_path, monkeypatch, capsys):
    config = write_serve_config(tmp_path, ULTRA_4NODE)
    ran = []
    # subprocess.run is the boundary: the real call would queue a job through isambard_sbatch.
    monkeypatch.setattr(
        serve_submit.subprocess,
        "run",
        lambda command, check: ran.append(command) or subprocess.CompletedProcess(command, 7),
    )
    assert serve_submit.main(str(config)) == 7
    assert (tmp_path / "logs").is_dir()  # SLURM opens the output file before the job runs
    assert ran[0][0] == "isambard_sbatch" and ran[0][-3] == sys.executable
    assert "submitting: isambard_sbatch" in capsys.readouterr().out


def test_the_batch_script_hands_the_orchestrator_the_interpreter_directory_and_configuration_it_was_given(tmp_path):
    stub = tmp_path / "python-stub"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$(dirname "$0")/arguments"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    done = subprocess.run(
        ["bash", str(SERVE_SCRIPTS / "serve_job.sbatch"), str(stub), "/scripts dir", "/configs/serve.yaml"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "arguments").read_text().splitlines() == [
        "/scripts dir/serve_orchestrator.py",
        "/configs/serve.yaml",
    ]


def test_the_batch_script_refuses_to_run_without_its_three_arguments(tmp_path):
    done = subprocess.run(
        ["bash", str(SERVE_SCRIPTS / "serve_job.sbatch"), "python"], capture_output=True, text=True, check=False
    )
    assert done.returncode != 0
