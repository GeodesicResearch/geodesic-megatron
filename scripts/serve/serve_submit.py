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

"""Validate a serve configuration and submit it as one job: the nodes, walltime and name come from the file.

The job runs under the same interpreter that submits it, which needs PyYAML and nothing else beyond the standard library.

Usage: serve_submit.py <config.yaml>
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from serve_config import Plan, load_plan, verify_paths


HERE = Path(__file__).resolve().parent


def submit_command(plan: Plan, config_path: Path, python: str) -> list[str]:
    """The isambard_sbatch command line that runs ``config_path`` (already loaded as ``plan``) under ``python``."""
    slurm, run = plan.config["slurm"], plan.config["run"]
    return [
        "isambard_sbatch",
        f"--nodes={slurm['nodes']}",
        f"--time={slurm['time']}",
        f"--job-name=serve-{run['name']}",
        f"--output={run['log_dir']}/%x-%j.out",
        str(HERE / "serve_job.sbatch"),
        python,
        str(HERE),
        str(config_path.resolve()),
    ]


def main(config_path: str) -> int:
    """Validate the configuration and the paths it names, then submit the job; return isambard_sbatch's exit status.

    Creates ``run.log_dir`` (SLURM opens the job's output file there before the job runs) once validation has passed.
    """
    plan = load_plan(config_path)
    verify_paths(plan)
    Path(plan.config["run"]["log_dir"]).mkdir(parents=True, exist_ok=True)
    command = submit_command(plan, Path(config_path), sys.executable)
    print("submitting:", " ".join(command))
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
