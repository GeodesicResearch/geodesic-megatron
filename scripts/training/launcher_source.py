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

"""Functions and sections of pipeline_training_launch.sh, run as the launcher runs them.

The launcher cannot be sourced whole -- it allocates nodes and execs srun -- so a function is lifted from it by name
(or a block of statements by its comment headings) and run in a harness under the launcher's own shell options. A
renamed function or heading makes the lookup fail loudly rather than run nothing.
"""

import os
import re
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = REPO_ROOT / "pipeline_training_launch.sh"


def launcher_function(name: str) -> str:
    """The named bash function's source, verbatim from the launcher; ValueError when the launcher defines none."""
    match = re.search(rf"^{re.escape(name)}\(\) \{{.*?^\}}", LAUNCHER.read_text(), re.S | re.M)
    if match is None:
        raise ValueError(f"{name}() not found in {LAUNCHER}")
    return match.group(0)


def launcher_section(first_heading: str, next_heading: str) -> str:
    """The launcher's source from the comment ``# --- {first_heading} ---`` up to, not including, ``# --- {next_heading} ---``.

    For a block of top-level statements that cannot be lifted by name, such as the fabric ``export`` lines. Raises
    ValueError when either heading is missing or the second does not follow the first.
    """
    text = LAUNCHER.read_text()
    starts = []
    for heading in (first_heading, next_heading):
        match = re.search(rf"^# --- {re.escape(heading)} ---$", text, re.M)
        if match is None:
            raise ValueError(f"heading {heading!r} not found in {LAUNCHER}")
        starts.append(match.start())
    if starts[1] <= starts[0]:
        raise ValueError(f"heading {next_heading!r} does not follow {first_heading!r} in {LAUNCHER}")
    return text[starts[0] : starts[1]]


def env_override_entries(path: Path | str) -> list[str]:
    """The KEY=VALUE lines the launcher's ISAMBARD_ENV_OVERRIDES hook takes from the file at ``path``, in order.

    The hook's parser, ``apply_env_overrides``, runs verbatim under the launcher's shell options, so a line the
    launcher skips is skipped here too, and a file it refuses raises ValueError with the launcher's own message.
    """
    script = (
        "set -euo pipefail\n"
        f"{launcher_function('apply_env_overrides')}\n"
        'apply_env_overrides "$1"\n'
        'for entry in "${ENV_OVERRIDE_ENTRIES[@]}"; do printf "%s\\0" "$entry"; done\n'
    )
    result = subprocess.run(
        ["bash", "-c", script, "harness", str(path)],
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"]},
        timeout=60,
    )
    if result.returncode != 0:
        raise ValueError(f"the launcher refuses {path}: {result.stderr.strip()}")
    return result.stdout.split("\0")[:-1]
