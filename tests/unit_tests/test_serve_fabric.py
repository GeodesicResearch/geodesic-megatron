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

"""The serve job's fabric file must stay equal to the training launcher's fabric block.

`configs/serve/fabric_env.yaml` gives a multi-node vLLM engine the Slingshot/CXI transport settings that
`pipeline_training_launch.sh` gives a training run. The launcher's block holds the reason for each setting, and a
change there that the serve file misses would put the two on different transport behaviour with no error. These tests
run the launcher's own block from an empty environment (nothing is mocked) and compare what it exports with the serve
file, in both directions.
"""

from __future__ import annotations

import os
import re
import subprocess

import pytest
import yaml
from scripts.training.launcher_source import launcher_section

from tests.unit_tests.serve_fixtures import SERVE_CONFIGS


FIRST_HEADING = "NCCL network plugin selection"
NEXT_HEADING = "PyTorch NCCL process group settings"
# In the launcher's block but not in the serve file: their stated reason is distributed-optimizer training.
TRAINING_ONLY = {"NCCL_ALGO", "NCCL_PROTO"}
# In the serve file but not in the launcher: the interface that names the engine's master address.
SERVE_ONLY = {"GLOO_SOCKET_IFNAME"}


def launcher_exports() -> dict[str, str]:
    """What the launcher's fabric block exports, with the defaults it applies when no override is set."""
    block = launcher_section(FIRST_HEADING, NEXT_HEADING)
    names = re.findall(r"^export ([A-Za-z0-9_]+)=", block, re.M)
    report = "".join(f'printf "%s=%s\\0" {name} "${name}"\n' for name in names)
    result = subprocess.run(
        ["bash", "-c", f"set -eu\n{block}\n{report}"],
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"]},
        timeout=60,
        check=True,
    )
    return dict(entry.split("=", 1) for entry in result.stdout.split("\0")[:-1])


@pytest.fixture(scope="module")
def launcher() -> dict[str, str]:
    return launcher_exports()


@pytest.fixture(scope="module")
def serve() -> dict[str, str]:
    return yaml.safe_load((SERVE_CONFIGS / "fabric_env.yaml").read_text())


def test_the_serve_file_is_the_launchers_transport_block_less_the_training_only_settings(launcher, serve):
    expected = {name: value for name, value in launcher.items() if name not in TRAINING_ONLY}
    actual = {name: value for name, value in serve.items() if name not in SERVE_ONLY}
    assert actual == expected


def test_the_exclusions_still_describe_the_two_files(launcher, serve):
    assert TRAINING_ONLY <= set(launcher) and not TRAINING_ONLY & set(serve)
    assert SERVE_ONLY <= set(serve) and not SERVE_ONLY & set(launcher)


def test_a_missing_or_misordered_heading_is_refused_rather_than_read_as_an_empty_block():
    with pytest.raises(ValueError, match="not found"):
        launcher_section("no such heading", NEXT_HEADING)
    with pytest.raises(ValueError, match="does not follow"):
        launcher_section(NEXT_HEADING, FIRST_HEADING)
