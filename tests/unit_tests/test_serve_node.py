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

"""One node's wrapper around vLLM must report a dead worker, forward a stop, and leave nothing behind.

`scripts/serve/serve_node.py` runs on each node of a multi-node engine. vLLM's headless follower exits 0 when one of
its workers dies, and `srun --kill-on-bad-exit` only ends the step on a nonzero exit, so the wrapper has to turn that
exit into a failure. These tests run real child processes and check the status the wrapper returns, that SIGTERM
reaches the child, the environment the child receives, and that the node's scratch directory is removed. Two stand-ins replace what
needs the cluster: the lookup of the Slingshot interface's address (it needs the node's NIC) and, in the `main` tests,
the `vllm serve` command line (it needs the overlay, the GPUs and the model weights).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from tests.unit_tests.serve_fixtures import ULTRA_4NODE, write_serve_config


serve_node = importlib.import_module("serve_node")
serve_config = importlib.import_module("serve_config")

CHILD_ENV_REPORT = (
    "import json, os, sys; "
    "json.dump({k: os.environ.get(k) for k in "
    "('VLLM_HOST_IP', 'TMPDIR', 'HF_MODULES_CACHE', 'VLLM_API_KEY', 'PYTORCH_CUDA_ALLOC_CONF', 'NCCL_CROSS_NIC', "
    "'VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR', 'VLLM_NO_USAGE_STATS')} | {'cwd': os.getcwd()}, open(sys.argv[1], 'w'))"
)


@pytest.fixture
def plan(tmp_path):
    return dataclasses.asdict(serve_config.load_plan(write_serve_config(tmp_path, ULTRA_4NODE)))


@pytest.fixture
def main_thread():
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signal handlers can only be installed from the main thread")


def child(code: str, *arguments: str) -> list[str]:
    return [sys.executable, "-c", code, *arguments]


def test_the_leader_serves_the_api_and_a_follower_runs_headless(plan):
    leader = serve_node.node_argv(plan, 0, "10.1.1.1")
    follower = serve_node.node_argv(plan, 3, "10.1.1.1")
    for argv, rank in ((leader, "0"), (follower, "3")):
        assert argv[1:4] == ["-m", "vllm.entrypoints.cli.main", "serve"]
        assert argv[argv.index("--nnodes") + 1] == "4" and argv[argv.index("--node-rank") + 1] == rank
        assert argv[argv.index("--master-addr") + 1] == "10.1.1.1" and argv[argv.index("--master-port") + 1] == "29601"
    assert argv[0] == sys.executable
    assert leader[leader.index("--port") + 1] == "30000" and "--host" in leader and "--headless" not in leader
    assert "--headless" in follower and "--port" not in follower and "--host" not in follower


def test_the_node_environment_overrides_what_it_inherits_and_keeps_secrets_out_of_vllm(plan, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "secret")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("NCCL_CROSS_NIC", "0")
    monkeypatch.setenv(
        "NCCL_NET_PLUGIN", "/opt/slingshot/aws-ofi-nccl/lib/libnccl-net.so"
    )  # activate sets it; it must survive
    env = serve_node.node_environment(plan, str(tmp_path / "scratch"), "10.1.1.1")
    assert "VLLM_API_KEY" not in env and "PYTORCH_CUDA_ALLOC_CONF" not in env
    assert env["NCCL_CROSS_NIC"] == "1"  # the plan's value wins
    assert env["NCCL_NET_PLUGIN"].endswith("libnccl-net.so")
    assert env["VLLM_HOST_IP"] == "10.1.1.1" and env["VLLM_NO_USAGE_STATS"] == "1"
    for name in (
        "VLLM_CACHE_ROOT",
        "XDG_CACHE_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "HF_MODULES_CACHE",
        "TMPDIR",
    ):
        assert env[name].startswith(str(tmp_path / "scratch"))


def test_scratch_lives_under_the_jobs_tmpdir_and_a_job_without_one_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    path = serve_node.scratch_directory("77", 2)
    assert path == f"{tmp_path}/serve_77_2" and os.path.isdir(path)
    monkeypatch.delenv("TMPDIR")
    with pytest.raises(KeyError):
        serve_node.scratch_directory("77", 2)


def test_the_address_is_read_from_the_named_interface(monkeypatch):
    # subprocess.run is the boundary: `ip` reads the node's network interfaces, which a test host does not have.
    asked = []
    line = "5: hsn0    inet 10.242.3.229/16 brd 10.242.255.255 scope global hsn0\\       valid_lft forever"
    monkeypatch.setattr(
        serve_node.subprocess,
        "run",
        lambda command, **k: asked.append(command) or subprocess.CompletedProcess(command, 0, stdout=line),
    )
    assert serve_node.interface_address("hsn0") == "10.242.3.229"
    assert asked[0][-2:] == ["dev", "hsn0"]
    monkeypatch.setattr(serve_node.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=""))
    with pytest.raises(RuntimeError, match="no IPv4 address on hsn1"):
        serve_node.interface_address("hsn1")


@pytest.mark.parametrize(
    ("rank", "child_status", "returned"),
    [(0, 0, 0), (0, 3, 3), (0, 1, 1), (2, 5, 5), (2, 0, 1)],
    ids=["leader ok", "leader fails 3", "leader fails 1", "follower fails 5", "follower exits 0 means a worker died"],
)
def test_the_wrapper_reports_the_engines_status_and_fails_a_follower_that_exits_zero(
    rank, child_status, returned, tmp_path, capsys
):
    status = serve_node.run_and_report(
        child(f"raise SystemExit({child_status})"), dict(os.environ), rank, str(tmp_path)
    )
    assert status == returned
    assert ("a worker died" in capsys.readouterr().err) == (rank > 0 and child_status == 0)


def test_a_stop_signal_reaches_the_engine_and_the_wrappers_own_handlers_come_back(tmp_path, main_thread):
    marker = tmp_path / "ready"
    code = (
        "import pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, lambda *a: (pathlib.Path(sys.argv[2]).write_text('got SIGTERM'), sys.exit(0))); "
        "pathlib.Path(sys.argv[1]).write_text('x'); time.sleep(60)"
    )
    received = tmp_path / "received"

    def stop_when_ready():
        while not marker.exists():
            time.sleep(0.02)
        os.kill(os.getpid(), signal.SIGTERM)

    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    thread = threading.Thread(target=stop_when_ready, daemon=True)
    thread.start()
    status = serve_node.run_and_report(child(code, str(marker), str(received)), dict(os.environ), 0, str(tmp_path))
    thread.join(5)
    assert status == 128 + signal.SIGTERM
    assert received.read_text() == "got SIGTERM"
    assert {s: signal.getsignal(s) for s in before} == before


def run_main(plan, tmp_path, monkeypatch, *, rank: int, host_ip: str, master: str, code: str, asked: list[str]):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "jobtmp"))
    (tmp_path / "jobtmp").mkdir()
    for name, value in (("SLURM_NODEID", str(rank)), ("SLURM_JOB_ID", "555"), ("SERVE_MASTER_ADDR", master)):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("VLLM_API_KEY", "secret")
    # The interface lookup and the engine command are the boundaries: the first needs the node's NIC and the
    # second is `vllm serve`, which needs the overlay, the GPUs and the model weights. A Python child stands in for it.
    monkeypatch.setattr(serve_node, "interface_address", lambda interface: asked.append(interface) or host_ip)
    monkeypatch.setattr(serve_node, "node_argv", lambda *a: child(code, str(tmp_path / "env.json")))
    return serve_node.main(str(plan_path))


def test_main_runs_the_engine_in_the_nodes_scratch_and_removes_it(plan, tmp_path, monkeypatch):
    asked: list[str] = []
    assert (
        run_main(
            plan,
            tmp_path,
            monkeypatch,
            rank=0,
            host_ip="10.1.1.1",
            master="10.1.1.1",
            code=CHILD_ENV_REPORT,
            asked=asked,
        )
        == 0
    )
    assert asked == [plan["interface"]] == ["hsn0"]  # the address comes from the interface the plan names
    seen = json.loads((tmp_path / "env.json").read_text())
    scratch = f"{tmp_path}/jobtmp/serve_555_0"
    assert (
        seen["VLLM_HOST_IP"] == "10.1.1.1" and seen["VLLM_API_KEY"] is None and seen["PYTORCH_CUDA_ALLOC_CONF"] is None
    )
    assert seen["TMPDIR"] == scratch and seen["HF_MODULES_CACHE"] == f"{scratch}/hf_modules"
    assert seen["cwd"] == scratch and seen["NCCL_CROSS_NIC"] == "1" and seen["VLLM_NO_USAGE_STATS"] == "1"
    assert not os.path.exists(scratch)


def test_main_refuses_a_leader_that_is_not_the_master_node(plan, tmp_path, monkeypatch, capsys):
    status = run_main(
        plan,
        tmp_path,
        monkeypatch,
        rank=0,
        host_ip="10.1.1.1",
        master="10.2.2.2",
        code="raise SystemExit(0)",
        asked=[],
    )
    assert status == 2
    assert "not the master address" in capsys.readouterr().err
    assert not os.path.exists(f"{tmp_path}/jobtmp/serve_555_0")
    assert not (tmp_path / "env.json").exists()  # the engine was never started


def test_main_does_not_check_a_followers_address_against_the_master(plan, tmp_path, monkeypatch):
    assert (
        run_main(
            plan,
            tmp_path,
            monkeypatch,
            rank=1,
            host_ip="10.3.3.3",
            master="10.1.1.1",
            code=CHILD_ENV_REPORT,
            asked=[],
        )
        == 1
    )
    assert (
        json.loads((tmp_path / "env.json").read_text())["VLLM_HOST_IP"] == "10.3.3.3"
    )  # status 1: a follower exited 0
