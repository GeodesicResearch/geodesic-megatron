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

"""The serve job must publish an engine only once it is proven, and must never leave a file that names a dead one.

`scripts/serve/serve_orchestrator.py` is the batch job that starts the multi-node engine, checks it, writes the
endpoint files a consumer reads, and holds the engine until a stop. Its promises are what these tests pin: the files
appear only after every check passes; they vanish on every way out (a stop file, SIGTERM, a dead engine, a failed
publish); the exit status is 0 only for a requested stop whose cleanup fully succeeded; files left by a killed predecessor are
cleared before the new engine starts; a stop file that cannot be looked at fails the job instead of going unseen; and
the command that starts the step quotes its paths and drops, by name, the settings it inherited.

The orchestrator's `main` runs for real, against a stand-in vLLM server over a real socket. Two stand-ins replace what
needs the cluster: a sleeping process takes the place of the `srun` step, and the Slingshot interface lookup returns
the loopback address.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.unit_tests.serve_fixtures import (
    FAKE_VLLM_VERSION,
    SERVED_NAME,
    ULTRA_4NODE,
    FakeVllm,
    chat_reply,
    write_serve_config,
)


serve_orchestrator = importlib.import_module("serve_orchestrator")
serve_node = importlib.import_module("serve_node")
serve_config = importlib.import_module("serve_config")


@pytest.fixture
def main_thread():
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("signal handlers can only be installed from the main thread")


@pytest.fixture
def make_job(tmp_path, monkeypatch, main_thread):
    """Build a job: a stand-in server, a configuration pointing at it, and a stand-in for the srun step."""
    servers, engines = [], []

    def factory(*, mutate=None, engine_seconds: float = 60, health: int = 200, on_start=None):
        server = FakeVllm(root=str(tmp_path / "models" / SERVED_NAME), max_model_len=65536)
        server.health_status = health
        servers.append(server)

        def adjust(config):
            config["engine"]["port"] = server.port
            if mutate is not None:
                mutate(config)

        config = write_serve_config(tmp_path, ULTRA_4NODE, mutate=adjust)

        def start(plan, run_dir, plan_json, master_addr):
            if on_start is not None:
                on_start()
            engine = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({engine_seconds})"])
            engines.append(engine)
            return engine

        monkeypatch.setattr(serve_orchestrator, "start_engine", start)
        # The interface lookup is the boundary: it reads the node's Slingshot NIC, so the loopback address stands in.
        monkeypatch.setattr(serve_node, "interface_address", lambda interface: "127.0.0.1")
        monkeypatch.setattr(serve_orchestrator, "LOOP_POLL_S", 0.05)
        monkeypatch.setattr(serve_orchestrator, "HEALTH_POLL_S", 0.05)
        monkeypatch.setattr(serve_orchestrator, "PROBE_PAUSE_S", 0.01)
        monkeypatch.setenv("SLURM_JOB_ID", "4242")
        monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
        run = serve_config.load_plan(config).config["run"]
        return SimpleNamespace(
            server=server,
            config=config,
            plan=serve_config.load_plan(config),
            endpoint=Path(run["endpoint_file"]),
            coherence=Path(run["coherence_url_file"]) if run["coherence_url_file"] else None,
            stop=Path(run["stop_file"]),
            run_dir=Path(run["log_dir"]) / f"{run['name']}-4242-r0",
            engines=engines,
        )

    yield factory
    for engine in engines:
        if engine.poll() is None:
            engine.kill()
            engine.wait()
    for server in servers:
        server.close()


def when(condition, action, timeout: float = 15.0) -> threading.Thread:
    """Run ``action`` from a thread as soon as ``condition()`` holds, so the test's main thread can run `main`."""

    def waiter():
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if condition():
                action()
                return
            time.sleep(0.02)

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    return thread


def published(job) -> bool:
    return job.endpoint.exists() and job.coherence.exists()


def nothing_left(job) -> list[Path]:
    temporaries = (serve_orchestrator.temporary_path(p) for p in (job.endpoint, job.coherence))
    paths = [job.endpoint, job.coherence, job.stop, *temporaries]
    return [path for path in paths if path.exists()]


def test_an_engine_is_published_only_after_the_checks_and_removed_with_everything_else_on_a_stop(make_job):
    job = make_job()
    seen: dict = {}

    def snapshot_then_stop():
        seen["endpoint"] = json.loads(job.endpoint.read_text())
        seen["coherence"] = job.coherence.read_text()
        seen["checks_ran"] = [path for path, _ in job.server.requests]
        job.stop.write_text("")

    thread = when(lambda: published(job), snapshot_then_stop)
    assert serve_orchestrator.main(str(job.config)) == 0
    thread.join(5)

    host = socket.gethostname().split(".")[0]
    assert seen["endpoint"]["base_url"] == f"http://{host}:{job.server.port}/v1"
    assert seen["coherence"] == f"http://{host}:{job.server.port}\n"  # one bare URL for the coherence client
    assert seen["checks_ran"][0] == "/v1/completions" and "/v1/chat/completions" in seen["checks_ran"]
    info = seen["endpoint"]["info"]
    assert (
        info["vllm_version"] == FAKE_VLLM_VERSION
        and info["job_id"] == "4242"
        and info["served_model_name"] == SERVED_NAME
    )
    assert info["flags"] == job.plan.common_vllm_args and info["tool_call_variant_passed"] == "enable_thinking"
    assert (
        info["tp"] == 4 and info["pp"] == 4 and info["nodes"] == 4 and info["node_env"]["VLLM_NO_USAGE_STATS"] == "1"
    )
    assert nothing_left(job) == []
    assert job.engines[0].poll() is not None  # the engine was stopped
    smoke = json.loads((job.run_dir / "smoke.json").read_text())
    assert smoke["passed"] is True
    assert (job.run_dir / "config.yaml").is_file() and (job.run_dir / "plan.json").is_file()


def test_sigterm_while_serving_stops_cleanly_and_restores_the_callers_handlers(make_job):
    job = make_job()
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    thread = when(lambda: published(job), lambda: os.kill(os.getpid(), signal.SIGTERM))
    assert serve_orchestrator.main(str(job.config)) == 0
    thread.join(5)
    assert nothing_left(job) == [] and job.engines[0].poll() is not None
    assert {s: signal.getsignal(s) for s in before} == before


def test_an_engine_that_dies_while_serving_is_a_failure_and_its_endpoint_is_withdrawn(make_job):
    job = make_job(engine_seconds=2.5)
    assert serve_orchestrator.main(str(job.config)) == 1
    assert nothing_left(job) == []


def test_failed_checks_publish_nothing_and_stop_the_engine(make_job):
    job = make_job()
    bad = chat_reply({"role": "assistant", "content": "no tool", "tool_calls": []})
    job.server.chat_replies = [bad] * 4
    assert serve_orchestrator.main(str(job.config)) == 1
    assert nothing_left(job) == [] and job.engines[0].poll() is not None
    assert json.loads((job.run_dir / "smoke.json").read_text())["passed"] is False


def test_a_wrong_engine_is_refused_before_any_probe(make_job):
    job = make_job()
    job.server.max_model_len = 32768
    assert serve_orchestrator.main(str(job.config)) == 1
    assert nothing_left(job) == [] and job.server.requests == []


def test_an_engine_that_never_answers_is_a_failure_after_the_deadline(make_job):
    job = make_job(health=503, mutate=lambda c: c["timeouts"].update(ready_s=1, vllm_engine_ready_s=1))
    assert serve_orchestrator.main(str(job.config)) == 1
    assert nothing_left(job) == [] and job.engines[0].poll() is not None


def test_a_stop_asked_for_while_the_engine_starts_is_honoured_and_nothing_is_published(make_job):
    job = make_job(health=503)

    def ask_for_a_stop():
        job.stop.parent.mkdir(parents=True, exist_ok=True)  # nothing has published yet, so the directory may not exist
        job.stop.write_text("")

    thread = when(lambda: bool(job.engines), ask_for_a_stop)
    assert serve_orchestrator.main(str(job.config)) == 0
    thread.join(5)
    assert nothing_left(job) == [] and job.server.requests == [] and job.engines[0].poll() is not None


def test_a_publish_that_fails_halfway_leaves_no_endpoint_behind(make_job, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the coherence directory should be")
    job = make_job(mutate=lambda c: c["run"].update(coherence_url_file=str(blocker / "x.endpoint")))
    assert serve_orchestrator.main(str(job.config)) == 1
    assert not job.endpoint.exists() and not serve_orchestrator.temporary_path(job.endpoint).exists()
    assert job.engines[0].poll() is not None


def test_files_left_by_a_killed_predecessor_are_gone_before_the_new_engine_starts(make_job, caplog):
    seen_at_start: list[bool] = []
    holder: dict = {}

    def check_files():
        seen_at_start.append(any(path.exists() for path in holder["stale"]))

    job = make_job(
        health=503, mutate=lambda c: c["timeouts"].update(ready_s=1, vllm_engine_ready_s=1), on_start=check_files
    )
    holder["stale"] = [
        job.endpoint,
        job.coherence,
        job.stop,
        serve_orchestrator.temporary_path(job.endpoint),
        serve_orchestrator.temporary_path(job.coherence),
    ]
    for path in holder["stale"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("http://dead-host:30000\n")
    with caplog.at_level(logging.WARNING, logger="serve"):
        serve_orchestrator.main(str(job.config))
    assert seen_at_start == [False]
    assert sum("removing a stale file" in record.message for record in caplog.records) == 5


def test_a_requeued_job_gets_a_run_directory_of_its_own_but_a_repeat_is_refused(make_job, monkeypatch):
    job = make_job(health=503, mutate=lambda c: c["timeouts"].update(ready_s=1, vllm_engine_ready_s=1))
    serve_orchestrator.main(str(job.config))
    assert job.run_dir.is_dir()
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    serve_orchestrator.main(str(job.config))
    assert job.run_dir.with_name(job.run_dir.name.replace("-r0", "-r1")).is_dir()
    with pytest.raises(FileExistsError):
        serve_orchestrator.main(str(job.config))  # the same restart count twice would overwrite a record


def unreadable(monkeypatch, stop: Path, *, failures: int | None = None) -> None:
    """Make ``stop.exists()`` raise OSError, for the next ``failures`` looks (every look when None)."""
    real_exists = Path.exists
    remaining = [failures]

    def flaky(self, *args, **kwargs):
        if self == stop and (remaining[0] is None or remaining[0] > 0):
            if remaining[0] is not None:
                remaining[0] -= 1
            raise OSError(5, "Input/output error")
        return real_exists(self, *args, **kwargs)

    # Path.exists is the boundary: a test cannot make a real filesystem return EIO.
    monkeypatch.setattr(Path, "exists", flaky)


def test_a_few_filesystem_errors_while_looking_for_the_stop_file_do_not_stop_the_engine(tmp_path, monkeypatch, caplog):
    stop = tmp_path / "STOP"
    watcher = serve_orchestrator.StopWatcher(stop, 3)
    unreadable(monkeypatch, stop, failures=2)
    with caplog.at_level(logging.WARNING, logger="serve"):
        assert watcher.requested() is False and watcher.requested() is False
    assert caplog.text.count("could not look for the stop file") == 2
    stop.write_text("")
    assert watcher.requested() is True


def test_filesystem_errors_in_a_row_raise_but_a_good_look_resets_the_count(tmp_path, monkeypatch):
    stop = tmp_path / "STOP"
    watcher = serve_orchestrator.StopWatcher(stop, 3)
    unreadable(monkeypatch, stop, failures=2)
    assert [watcher.requested(), watcher.requested(), watcher.requested()] == [False, False, False]
    unreadable(monkeypatch, stop, failures=2)  # two more after a good look: still under the limit
    assert [watcher.requested(), watcher.requested()] == [False, False]
    unreadable(monkeypatch, stop)
    with pytest.raises(OSError, match="3 times in a row"):
        for _ in range(3):
            watcher.requested()


def test_a_stop_file_that_can_never_be_looked_at_fails_the_job_and_cleans_up(make_job, monkeypatch):
    with monkeypatch.context() as filesystem:  # the broken filesystem lasts only as long as the job
        job = make_job(health=503, on_start=lambda: unreadable(filesystem, job.stop))
        status = serve_orchestrator.main(str(job.config))
    assert status == 1
    assert nothing_left(job) == [] and job.engines[0].poll() is not None


def test_cleanup_stops_the_engine_even_when_an_endpoint_file_cannot_be_removed(make_job):
    job = make_job()
    job.endpoint.parent.mkdir(parents=True)
    job.endpoint.write_text("{}")
    engine = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    job.engines.append(engine)
    os.chmod(job.endpoint.parent, 0o555)  # unlinking a file in a read-only directory fails
    try:
        failures = serve_orchestrator.clean_up(job.plan, {"engine": engine, "written": [job.endpoint]})
    finally:
        os.chmod(job.endpoint.parent, 0o755)
    assert failures == ["remove an endpoint file"]
    assert engine.poll() is not None and job.endpoint.exists()


def test_a_cleanup_that_fails_makes_the_job_fail_even_after_a_requested_stop(make_job, tmp_path):
    job = make_job(mutate=lambda c: c["run"].update(stop_file=str(tmp_path / "control" / "STOP")))
    job.stop.parent.mkdir(parents=True)

    def stop_with_the_endpoint_directory_read_only():
        os.chmod(job.endpoint.parent, 0o555)  # the endpoint file can no longer be removed
        job.stop.write_text("")

    thread = when(lambda: published(job), stop_with_the_endpoint_directory_read_only)
    try:
        assert serve_orchestrator.main(str(job.config)) == 1
    finally:
        os.chmod(job.endpoint.parent, 0o755)
    thread.join(5)
    assert job.endpoint.exists()  # the file naming the dead engine is still there, and the status says so
    assert job.engines[0].poll() is not None  # every other step was still tried


def test_an_engine_that_ignores_sigterm_is_killed_after_the_grace_period():
    engine = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert engine.stdout.readline().strip() == "up"  # the handler is installed
    serve_orchestrator.stop_engine(engine, 1)
    assert engine.poll() == -signal.SIGKILL


def test_a_file_is_written_whole_or_not_at_all(tmp_path):
    target = tmp_path / "deep" / "endpoint.json"
    serve_orchestrator.write_atomically(target, "first\n")
    serve_orchestrator.write_atomically(target, "second\n")
    assert target.read_text() == "second\n"
    assert [p.name for p in target.parent.iterdir()] == ["endpoint.json"]


def test_cleanup_finds_the_temporary_file_a_write_leaves_behind(make_job):
    job = make_job()
    temporary = serve_orchestrator.temporary_path(job.endpoint)
    temporary.parent.mkdir(parents=True)
    temporary.write_text("half a file")  # a write that died between the temporary file and the rename
    assert serve_orchestrator.clean_up(job.plan, {"engine": None, "written": []}) == []
    assert not temporary.exists()


def test_the_configuration_a_run_records_is_the_composed_one(make_job):
    job = make_job(health=503, mutate=lambda c: c["timeouts"].update(ready_s=1, vllm_engine_ready_s=1))
    overlay = job.config.with_name("overlay.yaml")
    overlay.write_text("base_config: serve.yaml\nrun:\n  name: overlaid\n")
    assert serve_orchestrator.main(str(overlay)) == 1
    recorded = yaml.safe_load((job.run_dir.with_name("overlaid-4242-r0") / "config.yaml").read_text())
    assert recorded["run"]["name"] == "overlaid" and "base_config" not in recorded
    assert recorded["engine"] == job.plan.config["engine"]  # everything the overlay did not state came from its base


def test_the_settings_a_run_drops_are_the_shared_launch_settings_and_the_engine_and_fabric_variables():
    environ = {
        "ISAMBARD_RUN_ID": "x",  # a launch setting: dropped
        "TRAIN_ANYTHING": "x",
        "GEODESIC_CONTAINER_SIF": "x",
        "ISAMBARD_SBATCH_FORCE": "1",  # the submission wrapper's own: not a launch setting
        "ISAMBARD_HOST": "isambard-ai",
        "VLLM_API_KEY": "x",  # the engine and fabric variables
        "NCCL_DEBUG": "x",
        "FI_PROVIDER": "x",
        "TORCH_NCCL_BLOCKING_WAIT": "1",
        "GLOO_SOCKET_IFNAME": "x",
        "PATH": "/bin",
    }
    assert serve_orchestrator.inherited_settings(environ) == sorted(
        ["ISAMBARD_RUN_ID", "TRAIN_ANYTHING", "GEODESIC_CONTAINER_SIF"]
        + ["VLLM_API_KEY", "NCCL_DEBUG", "FI_PROVIDER", "TORCH_NCCL_BLOCKING_WAIT", "GLOO_SOCKET_IFNAME"]
    )


def test_the_step_command_quotes_its_paths_and_starts_from_a_scrubbed_environment(tmp_path, monkeypatch, caplog):
    plan = serve_config.load_plan(write_serve_config(tmp_path, ULTRA_4NODE))
    captured = {}
    # Popen is the boundary here: the real one would launch srun, which exists only inside a SLURM allocation.
    monkeypatch.setattr(
        serve_orchestrator.subprocess, "Popen", lambda command, env: captured.update(command=command, env=env)
    )
    for name, value in {
        "NCCL_CROSS_NIC": "0",
        "FI_PROVIDER": "tcp",
        "TORCH_NCCL_BLOCKING_WAIT": "1",
        "GLOO_SOCKET_IFNAME": "eth0",
        "VLLM_API_KEY": "secret",
        "TRAIN_NCCL_NET_PLUGIN": "/x",
        "ISAMBARD_RUN_ID": "old",
        "REPO_DIR": "/stale",
        "GEODESIC_CONTAINER_SIF": "/stale.sif",
        "ISAMBARD_SBATCH_FORCE": "1",
        "KEEP_ME": "yes",
    }.items():
        monkeypatch.setenv(name, value)
    run_dir = tmp_path / "logs with spaces" / "run"
    with caplog.at_level(logging.WARNING, logger="serve"):
        serve_orchestrator.start_engine(plan, run_dir, run_dir / "plan.json", "10.1.1.1")
    command, env = captured["command"], captured["env"]
    assert "ISAMBARD_RUN_ID" in caplog.text and "VLLM_API_KEY" in caplog.text  # the drops are named, not silent
    assert (
        command[0] == "srun"
        and "--nodes=4" in command
        and "--kill-on-bad-exit=1" in command
        and "--wait=10" in command
    )
    assert command[-2] == f"{plan.repo_dir}/pipeline_env_exec.sh"
    words = shlex.split(command[-1])
    assert words[0] == "bash" and words[1].endswith("serve_node.sh") and words[-1] == str(run_dir / "plan.json")
    assert len(words) == 5  # the path with spaces stayed one word
    assert env["GEODESIC_CONTAINER_IMAGE_TAG"] == "26.06" and env["SERVE_MASTER_ADDR"] == "10.1.1.1"
    assert env["KEEP_ME"] == "yes" and "PATH" in env
    assert env["ISAMBARD_SBATCH_FORCE"] == "1"  # the submission wrapper's own variable is not a launch setting
    for name in (
        "NCCL_CROSS_NIC",
        "FI_PROVIDER",
        "TORCH_NCCL_BLOCKING_WAIT",
        "GLOO_SOCKET_IFNAME",
        "VLLM_API_KEY",
        "TRAIN_NCCL_NET_PLUGIN",
        "ISAMBARD_RUN_ID",
        "REPO_DIR",
        "GEODESIC_CONTAINER_SIF",
    ):
        assert name not in env
