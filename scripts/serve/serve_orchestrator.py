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

"""Batch-job entry: start the multi-node vLLM engine, check it, publish its endpoint, and stop it.

One serve job holds one engine for a whole sweep. The job starts one ``srun`` step with a container per node
(serve_node.sh), waits for the engine to answer, runs the checks geodesic-evals' attach mode makes plus a tool
call, and only then writes the endpoint files. It leaves on a stop file, on SIGTERM or SIGINT (scancel, walltime),
or when the engine process ends, and every path removes the endpoint files before the engine is stopped. The job
exits 0 only for a requested stop whose cleanup fully succeeded; an engine that dies, one that never becomes ready,
or a cleanup step that fails is exit 1.

Stopping is a hard kill: srun turns the SIGTERM it receives into a SIGKILL of the step, so vLLM gets no chance to
shut down gracefully. The step's processes die with it and the job ends.

Usage: serve_orchestrator.py <config.yaml>
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import serve_client
import serve_node
import yaml
from serve_config import Plan, load_plan, verify_paths


# isort: split
# Run as a script, only scripts/serve/ is on sys.path. serve_config, imported above, puts the repo root on it, which
# makes the shared launch-setting rule importable; so this import must stay after that one.
from scripts.training.launch_environment import inherited_launch_settings


LOGGER = logging.getLogger("serve")
HERE = Path(__file__).resolve().parent
LOOP_POLL_S = 5.0
HEALTH_POLL_S = 15.0
PROBE_ATTEMPTS = 2
PROBE_PAUSE_S = 10.0
STOP_FILE_ERROR_LIMIT = 3

# On top of the launch settings every launch refuses, the serve job's engine and fabric variables: the configuration
# and its fabric file define these, so one the submitting shell happens to carry is dropped from the srun step's
# environment. The drop happens before pipeline_env_activate.sh sets what the run needs, and it must not happen
# afterwards: activate sets NCCL_NET_PLUGIN, and without it NCCL falls back to TCP.
SERVE_SETTING_PREFIXES = ("VLLM_", "NCCL_", "FI_", "TORCH_NCCL_", "GLOO_")


class Interrupted(Exception):
    """SIGTERM or SIGINT arrived outside cleanup: abort the wait in progress and clean up."""


def inherited_settings(environ: Mapping[str, str]) -> list[str]:
    """The names in ``environ`` that would change the run beyond its configuration, sorted."""
    own = (name for name in environ if name.startswith(SERVE_SETTING_PREFIXES))
    return sorted({*inherited_launch_settings(environ), *own})


def temporary_path(path: Path) -> Path:
    """The sibling file ``write_atomically`` writes ``path`` through."""
    return path.with_name(path.name + ".tmp")


def write_atomically(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` (creating its directory) so a reader sees the old file or the whole new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    temporary.write_text(text)
    os.replace(temporary, path)


def endpoint_paths(plan: Plan) -> list[Path]:
    """Every file the job may publish: the evals JSON first, then the coherence client's bare URL if one is named."""
    run = plan.config["run"]
    paths = [Path(run["endpoint_file"])]
    if run["coherence_url_file"] is not None:
        paths.append(Path(run["coherence_url_file"]))
    return paths


class StopWatcher:
    """Looks for the stop file. A few filesystem errors in a row are tolerated and more raise, so no stop goes unseen."""

    def __init__(self, stop_file: Path, error_limit: int):
        self.stop_file = stop_file
        self.error_limit = error_limit
        self.errors_in_a_row = 0

    def requested(self) -> bool:
        """Whether the stop file exists; raises OSError after ``error_limit`` consecutive failed looks."""
        try:
            found = self.stop_file.exists()
        except OSError as error:
            self.errors_in_a_row += 1
            LOGGER.warning("could not look for the stop file %s: %s", self.stop_file, error)
            if self.errors_in_a_row >= self.error_limit:
                raise OSError(
                    f"could not look for the stop file {self.stop_file} {self.errors_in_a_row} times in a row"
                ) from error
            return False
        self.errors_in_a_row = 0
        return found


def start_engine(plan: Plan, run_dir: Path, plan_json: Path, master_addr: str) -> subprocess.Popen:
    """Start the srun step that runs one container per node; return the process that ends when the step ends.

    The step's environment is this process's less the settings ``inherited_settings`` names (logged as a warning) and
    REPO_DIR, plus the image tag and the master address. The nodes write their logs to ``run_dir``.
    """
    container, nodes = plan.config["container"], plan.nodes
    node_command = "bash " + " ".join(
        shlex.quote(str(part))
        for part in (HERE / "serve_node.sh", plan.repo_dir, container["python_overlay"], plan_json)
    )
    command = [
        "srun",
        f"--nodes={nodes}",
        "--ntasks-per-node=1",
        "--kill-on-bad-exit=1",
        "--wait=10",
        "--unbuffered",
        "--label",
        f"--output={run_dir}/node-%N.log",
        "--export=ALL",
        f"{plan.repo_dir}/pipeline_env_exec.sh",
        node_command,
    ]
    dropped = inherited_settings(os.environ)
    if dropped:
        LOGGER.warning(
            "dropping settings the submitting shell passed on; the configuration defines the run: %s", dropped
        )
    env = {k: v for k, v in os.environ.items() if k not in dropped and k != "REPO_DIR"}
    env.update(GEODESIC_CONTAINER_IMAGE_TAG=container["image_tag"], SERVE_MASTER_ADDR=master_addr)
    LOGGER.info("starting the engine on %d nodes; node logs in %s", nodes, run_dir)
    return subprocess.Popen(command, env=env)


def check_engine(plan: Plan, origin: str) -> dict:
    """Run the contract checks and the probes; return their results, with ``passed`` set only if every one passed."""
    engine, smoke = plan.config["engine"], plan.config["smoke"]
    results: dict = {"passed": False}
    results["contract"] = serve_client.check_contract(
        origin, served_name=plan.served_model_name, model=engine["model"], max_model_len=engine["max_model_len"]
    )
    results["completion"] = serve_client.completion_probe(
        origin,
        plan.served_model_name,
        timeout_s=smoke["request_timeout_s"],
        attempts=PROBE_ATTEMPTS,
        pause_s=PROBE_PAUSE_S,
    )
    results["tool_call"] = serve_client.tool_call_probe(
        origin,
        plan.served_model_name,
        variants=[(variant["name"], variant["chat_template_kwargs"]) for variant in smoke["tool_call_variants"]],
        max_tokens=smoke["max_tokens"],
        timeout_s=smoke["request_timeout_s"],
        attempts=PROBE_ATTEMPTS,
        pause_s=PROBE_PAUSE_S,
    )
    results["passed"] = results["completion"]["ok"] and results["tool_call"]["ok"]
    return results


def publish(plan: Plan, leader_host: str, checks: dict, started: str, written: list[Path]) -> None:
    """Write the endpoint files, adding each path to ``written`` BEFORE it is written so cleanup finds a half-done publish.

    The JSON file is geodesic-evals' contract (its attach mode); the second file is the bare URL the coherence client
    reads. Reads SLURM_JOB_ID for the file's ``info``; creates the files' directories.
    """
    engine = plan.config["engine"]
    base = f"http://{leader_host}:{engine['port']}"
    info = {
        "vllm_version": checks["contract"]["vllm_version"],
        "model": engine["model"],
        "served_model_name": plan.served_model_name,
        "tp": engine["tensor_parallel_size"],
        "pp": engine["pipeline_parallel_size"],
        "nodes": plan.nodes,
        "job_id": os.environ["SLURM_JOB_ID"],
        "job_started": started,
        "slurm_time_limit": plan.config["slurm"]["time"],
        "image": plan.config["container"]["image_tag"],
        "override_generation_config": engine["override_generation_config"],
        "tool_call_variant_passed": checks["tool_call"]["variant_passed"],
        "node_env": plan.node_env,
        "flags": plan.common_vllm_args,
    }
    paths = endpoint_paths(plan)
    written.append(paths[0])
    write_atomically(paths[0], json.dumps({"base_url": f"{base}/v1", "info": info}, indent=1) + "\n")
    for path in paths[1:]:
        written.append(path)
        write_atomically(path, base + "\n")  # the coherence client reads one bare URL


def stop_engine(engine: subprocess.Popen, grace_s: int) -> None:
    """Stop the srun step: SIGTERM to srun, which hard-kills the step, then SIGKILL to srun after ``grace_s`` seconds."""
    if engine.poll() is not None:
        return
    LOGGER.info(
        "stopping the engine (srun hard-kills its step on SIGTERM; SIGKILL to srun itself after %d s)", grace_s
    )
    engine.terminate()
    try:
        engine.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        engine.kill()
        engine.wait()


def serve(plan: Plan, run_dir: Path, plan_json: Path, state: dict) -> int:
    """Start the engine, wait for it, check it, publish it, hold it. Return the job's exit status; may raise.

    Writes ``smoke.json`` in ``run_dir`` and records the engine process and every file it publishes in ``state``, which
    ``clean_up`` reads even when this raises.
    """
    run, timeouts, engine_cfg = plan.config["run"], plan.config["timeouts"], plan.config["engine"]
    stop = StopWatcher(Path(run["stop_file"]), STOP_FILE_ERROR_LIMIT)
    leader_host = socket.gethostname().split(".")[0]
    master_addr = serve_node.interface_address(plan.interface)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    state["engine"] = engine = start_engine(plan, run_dir, plan_json, master_addr)
    origin = f"http://{master_addr}:{engine_cfg['port']}"
    try:
        seconds = serve_client.wait_until_healthy(
            origin,
            still_running=lambda: engine.poll() is None and not stop.requested(),
            timeout_s=timeouts["ready_s"],
            poll_s=HEALTH_POLL_S,
        )
    except RuntimeError:
        if stop.requested():
            LOGGER.info("a stop was requested while the engine started; stopping")
            return 0
        raise
    LOGGER.info("/health answered after %.0f s", seconds)
    checks = check_engine(plan, origin)
    (run_dir / "smoke.json").write_text(json.dumps(checks, indent=1))
    LOGGER.info("checks: %s", json.dumps(checks))
    if not checks["passed"]:
        LOGGER.error("the checks failed; stopping the engine")
        return 1
    if stop.requested():
        LOGGER.info("a stop was requested during the checks; not publishing")
        return 0
    publish(plan, leader_host, checks, started, state["written"])
    LOGGER.info("READY: endpoint %s", [str(p) for p in state["written"]])
    while engine.poll() is None and not stop.requested():
        time.sleep(LOOP_POLL_S)
    if engine.poll() is not None and not stop.requested():
        LOGGER.error("the engine process ended with status %s while serving", engine.poll())
        return 1
    LOGGER.info("a stop was requested; leaving the serving loop")
    return 0


def clean_up(plan: Plan, state: dict) -> list[str]:
    """Remove the endpoint files, stop the engine, remove the stop file; return the steps that failed.

    Every step is tried even if an earlier one failed. A file that is already gone is not a failure.
    """
    leftovers = [*state["written"], *(temporary_path(path) for path in endpoint_paths(plan))]
    steps = [("remove an endpoint file", path.unlink) for path in leftovers]
    steps.append(
        (
            "stop the engine",
            lambda: state["engine"] and stop_engine(state["engine"], plan.config["timeouts"]["stop_grace_s"]),
        )
    )
    steps.append(("remove the stop file", Path(plan.config["run"]["stop_file"]).unlink))
    failures = []
    # Endpoint files go first so a consumer sees them vanish before the engine does.
    for what, step in steps:
        try:
            step()
        except FileNotFoundError:
            pass
        except Exception:  # noqa: BLE001 - cleanup must try every step
            LOGGER.exception("could not %s", what)
            failures.append(what)
    return failures


def remove_stale_files(plan: Plan) -> None:
    """Delete the stop file, the endpoint files and their temporary siblings, each with a warning naming it."""
    endpoints = endpoint_paths(plan)
    candidates = [Path(plan.config["run"]["stop_file"]), *endpoints, *(temporary_path(path) for path in endpoints)]
    for path in candidates:
        if path.exists():
            LOGGER.warning("removing a stale file left by an earlier job: %s", path)
            path.unlink()


def main(config_path: str) -> int:
    """Run the serve job for one configuration; return its exit status (0 only after a clean, requested stop).

    Reads SLURM_JOB_ID and SLURM_RESTART_COUNT. Creates the run directory ``<run.log_dir>/<run.name>-<job>-r<restart>``
    holding config.yaml (the composed configuration), plan.json and smoke.json, and the engine's per-node logs. Writes
    and removes the endpoint files and the stop file, deleting any left by an earlier job first.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    plan = load_plan(config_path)
    verify_paths(plan)
    remove_stale_files(plan)
    run = plan.config["run"]
    job = f"{os.environ['SLURM_JOB_ID']}-r{os.environ.get('SLURM_RESTART_COUNT', '0')}"  # a requeued job reuses its id
    run_dir = Path(run["log_dir"]) / f"{run['name']}-{job}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(plan.config, sort_keys=False))
    plan_json = run_dir / "plan.json"
    plan_json.write_text(json.dumps(dataclasses.asdict(plan), indent=1))

    cleaning: list[bool] = []

    def on_signal(signum, _frame):
        if cleaning:
            return  # a second signal must not interrupt cleanup
        raise Interrupted(signum)

    previous = {signum: signal.signal(signum, on_signal) for signum in (signal.SIGTERM, signal.SIGINT)}
    state: dict = {"engine": None, "written": []}
    status = 1
    failures: list[str] = []
    try:
        status = serve(plan, run_dir, plan_json, state)
    except Interrupted as interrupt:
        LOGGER.info("signal %s received; stopping", interrupt)
        status = 0
    except Exception:  # noqa: BLE001 - every failure must end in the same cleanup and a nonzero status
        LOGGER.exception("the engine did not become ready or stopped unexpectedly")
        status = 1
    finally:
        cleaning.append(True)
        failures = clean_up(plan, state)
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if failures:
        LOGGER.error("cleanup failed (%s): a file naming a dead engine may remain", ", ".join(failures))
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
