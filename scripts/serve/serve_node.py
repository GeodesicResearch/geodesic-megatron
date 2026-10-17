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

"""Run one node's share of the multi-node vLLM engine, inside the container.

Started once per node by serve_node.sh. Node rank 0 is the leader: it runs the API server and the engine core.
Every other node runs ``vllm serve --headless`` (a worker monitor only). Because a headless process exits with
status 0 when one of its workers dies, a follower's exit is always reported as a failure, so that
``srun --kill-on-bad-exit`` ends the whole engine.

Usage: serve_node.py <plan.json>   (written by serve_orchestrator.py; carries argv and environment)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys


FORWARDED_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def interface_address(interface: str) -> str:
    """This node's IPv4 address on the network interface ``interface`` (the one the engine's traffic must use).

    Runs ``ip``; raises CalledProcessError when the interface does not exist and RuntimeError when it has no address.
    """
    output = subprocess.run(
        ["ip", "-4", "-o", "addr", "show", "dev", interface], check=True, capture_output=True, text=True
    )
    match = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", output.stdout)
    if match is None:
        raise RuntimeError(f"no IPv4 address on {interface}: {output.stdout!r}")
    return match.group(1)


def scratch_directory(job_id: str, node_rank: int) -> str:
    """Create, and return the path of, node-local scratch for the JIT and weight-loading caches.

    The directory is ``serve_<job_id>_<node_rank>`` under the job-scoped TMPDIR the site sets for a job; reads TMPDIR.
    """
    path = f"{os.environ['TMPDIR']}/serve_{job_id}_{node_rank}"
    os.makedirs(path, exist_ok=True)
    return path


def node_environment(plan: dict, scratch: str, host_ip: str) -> dict[str, str]:
    """The environment for this node: the inherited one after activate, the plan's, the node's address and its caches."""
    env = dict(os.environ)
    env.pop("VLLM_API_KEY", None)  # vLLM turns authentication on from this variable, even without --api-key
    env.update(plan["node_env"])
    env.update(
        VLLM_HOST_IP=host_ip,
        VLLM_CACHE_ROOT=f"{scratch}/vllm",
        XDG_CACHE_HOME=f"{scratch}/xdg",
        TRITON_CACHE_DIR=f"{scratch}/triton",
        TORCHINDUCTOR_CACHE_DIR=f"{scratch}/inductor",
        FLASHINFER_WORKSPACE_BASE=scratch,
        TMPDIR=scratch,
        # --trust-remote-code on a model with an auto_map (Super has one) writes its custom code under HF_HOME/modules,
        # which is shared and not group-writable.
        HF_MODULES_CACHE=f"{scratch}/hf_modules",
    )
    env.pop(
        "PYTORCH_CUDA_ALLOC_CONF", None
    )  # activate sets expandable_segments for Megatron; vLLM manages its own pool
    return env


def node_argv(plan: dict, node_rank: int, master_addr: str) -> list[str]:
    """The ``vllm serve`` command for one node: the shared flags, this node's rank, the master address and its role."""
    engine = plan["config"]["engine"]
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        *plan["common_vllm_args"],
        "--nnodes",
        str(plan["config"]["slurm"]["nodes"]),
        "--node-rank",
        str(node_rank),
        "--master-addr",
        master_addr,
        "--master-port",
        str(engine["master_port"]),
    ]
    if node_rank == 0:
        argv += ["--host", "0.0.0.0", "--port", str(engine["port"])]
    else:
        argv.append("--headless")
    return argv


def run_and_report(argv: list[str], env: dict[str, str], node_rank: int, cwd: str) -> int:
    """Run the engine process, forward termination signals to it, and return the status to exit with."""
    terminated: list[int] = []
    child: subprocess.Popen | None = None

    def forward(signum, _frame):
        terminated.append(signum)
        if child is not None:
            child.send_signal(signum)

    previous = {signum: signal.signal(signum, forward) for signum in FORWARDED_SIGNALS}  # before the child exists
    try:
        child = subprocess.Popen(
            argv, env=env, cwd=cwd
        )  # cwd off the repo root, so repo packages cannot shadow vLLM's
        if terminated:  # a signal that arrived between the handler and the child
            child.send_signal(terminated[0])
        status = child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if terminated:
        return 128 + terminated[0]
    if node_rank > 0 and status == 0:
        print(
            "serve_node: a headless follower exited with status 0, which means a worker died; failing", file=sys.stderr
        )
        return 1
    return status


def main(plan_path: str) -> int:
    """Run this node's share of the engine as the plan at ``plan_path`` says; return the exit status.

    Reads SLURM_NODEID, SLURM_JOB_ID, SERVE_MASTER_ADDR and TMPDIR. Creates the node's scratch directory under TMPDIR
    and removes it on every way out. Returns 2, without starting the engine, when the leader is not the master node.
    """
    with open(plan_path) as handle:
        plan = json.load(handle)
    node_rank = int(os.environ["SLURM_NODEID"])
    job_id = os.environ["SLURM_JOB_ID"]
    master_addr = os.environ["SERVE_MASTER_ADDR"]
    scratch = scratch_directory(job_id, node_rank)
    try:
        host_ip = interface_address(plan["interface"])
        if node_rank == 0 and host_ip != master_addr:
            # The orchestrator computed master_addr on the batch host; the leader must be that same node, or every
            # follower waits on an address nobody listens on until the distributed timeout.
            print(
                f"serve_node: the leader's address {host_ip} is not the master address {master_addr}", file=sys.stderr
            )
            return 2
        env = node_environment(plan, scratch, host_ip)
        argv = node_argv(plan, node_rank, master_addr)
        print(f"serve_node: rank={node_rank} host_ip={host_ip} master={master_addr} scratch={scratch}", flush=True)
        print("serve_node: " + " ".join(argv), flush=True)
        return run_and_report(argv, env, node_rank, scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
