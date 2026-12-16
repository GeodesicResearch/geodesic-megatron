# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Bind every rank's host memory to the NUMA nodes a config names, and refuse to train under any other policy.

On GH200 the memory of each GPU is also a NUMA node of the host (``scripts/telemetry/numa_nodes.py``). A Grace node
that runs short falls back to the other Grace nodes and then to its own GPU's node, and while
``vm.zone_reclaim_mode`` is 0 the kernel takes free GPU memory before it reclaims page cache. Host pages on a GPU's node
are memory the GPU cannot allocate, and its caching allocator retries until it frees enough. A bind to the Grace
nodes leaves the kernel no GPU node to fall back to, so it reclaims page cache on the Grace nodes instead.

A training config may carry a top-level ``numa_bind:`` block::

    numa_bind:
      memory_nodes: 0-3      # the NUMA nodes that hold every rank's host memory, as numactl --membind takes them
      check_seconds: 60      # the first rank of each node reads the host pages on every other memory node this often
      alert_gb: 1.0          # and logs an alert line for each such node that holds more than this (decimal GB)
      report_seconds: 3600   # and logs the highest reading of each such node this often

``pipeline_training_launch.sh`` reads the block on its own node before any rank starts (``plan``) and starts each
node's rank launcher (torchrun or ft_launcher) under ``numactl --membind=<memory_nodes>``. Every rank, data-loader
worker and other child of the launcher inherits that policy. On each rank ``pipeline_training_run.py`` reads the policy
back with ``numactl --show``, logs it, and refuses to train unless it binds exactly the block's nodes
(``require_bound``). The first rank of each node then starts the reader of ``scripts/telemetry/numa_host_pages.py``
with the block's last three settings. What the block shares with the other launch blocks (reading it, the command
line, and staying out of the run's settings) is ``scripts/training/launch_blocks.py``.

Usage (inside the container, from the repository root)::

    python -m scripts.training.numa_bind plan --config <training yaml>

``plan`` prints the words that start a node's rank launcher under the bind, as shell text (``numactl --membind=0-3``),
for a config with a block, and nothing for one without.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass

from scripts.mapping_keys import require_keys
from scripts.mapping_values import require_int, require_number
from scripts.telemetry.numa_nodes import node_list
from scripts.training.launch_blocks import NUMA_BIND_KEY, run_launch_check


FIELDS = frozenset({"memory_nodes", "check_seconds", "alert_gb", "report_seconds"})


class NumaBindError(ValueError):
    """A ``numa_bind:`` block is malformed, or a rank's memory policy is not the bind it names."""


@dataclass(frozen=True)
class NumaBind:
    """A config's ``numa_bind:`` block (see the module docstring)."""

    memory_nodes: str
    check_seconds: int
    alert_gb: float
    report_seconds: int

    @property
    def nodes(self) -> tuple[int, ...]:
        """The bound nodes, in ascending order."""
        return node_list(self.memory_nodes)


@dataclass(frozen=True)
class MemoryPolicy:
    """A process's memory policy as ``numactl --show`` prints it: the policy's name and its membind nodes."""

    policy: str
    membind: tuple[int, ...]


def parse_numa_bind(block: object, where: str) -> NumaBind:
    """The block as a ``NumaBind``: ``memory_nodes`` a node list (a single node may be a YAML integer), each period a
    positive number of seconds, and ``alert_gb`` above 0."""
    fields = require_keys(block, where, FIELDS, error=NumaBindError)
    nodes = fields["memory_nodes"]
    if isinstance(nodes, int) and not isinstance(nodes, bool) and nodes >= 0:
        nodes = str(nodes)
    if not isinstance(nodes, str):
        raise NumaBindError(f"{where}.memory_nodes must be a list of NUMA nodes such as 0-3, not {nodes!r}")
    try:
        node_list(nodes)
    except ValueError as error:
        raise NumaBindError(f"{where}.memory_nodes: {error}") from None
    return NumaBind(
        memory_nodes=nodes,
        check_seconds=require_int(fields["check_seconds"], f"{where}.check_seconds", 1, error=NumaBindError),
        alert_gb=require_number(fields["alert_gb"], f"{where}.alert_gb", 0, inclusive=False, error=NumaBindError),
        report_seconds=require_int(fields["report_seconds"], f"{where}.report_seconds", 1, error=NumaBindError),
    )


def launch_words(bind: NumaBind) -> list[str]:
    """The words that start a command under the bind."""
    return ["numactl", f"--membind={bind.memory_nodes}"]


def parse_policy(shown: str) -> MemoryPolicy:
    """The policy in ``numactl --show``'s output. Raises NumaBindError when its policy or membind line is missing."""
    lines = {}
    for line in shown.splitlines():
        name, _, value = line.partition(":")
        lines[name.strip()] = value.strip()
    if "policy" not in lines or "membind" not in lines:
        raise NumaBindError(f"numactl --show printed no policy or no membind line:\n{shown}")
    return MemoryPolicy(policy=lines["policy"], membind=tuple(sorted(int(node) for node in lines["membind"].split())))


def read_policy(run: Callable[..., subprocess.CompletedProcess]) -> MemoryPolicy:
    """This process's memory policy, from ``numactl --show`` started through ``run`` (``subprocess.run``). Raises
    CalledProcessError when numactl fails."""
    shown = run(["numactl", "--show"], capture_output=True, text=True, check=True).stdout
    return parse_policy(shown)


def require_bound(bind: NumaBind, policy: MemoryPolicy, where: str) -> None:
    """Raise NumaBindError unless ``policy`` binds exactly the block's nodes."""
    if policy.policy != "bind" or policy.membind != bind.nodes:
        raise NumaBindError(
            f"{where} binds host memory to the NUMA nodes {bind.memory_nodes}, and this rank runs under policy "
            f"{policy.policy} with membind {' '.join(map(str, policy.membind))}: launch it through "
            "pipeline_training_launch.sh"
        )


def main(argv: list[str] | None = None) -> int:
    """``plan``: print the words that start a node's rank launcher under the bind."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="print the bind's launch words, or nothing for a config without a block")
    plan.add_argument("--config", required=True, help="the training config (its base_config chain is read)")
    args = parser.parse_args(argv)
    return run_launch_check(
        "numa-bind",
        args.config,
        NUMA_BIND_KEY,
        parse_numa_bind,
        NumaBindError,
        lambda bind: (shlex.join(launch_words(bind)), 0),
    )


if __name__ == "__main__":
    sys.exit(main())
