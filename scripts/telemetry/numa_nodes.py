# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Read a host's NUMA nodes from the kernel's sysfs tree.

On GH200 the memory of each GPU is also a NUMA node of the host, a node with memory and no CPUs (nodes 4, 12, 20 and
28 beside the Grace nodes 0 to 3). The kernel can place ordinary host pages there, and those pages cost the GPU memory.

Public names:
- ``NODE_ROOT``: the kernel's tree of NUMA nodes
- ``node_list``: the nodes of a list in the kernel's and numactl's form, such as ``0-3,12``
- ``memory_nodes``: the nodes that hold memory
- ``node_meminfo``: every field of one node's meminfo, in KiB

Standard library only.
"""

from __future__ import annotations

import re
from pathlib import Path


NODE_ROOT = Path("/sys/devices/system/node")
_RANGE = re.compile(r"^(\d+)(?:-(\d+))?$")


def node_list(text: str) -> tuple[int, ...]:
    """The nodes of ``text``, a comma-separated list of nodes and ascending ranges such as ``0-3,12``, in ascending
    order. Raises ValueError for an empty list, a part that is not a node or a range, and a descending range."""
    nodes = set()
    for part in text.strip().split(","):
        match = _RANGE.match(part)
        if match is None:
            raise ValueError(f"{text!r} is not a list of NUMA nodes such as 0-3,12: {part!r} is no node or range")
        first = int(match.group(1))
        last = int(match.group(2)) if match.group(2) is not None else first
        if last < first:
            raise ValueError(f"{text!r} is not a list of NUMA nodes: the range {part!r} descends")
        nodes.update(range(first, last + 1))
    return tuple(sorted(nodes))


def memory_nodes(root: Path) -> tuple[int, ...]:
    """The nodes that hold memory, from ``<root>/has_memory``."""
    return node_list((root / "has_memory").read_text())


def node_meminfo(node: int, root: Path) -> dict[str, int]:
    """Every field of ``<root>/node<node>/meminfo`` by name, in KiB as the kernel prints them."""
    values = {}
    for line in (root / f"node{node}" / "meminfo").read_text().splitlines():
        parts = line.split()  # "Node 4 MemUsed:  123456 kB"
        values[parts[2].rstrip(":")] = int(parts[3])
    return values
