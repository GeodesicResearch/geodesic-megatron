# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""A host's NUMA nodes as the kernel's sysfs tree gives them (``scripts/telemetry/numa_nodes.py``)."""

import pytest
from scripts.telemetry.numa_nodes import NODE_ROOT, memory_nodes, node_list, node_meminfo


@pytest.mark.parametrize(
    ("text", "nodes"),
    [("0", (0,)), ("0-3", (0, 1, 2, 3)), ("0-4,12,20,28\n", (0, 1, 2, 3, 4, 12, 20, 28)), ("12,0-1", (0, 1, 12))],
)
def test_a_node_list_gives_its_nodes_in_ascending_order(text, nodes):
    assert node_list(text) == nodes


@pytest.mark.parametrize("text", ["", "0-", "a", "0,,1", "3-0", "0 1", "-1"])
def test_a_text_that_is_no_node_list_is_refused(text):
    with pytest.raises(ValueError, match="list of NUMA nodes"):
        node_list(text)


def test_the_memory_nodes_are_read_from_has_memory(tmp_path):
    (tmp_path / "has_memory").write_text("0-4,12,20,28\n")
    assert memory_nodes(tmp_path) == (0, 1, 2, 3, 4, 12, 20, 28)


def test_a_nodes_meminfo_gives_every_field_in_kib(tmp_path):
    (tmp_path / "node4").mkdir()
    (tmp_path / "node4" / "meminfo").write_text(
        "Node 4 MemTotal:       99614720 kB\nNode 4 AnonPages:          2048 kB\nNode 4 HugePages_Total:     0\n"
    )
    assert node_meminfo(4, tmp_path) == {"MemTotal": 99614720, "AnonPages": 2048, "HugePages_Total": 0}


def test_this_machines_memory_nodes_each_have_their_anonymous_pages():
    nodes = memory_nodes(NODE_ROOT)
    assert nodes
    for node in nodes:
        assert node_meminfo(node, NODE_ROOT)["AnonPages"] >= 0
