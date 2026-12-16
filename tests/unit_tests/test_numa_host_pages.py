# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The reader of the host pages outside a NUMA bind (``scripts/telemetry/numa_host_pages.py``).

Most cases read a sysfs tree written under the test's own folder, laid out as a GH200 node's (Grace nodes 0 to 3, GPU
nodes 4, 12, 20 and 28), with a clock the test moves. One case reads this machine's own tree.
"""

import logging
import time

import pytest
from scripts.telemetry.numa_host_pages import LINE_TAG, HostPagesReader, outside_nodes, start_outside_bind_reader
from scripts.telemetry.numa_nodes import NODE_ROOT, memory_nodes


GPU_NODES = (4, 12, 20, 28)
BOUND = (0, 1, 2, 3)


def _tree(root, anon_kib):
    """A sysfs tree whose memory nodes are the Grace and GPU nodes, each GPU node holding ``anon_kib[node]`` KiB of
    anonymous pages (0 when not named)."""
    (root / "has_memory").write_text("0-4,12,20,28\n")
    for node in (*BOUND, *GPU_NODES):
        (root / f"node{node}").mkdir(exist_ok=True)
        anon = anon_kib.get(node, 0)
        (root / f"node{node}" / "meminfo").write_text(
            f"Node {node} MemTotal:       99614720 kB\nNode {node} AnonPages:   {anon:>12} kB\n"
        )


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _reader(root, clock, report_seconds=3600):
    return HostPagesReader("nid1", BOUND, GPU_NODES, root, 60, 1.0, report_seconds, clock)


def _lines(caplog):
    return [record.getMessage() for record in caplog.records if record.getMessage().startswith(LINE_TAG)]


@pytest.fixture(autouse=True)
def _capture(caplog):
    caplog.set_level(logging.INFO, logger="scripts.telemetry.numa_host_pages")


def test_the_nodes_outside_the_bind_are_the_other_memory_nodes(tmp_path):
    _tree(tmp_path, {})
    assert outside_nodes(BOUND, tmp_path) == GPU_NODES


def test_the_first_reading_names_the_nodes_and_the_reading(tmp_path, caplog):
    _tree(tmp_path, {12: 512_000})
    _reader(tmp_path, Clock()).check()
    assert _lines(caplog) == [
        f"{LINE_TAG} nid1: reads the anonymous host pages on NUMA nodes 4,12,20,28, outside the bind 0,1,2,3, every "
        "60 s; alerts above 1.0 GB; now node4=0.00 node12=0.52 node20=0.00 node28=0.00 GB"
    ]


def test_a_node_above_the_alert_line_gets_an_alert_at_each_reading(tmp_path, caplog):
    # Two nodes above the line and two under it.
    _tree(tmp_path, {4: 900_000, 12: 14_912_110, 20: 13_183_594})
    clock = Clock()
    reader = _reader(tmp_path, clock)
    reader.check()
    clock.now += 60
    reader.check()
    alerts = [line for line in _lines(caplog) if " ALERT " in line]
    assert len(alerts) == 4
    assert alerts[0] == (
        f"{LINE_TAG} ALERT nid1: NUMA node 12 holds 15.27 GB of anonymous host pages, above 1.0 GB, outside the bind "
        "0,1,2,3 (node4=0.92 node12=15.27 node20=13.50 node28=0.00 GB)"
    )
    assert alerts[1].startswith(f"{LINE_TAG} ALERT nid1: NUMA node 20 holds 13.50 GB")


def test_a_node_at_the_alert_line_gets_no_alert(tmp_path, caplog):
    _tree(tmp_path, {4: 976_562})  # 0.99999949 GB, under 1.0 GB
    _reader(tmp_path, Clock()).check()
    assert not [line for line in _lines(caplog) if " ALERT " in line]


def test_the_report_gives_each_nodes_highest_reading_since_the_last_report(tmp_path, caplog):
    clock = Clock()
    reader = _reader(tmp_path, clock, report_seconds=120)
    _tree(tmp_path, {})
    reader.check()
    _tree(tmp_path, {20: 500_000})
    clock.now += 60
    reader.check()
    _tree(tmp_path, {})
    clock.now += 60
    reader.check()
    clock.now += 60
    reader.check()
    reports = [line for line in _lines(caplog) if "highest" in line]
    assert reports == [
        f"{LINE_TAG} nid1: highest over the last 120 s: node4=0.00 node12=0.00 node20=0.51 node28=0.00 GB"
    ]
    clock.now += 60
    reader.check()
    assert _lines(caplog)[-1] == (
        f"{LINE_TAG} nid1: highest over the last 120 s: node4=0.00 node12=0.00 node20=0.00 node28=0.00 GB"
    )


def test_a_reading_that_fails_is_an_alert_and_the_next_reading_still_runs(tmp_path, caplog):
    _tree(tmp_path, {})
    (tmp_path / "node12" / "meminfo").unlink()
    clock = Clock()
    reader = _reader(tmp_path, clock)
    reader.check()
    assert _lines(caplog)[-1].startswith(
        f"{LINE_TAG} ALERT nid1: the reading of NUMA nodes 4,12,20,28 failed: FileNotFoundError"
    )
    _tree(tmp_path, {})
    clock.now += 60
    reader.check()
    assert "reads the anonymous host pages" in _lines(caplog)[-1]


def test_the_thread_reads_at_start_and_ends_on_stop(tmp_path, caplog):
    _tree(tmp_path, {})
    reader = HostPagesReader("nid1", BOUND, GPU_NODES, tmp_path, 1, 1.0, 3600, time.monotonic)
    thread = reader.start()
    assert thread.daemon
    deadline = time.monotonic() + 10
    while not _lines(caplog) and time.monotonic() < deadline:
        time.sleep(0.05)
    reader.stop()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert "reads the anonymous host pages" in _lines(caplog)[0]


def test_a_bind_that_holds_every_memory_node_starts_no_reader(tmp_path, caplog):
    _tree(tmp_path, {})
    every = memory_nodes(tmp_path)
    assert start_outside_bind_reader("nid1", every, tmp_path, 60, 1.0, 3600, time.monotonic) is None
    assert _lines(caplog) == [
        f"{LINE_TAG} nid1: every memory node is inside the bind 0,1,2,3,4,12,20,28; nothing to read"
    ]


def test_this_machines_reader_reads_every_memory_node_outside_node_0(caplog):
    reader = start_outside_bind_reader("here", (0,), NODE_ROOT, 3600, 1.0, 3600, time.monotonic)
    if reader is None:
        pytest.skip("this machine has one memory node")
    deadline = time.monotonic() + 10
    while not _lines(caplog) and time.monotonic() < deadline:
        time.sleep(0.05)
    reader.stop()
    assert reader.nodes == tuple(node for node in memory_nodes(NODE_ROOT) if node != 0)
    assert _lines(caplog)[0].startswith(f"{LINE_TAG} here: reads the anonymous host pages on NUMA nodes ")
