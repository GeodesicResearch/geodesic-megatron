# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Read the anonymous host pages on one host's NUMA nodes outside a memory bind, and log what a person must see.

Under a ``numa_bind:`` block (``scripts/training/numa_bind.py``) every rank's host memory is bound to some of the
host's memory nodes. The other memory nodes, on GH200 the GPUs' own memory, should then hold no host pages of the run.
The first rank of each node runs one reader. Every ``check_seconds`` it reads the AnonPages of each memory node
outside the bind, in decimal GB, and logs:
- a start line at its first reading, naming the nodes it reads and the reading;
- an ALERT line for each node that holds more than ``alert_gb`` at a reading, and an ALERT line for a reading that
  fails;
- every ``report_seconds``, a line with each node's highest reading since the last such line, so the log shows that
  the reader still runs.
The reader only reports and never stops the run. A stage's watch (``scripts/telemetry/run_watch.py``) reads the ALERT
lines back from the training log with ``logged_alert``.

Public names:
- ``LINE_TAG``: the tag that opens every line; ``ALERT`` follows it on an alert line
- ``outside_nodes``: the memory nodes outside a bind
- ``HostPagesReader``: one host's reader; ``check`` takes one reading, ``start`` takes them on a daemon thread
- ``start_outside_bind_reader``: start the reader of this host, or log that it has no node to read
- ``LoggedAlert``, ``logged_alert``: an ALERT line of a reader as a training log holds it
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from scripts.telemetry.numa_nodes import memory_nodes, node_meminfo


logger = logging.getLogger(__name__)

LINE_TAG = "[numa-host-pages]"
KIB = 1024
GB = 1e9
# An ALERT line from its tag: the host, then the node it alerts on or the failed reading.
_ALERT_RE = re.compile(re.escape(LINE_TAG) + r" ALERT (?P<host>[^:\s]+): (?P<subject>NUMA node \d+|the reading)")


class LoggedAlert(NamedTuple):
    """One ALERT line of a reader: what it alerts on (the host and ``NUMA node <n>``, or the host and ``the reading``
    when a reading failed) and the line's text from the tag on."""

    subject: str
    text: str


def logged_alert(line: str) -> LoggedAlert | None:
    """The reader's ALERT in ``line``, a line of a training log that may carry a prefix of the logging handler before
    the tag, or None when the line holds none."""
    match = _ALERT_RE.search(line)
    if match is None:
        return None
    return LoggedAlert(f"{match['host']} {match['subject']}", line[match.start() :].rstrip("\n"))


def outside_nodes(bound: tuple[int, ...], root: Path) -> tuple[int, ...]:
    """The nodes under ``root`` that hold memory and are not in ``bound``."""
    return tuple(node for node in memory_nodes(root) if node not in bound)


def _nodes_text(nodes: tuple[int, ...]) -> str:
    return ",".join(map(str, nodes))


def _readings_text(readings: dict[int, float]) -> str:
    return " ".join(f"node{node}={gb:.2f}" for node, gb in readings.items())


class HostPagesReader:
    """One host's reader of the anonymous host pages on ``nodes``, the memory nodes outside the bind ``bound``.

    ``clock`` gives seconds on a clock that only moves forward (``time.monotonic``).
    """

    def __init__(
        self,
        host: str,
        bound: tuple[int, ...],
        nodes: tuple[int, ...],
        root: Path,
        check_seconds: int,
        alert_gb: float,
        report_seconds: int,
        clock: Callable[[], float],
    ):
        self.host = host
        self.bound = bound
        self.nodes = nodes
        self.root = root
        self.check_seconds = check_seconds
        self.alert_gb = alert_gb
        self.report_seconds = report_seconds
        self.clock = clock
        self._highest = dict.fromkeys(nodes, 0.0)
        self._last_report: float | None = None
        self._stop = threading.Event()

    def _read(self) -> dict[int, float]:
        return {node: node_meminfo(node, self.root)["AnonPages"] * KIB / GB for node in self.nodes}

    def check(self) -> None:
        """Take one reading and log what it shows (see the module docstring)."""
        now = self.clock()
        try:
            readings = self._read()
        except (OSError, KeyError, ValueError, IndexError) as error:
            logger.warning(
                f"{LINE_TAG} ALERT {self.host}: the reading of NUMA nodes {_nodes_text(self.nodes)} failed: "
                f"{type(error).__name__}: {error}"
            )
            return
        if self._last_report is None:
            logger.info(
                f"{LINE_TAG} {self.host}: reads the anonymous host pages on NUMA nodes {_nodes_text(self.nodes)}, "
                f"outside the bind {_nodes_text(self.bound)}, every {self.check_seconds} s; alerts above "
                f"{self.alert_gb} GB; now {_readings_text(readings)} GB"
            )
            self._last_report = now
        for node, gb in readings.items():
            self._highest[node] = max(self._highest[node], gb)
            if gb > self.alert_gb:
                logger.warning(
                    f"{LINE_TAG} ALERT {self.host}: NUMA node {node} holds {gb:.2f} GB of anonymous host pages, above "
                    f"{self.alert_gb} GB, outside the bind {_nodes_text(self.bound)} ({_readings_text(readings)} GB)"
                )
        if now - self._last_report >= self.report_seconds:
            logger.info(
                f"{LINE_TAG} {self.host}: highest over the last {now - self._last_report:.0f} s: "
                f"{_readings_text(self._highest)} GB"
            )
            self._highest = dict.fromkeys(self.nodes, 0.0)
            self._last_report = now

    def _run(self) -> None:
        self.check()
        while not self._stop.wait(self.check_seconds):
            self.check()

    def start(self) -> threading.Thread:
        """Take a reading now and then every ``check_seconds`` on a daemon thread, until ``stop``."""
        thread = threading.Thread(target=self._run, name="numa-host-pages", daemon=True)
        thread.start()
        return thread

    def stop(self) -> None:
        """End the readings that ``start`` began, after the reading under way."""
        self._stop.set()


def start_outside_bind_reader(
    host: str,
    bound: tuple[int, ...],
    root: Path,
    check_seconds: int,
    alert_gb: float,
    report_seconds: int,
    clock: Callable[[], float],
) -> HostPagesReader | None:
    """Start the reader of the memory nodes outside ``bound`` on this host, and return it; when every memory node is
    inside the bind, log that the reader has nothing to read and return None."""
    nodes = outside_nodes(bound, root)
    if not nodes:
        logger.info(f"{LINE_TAG} {host}: every memory node is inside the bind {_nodes_text(bound)}; nothing to read")
        return None
    reader = HostPagesReader(host, bound, nodes, root, check_seconds, alert_gb, report_seconds, clock)
    reader.start()
    return reader
