"""Record each rank's GPU memory at the start and end of every training step, split into allocator and other parts.

One figure per process does not show which part of the process holds its GPU memory. Each row of the record splits
the figure into three parts:
- allocated: what PyTorch's caching allocator hands out
- reserved minus allocated: what the allocator holds without handing it out
- the process's NVML figure minus reserved: what the process holds outside the allocator, such as the CUDA context
  and NCCL buffers

A row also holds the sum of NVML's figures for every process on the GPU and the device's used memory. The device's
used memory minus that sum is memory that no process holds. The row ends with the meminfo of the NUMA node that holds
the GPU's own memory. On GH200, host pages can land in that node too.

A save runs between iteration n's step end and iteration n+1's step start. The rows on either side of it show what
the save leaves behind.

The environment variable ``ISAMBARD_MEMORY_RECORD=<spec.yaml>`` switches the callback on, as it does for the other
telemetry callbacks. A spec holds exactly one key:
- ``output_dir``: every rank writes ``<run id>/rank<r>.tsv`` there, one header line and then one row per event

Public names:
- ``MemoryRecordSpec``, ``load_memory_record_spec``: read and check a spec
- ``TSV_COLUMNS``: the columns of a record, in order
- ``allocator_figures``: the allocator's figures in a ``torch.cuda.memory_stats()`` mapping
- ``numa_meminfo``: a NUMA node's MemUsed, AnonPages and FilePages
- ``MemoryRecordCallback``: the callback that writes a rank's rows
- ``maybe_build_memory_record``: the callback when the switch names a spec, and None otherwise
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import pynvml
import torch
from scripts.telemetry.telemetry_specs import read_spec, spec_from_env

from megatron.bridge.training.callbacks import Callback


SPEC_ENV = "ISAMBARD_MEMORY_RECORD"
SPEC_KEYS = {"output_dir"}
# The meminfo fields of the GPU's NUMA node that the record keeps, in KiB as the kernel prints them.
NUMA_FIELDS = ("MemUsed", "AnonPages", "FilePages")
# The torch.cuda.memory_stats() keys that the record keeps, under the record's column names.
ALLOCATOR_KEYS = {
    "allocated_bytes": "allocated_bytes.all.current",
    "reserved_bytes": "reserved_bytes.all.current",
    "active_bytes": "active_bytes.all.current",
    "inactive_split_bytes": "inactive_split_bytes.all.current",
    "alloc_retries": "num_alloc_retries",
    "ooms": "num_ooms",
}
TSV_COLUMNS = (
    "time_utc",
    "iteration",
    "event",
    "rank",
    *ALLOCATOR_KEYS,
    "process_bytes",
    "device_processes_bytes",
    "device_used_bytes",
    "numa_node",
    *(f"numa_{name}_kib" for name in NUMA_FIELDS),
)


@dataclass(frozen=True)
class MemoryRecordSpec:
    """A checked spec: the file it came from and the folder the ranks write to."""

    path: Path
    output_dir: Path


def load_memory_record_spec(path: str | Path) -> MemoryRecordSpec:
    """Read and check a spec. Unknown or missing keys raise ValueError."""
    raw = read_spec(path, SPEC_KEYS, "memory record")
    return MemoryRecordSpec(path=Path(path).resolve(), output_dir=Path(raw["output_dir"]))


def allocator_figures(stats: dict[str, Any]) -> dict[str, int]:
    """The record's allocator columns from a ``torch.cuda.memory_stats()`` mapping. A missing key raises KeyError."""
    return {column: int(stats[key]) for column, key in ALLOCATOR_KEYS.items()}


def numa_meminfo(node: int, root: Path = Path("/sys/devices/system/node")) -> dict[str, int]:
    """MemUsed, AnonPages and FilePages of NUMA node ``node`` in KiB, from ``<root>/node<n>/meminfo``. A missing field
    raises KeyError."""
    values = {}
    for line in (root / f"node{node}" / "meminfo").read_text().splitlines():
        parts = line.split()  # "Node 4 MemUsed:  123456 kB"
        values[parts[2].rstrip(":")] = int(parts[3])
    return {name: values[name] for name in NUMA_FIELDS}


class MemoryRecordCallback(Callback):
    """Writes one row per rank at every step start and step end (see the module docstring)."""

    def __init__(self, spec: MemoryRecordSpec, run_id: str):
        self.spec = spec
        self.run_dir = spec.output_dir / run_id
        self._out: TextIO | None = None
        self._handle = None
        self._numa_node: int | None = None
        self._rank: int | None = None

    def on_train_start(self, ctx) -> None:
        self._rank = torch.distributed.get_rank()
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByPciBusId(
            f"{props.pci_domain_id:08X}:{props.pci_bus_id:02X}:{props.pci_device_id:02X}.0"
        )
        self._numa_node = pynvml.nvmlDeviceGetNumaNodeId(self._handle)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._out = open(
            self.run_dir / f"rank{self._rank}.tsv", "w", buffering=1
        )  # line-buffered: rows survive a crash
        self._out.write("\t".join(TSV_COLUMNS) + "\n")

    def _process_figures(self) -> dict[str, int]:
        used = {
            process.pid: int(process.usedGpuMemory)
            for process in pynvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
        }
        pid = os.getpid()
        if pid not in used:
            raise RuntimeError(f"memory record: NVML lists no process {pid} on this rank's GPU")
        return {"process_bytes": used[pid], "device_processes_bytes": sum(used.values())}

    def _write(self, ctx, event: str) -> None:
        row = {
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "iteration": ctx.state.train_state.step + 1,
            "event": event,
            "rank": self._rank,
            **allocator_figures(torch.cuda.memory_stats()),
            **self._process_figures(),
            "device_used_bytes": int(pynvml.nvmlDeviceGetMemoryInfo(self._handle).used),
            "numa_node": self._numa_node,
            **{f"numa_{name}_kib": value for name, value in numa_meminfo(self._numa_node).items()},
        }
        self._out.write("\t".join(str(row[column]) for column in TSV_COLUMNS) + "\n")

    def on_train_step_start(self, ctx) -> None:
        self._write(ctx, "step_start")

    def on_train_step_end(self, ctx) -> None:
        self._write(ctx, "step_end")

    def on_train_end(self, ctx) -> None:
        self._out.close()
        pynvml.nvmlShutdown()


def maybe_build_memory_record(run_id: str) -> MemoryRecordCallback | None:
    """The callback when ``ISAMBARD_MEMORY_RECORD`` names a spec, and None when it is unset or empty."""
    spec = spec_from_env(SPEC_ENV, load_memory_record_spec)
    return None if spec is None else MemoryRecordCallback(spec, run_id)
