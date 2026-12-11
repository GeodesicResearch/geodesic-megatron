"""Tests of scripts/telemetry/memory_record.py: the spec, the two readers and the callback on a real GPU rank."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from scripts.telemetry.memory_record import (
    ALLOCATOR_KEYS,
    NUMA_FIELDS,
    SPEC_ENV,
    TSV_COLUMNS,
    MemoryRecordCallback,
    allocator_figures,
    load_memory_record_spec,
    maybe_build_memory_record,
    numa_meminfo,
)

from tests.unit_tests.one_rank_nccl_world import init_one_rank_nccl_world


def _write_spec(tmp_path: Path, **changes) -> Path:
    spec = {"output_dir": str(tmp_path / "records")}
    spec.update(changes)
    path = tmp_path / "memory_record.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def test_a_spec_names_the_output_folder(tmp_path):
    spec = load_memory_record_spec(_write_spec(tmp_path))
    assert spec.output_dir == tmp_path / "records"


@pytest.mark.parametrize("spec", [{"output_dir": "records", "interval": 1}, {}])
def test_a_spec_without_exactly_its_output_folder_is_refused(tmp_path, spec):
    path = tmp_path / "memory_record.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="memory record spec"):
        load_memory_record_spec(path)


def test_the_builder_is_off_without_the_switch(monkeypatch):
    monkeypatch.delenv(SPEC_ENV, raising=False)
    assert maybe_build_memory_record("run1") is None


def test_the_builder_reads_the_spec_the_switch_names(monkeypatch, tmp_path):
    monkeypatch.setenv(SPEC_ENV, str(_write_spec(tmp_path)))
    callback = maybe_build_memory_record("run1")
    assert isinstance(callback, MemoryRecordCallback)
    assert callback.run_dir == tmp_path / "records" / "run1"


def test_numa_meminfo_reads_the_kernel_format(tmp_path):
    node = tmp_path / "node4"
    node.mkdir()
    node.joinpath("meminfo").write_text(
        "Node 4 MemTotal:       99614720 kB\n"
        "Node 4 MemFree:        90000000 kB\n"
        "Node 4 MemUsed:         9614720 kB\n"
        "Node 4 FilePages:          1024 kB\n"
        "Node 4 AnonPages:          2048 kB\n"
    )
    assert numa_meminfo(4, root=tmp_path) == {"MemUsed": 9614720, "AnonPages": 2048, "FilePages": 1024}


def test_numa_meminfo_refuses_a_node_without_its_fields(tmp_path):
    node = tmp_path / "node4"
    node.mkdir()
    node.joinpath("meminfo").write_text("Node 4 MemTotal:       99614720 kB\n")
    with pytest.raises(KeyError):
        numa_meminfo(4, root=tmp_path)


def test_numa_meminfo_reads_this_machine():
    assert set(numa_meminfo(0)) == set(NUMA_FIELDS)


@pytest.mark.run_only_on("GPU")
def test_the_callback_writes_a_row_at_each_step_start_and_end(tmp_path):
    from megatron.bridge.training.callbacks import CallbackContext
    from megatron.bridge.training.state import GlobalState

    init_one_rank_nccl_world()
    callback = MemoryRecordCallback(load_memory_record_spec(_write_spec(tmp_path)), "run1")
    state = GlobalState()
    ctx = CallbackContext(state=state, model=[])
    state.train_state.step = 9
    callback.on_train_start(ctx)
    held = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    callback.on_train_step_end(ctx)
    state.train_state.step = 10
    callback.on_train_step_start(ctx)
    callback.on_train_end(ctx)
    del held

    lines = (tmp_path / "records" / "run1" / "rank0.tsv").read_text().splitlines()
    assert lines[0].split("\t") == list(TSV_COLUMNS)
    rows = [dict(zip(TSV_COLUMNS, line.split("\t"))) for line in lines[1:]]
    assert [(row["iteration"], row["event"], row["rank"]) for row in rows] == [
        ("10", "step_end", "0"),
        ("11", "step_start", "0"),
    ]
    for row in rows:
        assert int(row["allocated_bytes"]) >= 256 * 2**20
        assert int(row["reserved_bytes"]) >= int(row["allocated_bytes"])
        assert int(row["process_bytes"]) >= int(row["reserved_bytes"])
        assert int(row["device_processes_bytes"]) >= int(row["process_bytes"])
        assert int(row["device_used_bytes"]) >= int(row["device_processes_bytes"])
        assert int(row["numa_MemUsed_kib"]) >= 0


@pytest.mark.run_only_on("GPU")
def test_allocator_figures_follow_an_allocation():
    torch.cuda.set_device(0)
    before = allocator_figures(torch.cuda.memory_stats())
    held = torch.empty(64 * 2**20, dtype=torch.uint8, device="cuda")
    after = allocator_figures(torch.cuda.memory_stats())
    del held
    assert after["allocated_bytes"] - before["allocated_bytes"] == 64 * 2**20
    assert set(after) == set(ALLOCATOR_KEYS)
