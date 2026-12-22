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

"""The shared safetensors shard helpers (scripts/checkpoint/safetensors_shards.py) on tiny real shards.

A few writer tests stand in for safetensors' own ``save_file`` or for ``os.replace`` (a write cut short, a write or a
rename that raises): those are the failures the writers exist to contain, and a real one needs a full disk or a killed
process. The torch-free test runs the real module in a child interpreter that cannot import torch or safetensors.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys

import pytest
import safetensors.torch
import torch
from scripts.checkpoint import safetensors_shards as shards
from scripts.checkpoint.safetensors_shards import INDEX_FILE

from tests.unit_tests.task_vector_fixtures import (
    REPO_ROOT,
    TARGET_SHARDS,
    TENSOR_NAMES,
    model_tensors,
    write_model,
)


def _model(tmp_path):
    return write_model(tmp_path / "model", model_tensors(1, torch.float32), TARGET_SHARDS, {})


def _partial(dest):
    """The sibling file the writers fill before they rename it to ``dest``."""
    return dest.with_name(dest.name + ".partial")


def test_the_writer_refuses_a_truncated_shard_and_leaves_no_partial(tmp_path, monkeypatch):
    """The production failure's signature: the header still advertises the full payload, the file is short."""
    real_save_file = safetensors.torch.save_file

    def save_then_truncate(tensors, path, *args, **kwargs):
        real_save_file(tensors, path, *args, **kwargs)
        with open(path, "r+b") as f:
            f.truncate(f.seek(0, 2) - 16)

    monkeypatch.setattr(safetensors.torch, "save_file", save_then_truncate)
    dest = tmp_path / "shard.safetensors"
    with pytest.raises(OSError, match="short by 16.*Refusing to publish a truncated shard"):
        shards.save_shard_atomically({"a": torch.zeros(4, 8, dtype=torch.bfloat16)}, dest)
    assert not dest.exists()
    assert not _partial(dest).exists()


def test_the_writer_leaves_no_partial_when_the_write_itself_fails(tmp_path, monkeypatch):
    """A save that raises (out of quota, say) publishes nothing and leaves no ``.partial`` behind."""

    def out_of_quota(*_args, **_kwargs):
        raise OSError("simulated out-of-quota")

    monkeypatch.setattr(safetensors.torch, "save_file", out_of_quota)
    dest = tmp_path / "shard.safetensors"
    with pytest.raises(OSError, match="simulated out-of-quota"):
        shards.save_shard_atomically({"a": torch.zeros(4, 8, dtype=torch.bfloat16)}, dest)
    assert not dest.exists()
    assert not _partial(dest).exists()


def test_the_writer_publishes_a_whole_shard_whose_size_is_its_header(tmp_path):
    dest = tmp_path / "shard.safetensors"
    shards.save_shard_atomically({"a": torch.ones(2, 3), "b": torch.zeros(5, dtype=torch.bfloat16)}, dest)
    assert shards.safetensors_expected_size(dest) == dest.stat().st_size
    assert not _partial(dest).exists()
    assert sorted(safetensors.torch.load_file(dest)) == ["a", "b"]


@pytest.mark.parametrize("writer", ["shard", "index"])
def test_a_link_at_the_temporary_name_is_replaced_not_followed(tmp_path, writer):
    """An output directory can hold a link at ``<dest>.partial`` (a file of an input directory linked in). The writers
    fill that name, and a write follows a link, so they must remove it first: the file it points at stays as it was and
    the destination is a regular file."""
    victim = tmp_path / "victim.txt"
    victim.write_text("not to be rewritten")
    model = _model(tmp_path)
    dest = model / ("new-shard.safetensors" if writer == "shard" else INDEX_FILE)
    _partial(dest).symlink_to(victim)
    if writer == "shard":
        shards.save_shard_atomically({"a": torch.ones(2)}, dest)
    else:
        meta, metadata = shards.index_directory(model)
        shards.write_index(model, meta, metadata)
    assert victim.read_text() == "not to be rewritten"
    assert dest.is_file() and not dest.is_symlink()
    assert not _partial(dest).is_symlink() and not _partial(dest).exists()


def _shard_bytes(declared_length: int, header: bytes) -> bytes:
    return struct.pack("<Q", declared_length) + header


UTF16_HEADER = "{}".encode("utf-16")


@pytest.mark.parametrize(
    "content, file_size, message",
    [
        (b"\x01\x02\x03", None, "shorter than its 8-byte header length"),
        # Read whole, a 150 MB header would be read into memory before json refused it.
        (struct.pack("<Q", 150_000_000), 160_000_000, r"header length 150,000,000 exceeds the format's limit"),
        # A length no allocation could hold: refused before the read is attempted.
        (_shard_bytes(2**62, b"{}"), None, "exceeds the format's limit"),
        # Read, a length past the end of a 64-byte file would return what the file holds and fail as JSON instead.
        (struct.pack("<Q", 1_000), 64, r"header length 1,000 exceeds the file, which holds 56 bytes after it"),
        (_shard_bytes(9, b"{not json"), None, "the safetensors header is not JSON"),
        # The format is UTF-8 only, and json.loads of bytes would read UTF-16 and UTF-32 as well.
        (_shard_bytes(len(UTF16_HEADER), UTF16_HEADER), None, "the safetensors header is not UTF-8"),
        (_shard_bytes(6, b"[1, 2]"), None, "the safetensors header is a JSON list, not an object"),
    ],
    ids=[
        "no length field",
        "beyond the format's limit",
        "beyond any allocation",
        "beyond the file",
        "not JSON",
        "utf-16",
        "a list",
    ],
)
def test_read_header_refuses_a_header_the_shard_cannot_hold(tmp_path, content, file_size, message):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    with shard.open("wb") as handle:
        handle.write(content)
        if file_size is not None:
            handle.truncate(file_size)
    with pytest.raises(shards.ShardError, match=message):
        shards.read_header(shard)


def test_read_header_returns_the_header_and_where_the_payload_starts(tmp_path):
    model = _model(tmp_path)
    header, payload_start = shards.read_header(model / "model-00002-of-00002.safetensors")
    assert sorted(header) == [shards.METADATA_KEY, "head", "l1.w"]
    (length,) = struct.unpack("<Q", (model / "model-00002-of-00002.safetensors").read_bytes()[:8])
    assert payload_start == 8 + length


def test_shard_tensors_describes_one_shard_from_its_header(tmp_path):
    model = _model(tmp_path)
    held = shards.shard_tensors(model, "model-00002-of-00002.safetensors")
    assert held == {
        "head": shards.TensorMeta(shard="model-00002-of-00002.safetensors", dtype="BF16", shape=(8, 4), nbytes=64),
        "l1.w": shards.TensorMeta(shard="model-00002-of-00002.safetensors", dtype="BF16", shape=(4, 4), nbytes=32),
    }


@pytest.mark.parametrize(
    "entry",
    [
        {"dtype": "F32", "shape": [1]},
        {"dtype": "F32", "data_offsets": [0, 4]},
        "a string",
        {"dtype": "F32", "shape": [1], "data_offsets": [0]},
        {"dtype": "F32", "shape": ["a"], "data_offsets": [0, 4]},
        {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]},
    ],
    ids=["no data offsets", "no shape", "not a mapping", "one offset", "a size that is no number", "a negative size"],
)
def test_shard_tensors_refuses_a_header_entry_that_is_not_a_tensor_description(tmp_path, entry):
    """A damaged header is a ``ShardError`` the tools report as a refusal, not a ``KeyError`` or ``TypeError``."""
    header = json.dumps({"t": entry}).encode()
    shard = tmp_path / "model-00001-of-00001.safetensors"
    shard.write_bytes(_shard_bytes(len(header), header))
    with pytest.raises(shards.ShardError, match=r"model-00001-of-00001.safetensors: the header entry of 't' is not a"):
        shards.shard_tensors(tmp_path, shard.name)


def _shard_of(entries: dict, payload: bytes) -> bytes:
    header = json.dumps(entries).encode()
    return _shard_bytes(len(header), header) + payload


@pytest.mark.parametrize(
    "entries, payload, message",
    [
        # A negative byte count would otherwise reach the total_size of the index.
        ({"t": {"dtype": "F32", "shape": [1], "data_offsets": [8, 0]}}, bytes(8), "not forward from zero"),
        # F32 times a shape of [2] is eight bytes, not the four the offsets give.
        (
            {"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}},
            bytes(4),
            r"'t' holds 4 bytes, not its shape \(2,\) of F32 \(8 bytes\)",
        ),
        # A shard cut short, as a copy that ran out of quota leaves it: the header still declares the full payload.
        (
            {"t": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}},
            bytes(12),
            "holds .* bytes, its header declares",
        ),
    ],
    ids=["offsets run backwards", "byte count other than shape times dtype", "file shorter than its header says"],
)
def test_shard_tensors_refuses_a_header_the_shard_cannot_honour(tmp_path, entries, payload, message):
    """Each refusal needs no tensor data, so a tool that reads headers before it writes refuses these first."""
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(_shard_of(entries, payload))
    with pytest.raises(shards.ShardError, match=message):
        shards.shard_tensors(tmp_path, "model-00001-of-00001.safetensors")


def test_index_directory_refuses_a_shard_cut_short(tmp_path):
    model = _model(tmp_path)
    shard = model / "model-00002-of-00002.safetensors"
    with shard.open("r+b") as handle:
        handle.truncate(shard.stat().st_size - 16)
    with pytest.raises(
        shards.ShardError, match="model-00002-of-00002.safetensors: holds .* bytes, its header declares"
    ):
        shards.index_directory(model)


def test_a_dtype_outside_the_table_is_checked_for_offsets_and_length_only(tmp_path):
    """Three four-bit values fill two bytes, which no whole-byte width gives, so the byte count is not checked."""
    entries = {"t": {"dtype": "F4", "shape": [3], "data_offsets": [0, 2]}}
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(_shard_of(entries, bytes(2)))
    held = shards.shard_tensors(tmp_path, "model-00001-of-00001.safetensors")
    assert held == {"t": shards.TensorMeta(shard="model-00001-of-00001.safetensors", dtype="F4", shape=(3,), nbytes=2)}


def test_a_header_nested_too_deeply_is_refused(tmp_path):
    """json.loads raises RecursionError on it, which would otherwise escape the tools as a traceback."""
    header = b"[" * 20_000 + b"]" * 20_000
    shard = tmp_path / "model-00001-of-00001.safetensors"
    shard.write_bytes(_shard_bytes(len(header), header))
    with pytest.raises(shards.ShardError, match="nested too deeply"):
        shards.read_header(shard)


def test_index_directory_reads_every_tensor_from_the_shards_own_headers(tmp_path):
    model = _model(tmp_path)
    meta, metadata = shards.index_directory(model)
    assert sorted(meta) == sorted(TENSOR_NAMES)
    assert meta["emb"] == shards.TensorMeta(
        shard="model-00001-of-00002.safetensors", dtype="BF16", shape=(8, 4), nbytes=64
    )
    assert meta["l0.A_log"].dtype == "F32" and meta["l0.A_log"].numel == 4 and meta["l0.A_log"].nbytes == 16
    assert metadata == {"total_size": sum(m.nbytes for m in meta.values())}


def test_index_directory_refuses_a_shard_holding_other_tensors(tmp_path):
    model = _model(tmp_path)
    index = json.loads((model / INDEX_FILE).read_text())
    index["weight_map"]["head"] = "model-00001-of-00002.safetensors"
    (model / INDEX_FILE).write_text(json.dumps(index))
    with pytest.raises(
        shards.ShardError,
        match=r"model-00001-of-00002.safetensors: index promises \d+ tensors, shard holds \d+; missing \['head'\], extra \[\]",
    ):
        shards.index_directory(model)


@pytest.mark.parametrize(
    "content, message",
    [
        (b"{not json", "the index is not JSON"),
        (b'["weight_map"]', "the index is a JSON list, not an object"),
        # Hugging Face reads the index as UTF-8, and json.loads of bytes would read this one.
        ('{"weight_map": {}}'.encode("utf-16"), "the index is not UTF-8"),
    ],
    ids=["not JSON", "a list", "not UTF-8"],
)
def test_index_directory_refuses_an_index_that_is_not_a_json_object_in_utf8(tmp_path, content, message):
    model = _model(tmp_path)
    (model / INDEX_FILE).write_bytes(content)
    with pytest.raises(shards.ShardError, match=message):
        shards.index_directory(model)


def test_index_directory_refuses_a_missing_index(tmp_path):
    model = tmp_path / "single"
    model.mkdir()
    safetensors.torch.save_file({"a": torch.zeros(2)}, str(model / "model.safetensors"))
    with pytest.raises(shards.ShardError, match="no model.safetensors.index.json"):
        shards.index_directory(model)


def test_index_directory_refuses_a_safetensors_file_the_index_does_not_name(tmp_path):
    model = _model(tmp_path)
    safetensors.torch.save_file({"a": torch.zeros(2)}, str(model / "stray.safetensors"))
    with pytest.raises(shards.ShardError, match=r"files the index does not name: \['stray.safetensors'\]"):
        shards.index_directory(model)


def test_index_directory_accepts_an_unnamed_shard_that_holds_no_tensor(tmp_path):
    """A --not-strict export of an MTP-less model leaves the shard planned for the MTP tensors empty and unnamed."""
    model = _model(tmp_path)
    expected = shards.index_directory(model)
    safetensors.torch.save_file({}, str(model / "model-00003-of-00003.safetensors"))
    assert (model / "model-00003-of-00003.safetensors").stat().st_size == 16, "the 16-byte file the exporter leaves"
    assert shards.index_directory(model) == expected


def test_index_directory_refuses_an_index_that_maps_no_tensor(tmp_path):
    """An index that maps nothing holds no model, however many shards sit beside it."""
    model = _model(tmp_path)
    (model / INDEX_FILE).write_text(json.dumps({"metadata": {}, "weight_map": {}}))
    with pytest.raises(shards.ShardError, match="maps no tensor"):
        shards.index_directory(model)


@pytest.mark.parametrize("outside", ["relative", "absolute"])
def test_index_directory_refuses_a_shard_named_by_a_path_outside_the_directory(tmp_path, outside):
    """Hugging Face loads the file the index names, and the transplant would write that name under its output
    directory, so a name with a directory part is refused even when the file holds the tensors the index puts there."""
    model = _model(tmp_path)
    index = json.loads((model / INDEX_FILE).read_text())
    name = next(iter(index["weight_map"]))
    shard = index["weight_map"][name]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    shutil.copy(model / shard, elsewhere / shard)
    index["weight_map"][name] = f"../elsewhere/{shard}" if outside == "relative" else str(elsewhere / shard)
    (model / INDEX_FILE).write_text(json.dumps(index))
    with pytest.raises(shards.ShardError, match="not a file of the directory"):
        shards.index_directory(model)


def test_index_directory_refuses_a_shard_the_index_names_but_is_missing(tmp_path):
    model = _model(tmp_path)
    (model / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(shards.ShardError, match="model-00002-of-00002.safetensors, which is missing"):
        shards.index_directory(model)


def test_write_index_total_size_is_the_sum_of_tensor_bytes(tmp_path):
    model = _model(tmp_path)
    meta, metadata = shards.index_directory(model)
    (model / INDEX_FILE).write_text("{}")
    written = shards.write_index(model, meta, {**metadata, "total_size": 1, "format": "pt"})
    index = json.loads((model / INDEX_FILE).read_text())
    expected = sum(t.numel() * t.element_size() for t in model_tensors(1, torch.float32).values())
    assert index["metadata"] == {"total_size": expected, "format": "pt"}
    assert index["weight_map"] == {name: meta[name].shard for name in TENSOR_NAMES}
    assert written == expected, "the total_size that was written is returned"


def test_a_write_of_the_index_that_fails_leaves_the_index_it_replaces_and_no_partial(tmp_path, monkeypatch):
    """The index is the mark of a finished output, so it appears whole or not at all."""
    model = _model(tmp_path)
    meta, metadata = shards.index_directory(model)
    before = (model / INDEX_FILE).read_text()

    def out_of_quota(*_args, **_kwargs):
        raise OSError("simulated out-of-quota")

    monkeypatch.setattr(shards.os, "replace", out_of_quota)
    with pytest.raises(OSError, match="simulated out-of-quota"):
        shards.write_index(model, meta, {**metadata, "format": "changed"})
    assert (model / INDEX_FILE).read_text() == before
    assert not _partial(model / INDEX_FILE).exists()


def test_index_directory_ignores_a_directory_that_is_named_like_a_shard(tmp_path):
    """The scan for unnamed shards that hold tensors reads files only."""
    model = _model(tmp_path)
    (model / "extra.safetensors").mkdir()
    meta, _ = shards.index_directory(model)
    assert sorted(meta) == sorted(TENSOR_NAMES)


def test_the_expected_size_of_a_shard_whose_header_entry_has_no_offsets_is_not_guessed(tmp_path):
    """The size check runs on a shard that was just written, so an entry without data_offsets raises instead of
    leaving that tensor out of the size."""
    shard = tmp_path / "model-00001-of-00001.safetensors"
    header = json.dumps({"a": {"dtype": "F32", "shape": [1]}}).encode()
    shard.write_bytes(_shard_bytes(len(header), header))
    with pytest.raises(KeyError, match="data_offsets"):
        shards.safetensors_expected_size(shard)


def test_the_readers_run_without_torch(tmp_path):
    """The Hub publisher reads headers on the host Python, which has no torch. A child interpreter in isolated mode
    whose ``import torch`` and ``import safetensors`` fail imports the module and indexes a model directory."""
    model = _model(tmp_path)
    child = "\n".join(
        [
            "import sys",
            # A None entry in sys.modules makes any import of that name raise ImportError.
            "sys.modules['torch'] = None",
            "sys.modules['safetensors'] = None",
            f"sys.path.insert(0, {str(REPO_ROOT)!r})",
            "from pathlib import Path",
            "from scripts.checkpoint.safetensors_shards import index_directory",
            f"meta, _ = index_directory(Path({str(model)!r}))",
            "print(*sorted(meta), sep=chr(10))",
        ]
    )
    result = subprocess.run([sys.executable, "-I", "-c", child], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == sorted(TENSOR_NAMES)
