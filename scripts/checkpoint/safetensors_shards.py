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

"""The safetensors shards of an HF model directory: headers, the index, atomic writes and per-tensor digests.

Shared by the MQ vocab extension (``scripts/data/extend_vocab_for_mq.py``), the task-vector transplant
(``scripts/checkpoint/task_vector_transplant.py``), the export's embedding-row count
(``pipeline/export/fixups/model_config.py``) and the index check of the Hub publisher, the export check and the
safetensors comparison (``scripts/checkpoint/safetensors_index.py``).

- ``INDEX_FILE``: the file name of a sharded model's index.
- ``read_header``: a shard's JSON header and the offset its payload starts at.
- ``safetensors_expected_size``: the byte length a shard's header declares.
- ``shard_tensors``: what one shard's header says about each tensor it holds, as ``TensorMeta``.
- ``index_directory``: every tensor a directory's index maps, checked against the shards' headers.
- ``write_index``: a directory's index, ``total_size`` the sum of the tensors' payload bytes.
- ``tensor_digests``: the sha256 of every tensor's payload bytes.
- ``save_shard_atomically``: a shard written so that it never exists in a partial state.

Everything but ``save_shard_atomically`` parses the files' own bytes with the standard library, and the module
imports torch and ``safetensors.torch`` only inside that writer, so the readers, the digests and the command below
run under a Python without either (the host Python the Hub publisher runs on).

    python scripts/checkpoint/safetensors_shards.py digest <hf model dir>

prints ``<sha256>  <tensor name>`` for every tensor the directory's index maps, sorted by name, so the tensors of
two directories compare with ``diff`` whatever their shard maps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import torch


INDEX_FILE = "model.safetensors.index.json"
METADATA_KEY = "__metadata__"
DIGEST_CHUNK_BYTES = 64 * 1024 * 1024
# safetensors refuses a header longer than this, its own limit; a longer declared length is a corrupt shard.
SAFETENSORS_HEADER_LIMIT = 100_000_000


class ShardError(ValueError):
    """A model directory whose index and shards do not describe one set of tensors."""


@dataclass(frozen=True)
class TensorMeta:
    """What a shard's header says about one tensor: the shard holding it, its dtype, shape and payload bytes."""

    shard: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int

    @property
    def numel(self) -> int:
        """The number of elements (1 for a scalar)."""
        count = 1
        for extent in self.shape:
            count *= extent
        return count


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    """The JSON header of the safetensors file at ``path`` and the byte offset at which its payload starts.

    The layout is an 8-byte little-endian header length, the JSON header, then the payload that the header's
    ``data_offsets`` index from zero. Refuses (``ShardError``) a file shorter than the length field, a declared length
    past the format's limit (``SAFETENSORS_HEADER_LIMIT``) or past the end of the file, both before anything is read
    into memory, and a header that is not a JSON object.
    """
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ShardError(f"{path}: not a safetensors file (shorter than its 8-byte header length)")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len > SAFETENSORS_HEADER_LIMIT:
            raise ShardError(
                f"{path}: header length {header_len:,} exceeds the format's limit of {SAFETENSORS_HEADER_LIMIT:,} bytes"
            )
        after_prefix = os.fstat(f.fileno()).st_size - 8
        if header_len > after_prefix:
            raise ShardError(
                f"{path}: header length {header_len:,} exceeds the file, which holds {after_prefix:,} bytes after it"
            )
        raw = f.read(header_len)
    try:
        header = json.loads(raw)
    except ValueError as error:
        raise ShardError(f"{path}: the safetensors header is not JSON: {error}") from error
    if not isinstance(header, dict):
        raise ShardError(f"{path}: the safetensors header is a JSON {type(header).__name__}, not an object")
    return header, 8 + header_len


def safetensors_expected_size(path: Path) -> int:
    """Byte length ``path`` must have, according to its own safetensors header.

    The end of the payload is the largest ``data_offsets`` end.
    """
    header, payload_start = read_header(path)
    ends = [
        v["data_offsets"][1]
        for k, v in header.items()
        if k != METADATA_KEY and isinstance(v, dict) and "data_offsets" in v
    ]
    return payload_start + (max(ends) if ends else 0)


def save_shard_atomically(tensors: dict[str, torch.Tensor], dest: Path) -> None:
    """Write a safetensors shard so that ``dest`` never exists in a partial state.

    Writes to a sibling temp file, fsyncs it, verifies the file's length matches
    the byte range its own header declares, and only then renames into place.
    A multi-GB write that dies partway (SIGKILL, node eviction, or a quota that
    fills mid-write) otherwise leaves a shard whose header still advertises the
    full payload — readable metadata, truncated data, and no error until
    something tries to load the missing tensors.
    """
    import safetensors.torch

    tmp = dest.with_name(dest.name + ".partial")
    try:
        safetensors.torch.save_file(tensors, tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        expected = safetensors_expected_size(tmp)
        actual = tmp.stat().st_size
        if expected != actual:
            raise OSError(
                f"{dest.name}: wrote {actual:,} bytes but its header declares {expected:,} "
                f"(short by {expected - actual:,}). Refusing to publish a truncated shard."
            )
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def shard_tensors(hf_dir: Path, shard: str) -> dict[str, TensorMeta]:
    """What the header of the shard ``hf_dir / shard`` says about each tensor it holds, by name."""
    header, _ = read_header(hf_dir / shard)
    meta: dict[str, TensorMeta] = {}
    for name, entry in header.items():
        if name == METADATA_KEY:
            continue
        start, end = entry["data_offsets"]
        meta[name] = TensorMeta(shard=shard, dtype=entry["dtype"], shape=tuple(entry["shape"]), nbytes=end - start)
    return meta


def index_directory(hf_dir: Path) -> tuple[dict[str, TensorMeta], dict[str, Any]]:
    """Every tensor the directory's index maps, read from the shards' own headers, and the index's metadata.

    Refuses (``ShardError``) a directory without an index (a model saved as one ``model.safetensors`` included), an
    index that maps no tensor, a shard named by anything but its file name, a ``.safetensors`` file holding tensors
    that the index does not name, a shard the index names that is missing, and a shard holding other tensors than
    the index maps to it. The returned mapping is keyed by tensor name.
    """
    index_path = hf_dir / INDEX_FILE
    if not index_path.is_file():
        raise ShardError(f"{hf_dir}: no {INDEX_FILE}; only a sharded safetensors model with an index is accepted")
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in weight_map.items()
    ):
        raise ShardError(f"{index_path}: weight_map must map tensor names to shard file names")
    if not weight_map:
        raise ShardError(f"{index_path}: the index maps no tensor")
    for shard in sorted(set(weight_map.values())):
        # Hugging Face loads whatever path the index names, so a name with a directory part (../, an absolute
        # path, a subdirectory) names some other file than a shard of this directory.
        if Path(shard).name != shard:
            raise ShardError(f"{hf_dir}: index names {shard!r}, which is not a file of the directory")
    metadata = index.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ShardError(f"{index_path}: metadata must be a mapping")
    present = sorted(p.name for p in hf_dir.iterdir() if p.name.endswith(".safetensors"))
    # An unnamed file with no tensor is inert: a --not-strict export of a model without MTP layers leaves the shard
    # it planned for them empty, a 16-byte file the index never names.
    unlisted = sorted(name for name in set(present) - set(weight_map.values()) if shard_tensors(hf_dir, name))
    if unlisted:
        raise ShardError(f"{hf_dir}: safetensors files the index does not name: {unlisted}")
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(name)
    meta: dict[str, TensorMeta] = {}
    for shard, names in sorted(by_shard.items()):
        path = hf_dir / shard
        if not path.is_file():
            raise ShardError(f"{hf_dir}: the index names {shard}, which is missing")
        held = shard_tensors(hf_dir, shard)
        if set(held) != set(names):
            raise ShardError(
                f"{path}: index promises {len(names)} tensors, shard holds {len(held)}; "
                f"missing {sorted(set(names) - set(held))[:3]}, extra {sorted(set(held) - set(names))[:3]}"
            )
        meta.update(held)
    return meta, metadata


def write_index(hf_dir: Path, meta: dict[str, TensorMeta], metadata: dict[str, Any]) -> Path:
    """Write ``hf_dir``'s index from ``meta``: its weight map, and ``metadata`` with ``total_size`` recomputed.

    ``total_size`` is the sum of the tensors' payload bytes, as the HF convention has it, never a file size.
    """
    total_size = sum(m.nbytes for m in meta.values())
    index = {
        "metadata": {**metadata, "total_size": total_size},
        "weight_map": {name: meta[name].shard for name in sorted(meta)},
    }
    path = hf_dir / INDEX_FILE
    path.write_text(json.dumps(index, indent=2) + "\n")
    return path


def tensor_digests(hf_dir: Path) -> dict[str, str]:
    """The sha256 of every tensor's payload bytes, by name, read at the offsets the shards' headers state.

    Two directories whose tensors digest alike hold the same values whatever their shard maps.
    """
    meta, _ = index_directory(hf_dir)
    digests: dict[str, str] = {}
    for shard in sorted({m.shard for m in meta.values()}):
        path = hf_dir / shard
        header, payload_start = read_header(path)
        with open(path, "rb") as f:
            for name in sorted(n for n, m in meta.items() if m.shard == shard):
                start, end = header[name]["data_offsets"]
                f.seek(payload_start + start)
                digest = hashlib.sha256()
                remaining = end - start
                while remaining:
                    chunk = f.read(min(DIGEST_CHUNK_BYTES, remaining))
                    if not chunk:
                        raise ShardError(f"{path}: {name} is truncated ({remaining:,} bytes short)")
                    digest.update(chunk)
                    remaining -= len(chunk)
                digests[name] = digest.hexdigest()
    return digests


def main(argv: list[str]) -> int:
    """The ``digest`` command: one ``<sha256>  <name>`` line per tensor of the directory, sorted by name."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    digest = commands.add_parser("digest", help="print the sha256 of every tensor's bytes")
    digest.add_argument("hf_dir", type=Path, help="an HF model directory with a safetensors index")
    args = parser.parse_args(argv)
    for name, value in sorted(tensor_digests(args.hf_dir).items()):
        print(f"{value}  {name}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
