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

"""The safetensors shards of an HF model directory: headers, the index and atomic writes.

Shared by the MQ vocab extension (``scripts/data/extend_vocab_for_mq.py``), the task-vector transplant
(``scripts/checkpoint/task_vector_transplant.py``), the export's embedding-row count
(``pipeline/export/fixups/model_config.py``) and the index check of the Hub publisher, the export check and the
safetensors comparison (``scripts/checkpoint/safetensors_index.py``).

- ``INDEX_FILE``: the file name of a sharded model's index.
- ``DTYPE_BYTES``: the bytes per element of each whole-byte dtype, which ``shard_tensors`` checks byte counts against.
- ``read_header``: a shard's JSON header and the offset its payload starts at.
- ``safetensors_expected_size``: the byte length a shard's header declares.
- ``shard_tensors``: what one shard's header says about each tensor it holds, as ``TensorMeta``.
- ``index_directory``: every tensor a directory's index maps, checked against the shards' headers.
- ``write_index``: a directory's index, ``total_size`` the sum of the tensors' payload bytes.
- ``partial_path``: the sibling file a write to a destination fills before it is renamed into place.
- ``save_shard_atomically``: a shard written so that it never exists in a partial state.

Everything but ``save_shard_atomically`` parses the files' own bytes with the standard library, and the module
imports torch and ``safetensors.torch`` only inside that writer, so the readers run under a Python without either
(the host Python the Hub publisher runs on).
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable

    import torch


INDEX_FILE = "model.safetensors.index.json"
METADATA_KEY = "__metadata__"
# safetensors refuses a header longer than this, its own limit; a longer declared length is a corrupt shard.
SAFETENSORS_HEADER_LIMIT = 100_000_000
# Bytes per element of the whole-byte dtypes the format names. A tensor of any other dtype is checked for its offsets
# and for the length of its shard, not for its byte count.
DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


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
        return math.prod(self.shape)


def _json_object(raw: bytes, path: Path, what: str) -> dict[str, Any]:
    """``raw`` parsed as a JSON object; ``ShardError`` names ``path`` and ``what`` it is when it is not UTF-8 (the
    encoding safetensors and Hugging Face read, which ``json.loads`` of bytes does not insist on) or not one."""
    try:
        value = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as error:
        raise ShardError(f"{path}: {what} is not UTF-8: {error}") from error
    except ValueError as error:
        raise ShardError(f"{path}: {what} is not JSON: {error}") from error
    except RecursionError as error:
        raise ShardError(f"{path}: {what} is nested too deeply to be JSON of a tensor listing") from error
    if not isinstance(value, dict):
        raise ShardError(f"{path}: {what} is a JSON {type(value).__name__}, not an object")
    return value


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    """The JSON header of the safetensors file at ``path`` and the byte offset at which its payload starts.

    The layout is an 8-byte little-endian header length, the JSON header, then the payload that the header's
    ``data_offsets`` index from zero. Refuses (``ShardError``) a file shorter than the length field, a declared length
    past the format's limit (``SAFETENSORS_HEADER_LIMIT``) or past the end of the file, both before anything is read
    into memory, and a header that is not a JSON object. A failure to open or read the file is raised as it is: whether
    it says anything about the model is the caller's to judge.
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
    return _json_object(raw, path, "the safetensors header"), 8 + header_len


def _declared_size(header: dict[str, Any], payload_start: int) -> int:
    """The byte length a shard has if its payload ends at the largest ``data_offsets`` end of ``header``."""
    ends = (entry["data_offsets"][1] for name, entry in header.items() if name != METADATA_KEY)
    return payload_start + max(ends, default=0)


def safetensors_expected_size(path: Path) -> int:
    """Byte length ``path`` must have, according to its own safetensors header.

    The end of the payload is the largest ``data_offsets`` end. A header entry without them raises, because only a shard
    that safetensors did not just write can hold one.
    """
    header, payload_start = read_header(path)
    return _declared_size(header, payload_start)


def partial_path(dest: Path) -> Path:
    """The sibling file that ``save_shard_atomically`` and ``write_index`` fill before they rename it to ``dest``.

    A caller that links a source directory's files into a directory these writers write to must leave this name out,
    because the write follows a link and would rewrite the file the link points at.
    """
    return dest.with_name(dest.name + ".partial")


def _publish_atomically(dest: Path, write: Callable[[Path], None], check: Callable[[Path], None] | None) -> None:
    """Make ``dest`` appear whole or not at all: ``write`` fills the ``partial_path`` of ``dest``, which is fsynced,
    then ``check`` (when given) may refuse it, and only then is it renamed into place.

    A failure at any step leaves ``dest`` as it was and no partial file.
    """
    partial = partial_path(dest)
    try:
        write(partial)
        with open(partial, "rb") as f:
            os.fsync(f.fileno())
        if check is not None:
            check(partial)
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)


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

    def verify_length(partial: Path) -> None:
        expected = safetensors_expected_size(partial)
        actual = partial.stat().st_size
        if expected != actual:
            raise OSError(
                f"{dest.name}: wrote {actual:,} bytes but its header declares {expected:,} "
                f"(short by {expected - actual:,}). Refusing to publish a truncated shard."
            )

    _publish_atomically(dest, lambda partial: safetensors.torch.save_file(tensors, partial), verify_length)


def shard_tensors(hf_dir: Path, shard: str) -> dict[str, TensorMeta]:
    """What the header of the shard ``hf_dir / shard`` says about each tensor it holds, by name.

    Refuses (``ShardError``) what ``read_header`` refuses and a header entry that is not a tensor description: not a
    mapping, or without a dtype, a shape and a pair of data offsets. It also refuses a header the shard cannot honour:
    offsets that do not run forward from zero, a byte count other than the shape's times the dtype's width (for a dtype
    of ``DTYPE_BYTES``), and a file whose length is not the one its header declares, which is a shard cut short.
    """
    path = hf_dir / shard
    header, payload_start = read_header(path)
    meta: dict[str, TensorMeta] = {}
    for name, entry in header.items():
        if name == METADATA_KEY:
            continue
        try:
            start, end = entry["data_offsets"]
            shape = tuple(entry["shape"])
            if not all(type(dim) is int and dim >= 0 for dim in shape):
                raise ValueError(f"shape {shape} is not a tuple of sizes")
            tensor = TensorMeta(shard=shard, dtype=entry["dtype"], shape=shape, nbytes=end - start)
        except (KeyError, TypeError, ValueError) as error:
            raise ShardError(f"{path}: the header entry of {name!r} is not a tensor description: {error!r}") from error
        if not 0 <= start <= end:
            raise ShardError(f"{path}: the data offsets of {name!r} are [{start}, {end}], not forward from zero")
        width = DTYPE_BYTES.get(tensor.dtype)
        if width is not None and tensor.nbytes != tensor.numel * width:
            raise ShardError(
                f"{path}: {name!r} holds {tensor.nbytes:,} bytes, not its shape {tensor.shape} of {tensor.dtype} "
                f"({tensor.numel * width:,} bytes)"
            )
        meta[name] = tensor
    declared = _declared_size(header, payload_start)
    if path.stat().st_size != declared:
        raise ShardError(f"{path}: holds {path.stat().st_size:,} bytes, its header declares {declared:,}")
    return meta


def _read_index(hf_dir: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """The directory's index as ``(weight map, metadata)``: tensor name to shard file name. ``ShardError`` for an index
    that is missing, not UTF-8, not a JSON object, mapping no tensor or naming a shard other than by its file name."""
    index_path = hf_dir / INDEX_FILE
    if not index_path.is_file():
        raise ShardError(f"{hf_dir}: no {INDEX_FILE}; only a sharded safetensors model with an index is accepted")
    index = _json_object(index_path.read_bytes(), index_path, "the index")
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
    return weight_map, metadata


def index_directory(hf_dir: Path) -> tuple[dict[str, TensorMeta], dict[str, Any]]:
    """Every tensor the directory's index maps, read from the shards' own headers, and the index's metadata.

    Refuses (``ShardError``) a directory without an index (a model saved as one ``model.safetensors`` included), an
    index that is not UTF-8, is not a JSON object or maps no tensor, a shard named by anything but its file name, a
    ``.safetensors`` file holding tensors that the index does not name, a shard the index names that is missing, and
    a shard holding other tensors than the index maps to it. The returned mapping is keyed by tensor name.
    """
    weight_map, metadata = _read_index(hf_dir)
    present = {p.name for p in hf_dir.iterdir() if p.name.endswith(".safetensors") and not p.is_dir()}
    # An unnamed file with no tensor is inert: a --not-strict export of a model without MTP layers leaves the shard
    # it planned for them empty, a 16-byte file the index never names.
    unlisted = sorted(name for name in present - set(weight_map.values()) if shard_tensors(hf_dir, name))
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


def write_index(hf_dir: Path, meta: dict[str, TensorMeta], metadata: dict[str, Any]) -> int:
    """Write ``hf_dir``'s index from ``meta``: its weight map, and ``metadata`` with ``total_size`` recomputed.

    ``total_size`` is the sum of the tensors' payload bytes, as the HF convention has it, never a file size. Returns it.
    The index appears whole or not at all: a write that fails leaves the directory's previous index, if any, and no
    partial file.
    """
    total_size = sum(m.nbytes for m in meta.values())
    index = {
        "metadata": {**metadata, "total_size": total_size},
        "weight_map": {name: meta[name].shard for name in sorted(meta)},
    }
    text = json.dumps(index, indent=2) + "\n"
    _publish_atomically(hf_dir / INDEX_FILE, lambda partial: partial.write_text(text), None)
    return total_size
