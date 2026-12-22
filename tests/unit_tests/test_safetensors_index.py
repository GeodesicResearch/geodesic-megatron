# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for scripts/checkpoint/safetensors_index.py.

The shards are real safetensors files written with the library's own ``save_file``, and the index is the JSON file
Hugging Face writes beside them.
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from scripts.checkpoint.safetensors_index import checked_weight_map
from scripts.checkpoint.safetensors_shards import INDEX_FILE

from pipeline.export.export_clone import ExportError


def write_sharded(directory: Path, shards: dict[str, list[str]]) -> dict[str, str]:
    """Write each shard with its tensors (one small tensor per name) and return the agreeing weight map."""
    directory.mkdir(parents=True, exist_ok=True)
    for shard, names in shards.items():
        save_file({name: torch.zeros(2) for name in names}, str(directory / shard))
    return {name: shard for shard, names in shards.items() for name in names}


def write_index(directory: Path, weight_map: dict[str, str]) -> None:
    (directory / INDEX_FILE).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


SHARDS = {"model-00001.safetensors": ["a", "b"], "model-00002.safetensors": ["c"]}


def test_an_index_that_agrees_with_its_shards_is_returned(tmp_path):
    agreeing = write_sharded(tmp_path, SHARDS)
    write_index(tmp_path, agreeing)
    assert checked_weight_map(tmp_path) == agreeing


@pytest.mark.parametrize(
    "change",
    [
        {"a": "model-00002.safetensors"},  # a tensor put in a shard that does not hold it
        {"a": "model-00009.safetensors"},  # a shard that does not exist
    ],
    ids=["wrong shard", "missing shard"],
)
def test_an_index_that_disagrees_with_its_shards_is_refused(tmp_path, change):
    agreeing = write_sharded(tmp_path, SHARDS)
    write_index(tmp_path, agreeing | change)
    with pytest.raises(ExportError):
        checked_weight_map(tmp_path)


def test_an_index_that_maps_no_tensor_is_refused(tmp_path):
    """An export whose index maps nothing holds no model, however many shards sit beside it."""
    write_sharded(tmp_path, SHARDS)
    write_index(tmp_path, {})
    with pytest.raises(ExportError, match="maps no tensor"):
        checked_weight_map(tmp_path)


@pytest.mark.parametrize("outside", ["relative", "absolute"])
def test_an_index_naming_a_file_outside_its_directory_is_refused(tmp_path, outside):
    """Hugging Face loads the file the index names, so a file outside the checkpoint's directory is not one of its
    shards, even when it holds exactly the tensors the index puts there."""
    checkpoint = tmp_path / "checkpoint"
    agreeing = write_sharded(checkpoint, SHARDS)
    moved = SHARDS["model-00001.safetensors"]
    write_sharded(tmp_path / "elsewhere", {"model-00001.safetensors": moved})
    target = (
        "../elsewhere/model-00001.safetensors"
        if outside == "relative"
        else str(tmp_path / "elsewhere" / "model-00001.safetensors")
    )
    write_index(checkpoint, agreeing | {name: target for name in moved})
    with pytest.raises(ExportError, match="not a file of"):
        checked_weight_map(checkpoint)


def test_an_unreadable_index_is_refused(tmp_path):
    write_sharded(tmp_path, SHARDS)
    (tmp_path / INDEX_FILE).write_text("not json")
    # The directory name carries this test's name, so the message must be matched by what it says of the index.
    with pytest.raises(ExportError, match=r"model\.safetensors\.index\.json: the index is not JSON"):
        checked_weight_map(tmp_path)
