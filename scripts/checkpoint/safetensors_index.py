# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The check of a Hugging Face checkpoint's safetensors index against its shards, raised as an export error.

The Hub publisher (``scripts/hub/publish_models.py``), the export check (``export_check.py``) and the safetensors
comparison (``compare_safetensors.py``) read a checkpoint's index through this module.

- ``checked_weight_map``: a directory's weight map, once each shard it names holds exactly the tensors it maps there.
"""

from __future__ import annotations

from pathlib import Path

from scripts.checkpoint.safetensors_shards import ShardError, index_directory

from pipeline.export.export_clone import ExportError


def checked_weight_map(hf_dir: Path) -> dict[str, str]:
    """The weight map (tensor name -> shard file name) of the safetensors index in ``hf_dir``, once the index is
    checked against its shards by ``safetensors_shards.index_directory``. Raises ExportError for every refusal of
    that check, for an unparsable index or shard, and for a ``.safetensors`` entry that cannot be opened (a dangling
    link); any other failure to read the files is raised as it is."""
    try:
        tensors, _ = index_directory(hf_dir)
    except ShardError as error:
        raise ExportError(str(error)) from error
    except FileNotFoundError as error:
        raise ExportError(f"{hf_dir}: unreadable export: {error!r}") from error
    return {name: tensor.shard for name, tensor in tensors.items()}
