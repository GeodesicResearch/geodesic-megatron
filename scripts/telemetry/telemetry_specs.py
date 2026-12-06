"""The spec files and result files that the training-telemetry callbacks share.

A telemetry callback is switched on by an environment variable that names a YAML spec, and checks the spec's keys.
The gradient accumulation probe, the gradient group norms and the step replay do both through ``spec_from_env`` and
``read_spec``. The probe and the replay also record the spec in each result and write one JSON result per probed
iteration from rank 0, through ``spec_record`` and ``write_iteration_json``. The group norms print to the log.

Public names:
- ``spec_from_env``: the spec that an environment variable names, or None
- ``read_spec``: a spec file's mapping, with exactly the given keys
- ``spec_record``: a spec as JSON-ready data
- ``write_json``: a mapping as an indented JSON file
- ``write_iteration_json``: one iteration's result as ``<run id>_iter<n>.json``
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import yaml
from scripts.mapping_keys import require_keys


Spec = TypeVar("Spec")


def spec_from_env(env: str, loader: Callable[[str], Spec]) -> Spec | None:
    """``loader`` applied to the path in the environment variable ``env``, and None when it is unset or empty."""
    path = os.environ.get(env, "").strip()
    return loader(path) if path else None


def read_spec(path: str | Path, keys: set[str], kind: str) -> dict[str, Any]:
    """The mapping in the YAML file ``path``. Anything but a mapping with exactly ``keys`` raises ValueError, naming
    ``kind`` and the file."""
    return require_keys(yaml.safe_load(Path(path).read_text()), f"{kind} spec {path}", keys)


def _record(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, re.Pattern):
        return value.pattern
    if dataclasses.is_dataclass(value):
        return {field.name: _record(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, (list, tuple)):
        return [_record(item) for item in value]
    return value


def spec_record(spec: Any) -> dict[str, Any]:
    """A spec dataclass as JSON-ready data, field by field: paths and patterns as strings, tuples as lists, and nested
    dataclasses (the parameter groups) as mappings. Written into every result, so a result names what it measured."""
    return _record(spec)


def write_json(path: Path, data: dict) -> None:
    """Write ``data`` as indented JSON to ``path``, making its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def write_iteration_json(output_dir: Path, run_id: str, iteration: int, result: dict, rank: int) -> Path:
    """Write ``result`` to ``<output_dir>/<run_id>_iter<iteration>.json`` when ``rank`` is 0, and return the path
    (on every rank)."""
    path = output_dir / f"{run_id}_iter{iteration}.json"
    if rank == 0:
        write_json(path, result)
    return path
