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

"""Transplant a weight delta onto a released model, in HF-safetensors space.

For every tensor name of the target, ``out = target + alpha * (donor - anchor)``, computed in float32 and stored in
the target's dtype: the full-weight task vector of arXiv 2610.00767 ("Pre-training interventions, ex post facto"),
whose reference ``merge_task_vector.py`` this tool matches in arithmetic and output layout. The target is the
post-trained release, the anchor the base the donor started from, the donor the continued-pretrained base. The
three are HF directories with a sharded safetensors index; their shard maps may differ, because tensors are fetched
by name. The output keeps the target's shard names and weight map and its non-weight files (config, tokenizer, chat
template, ...), and holds the operation config as composed (every ``base_config`` merged, so the copy runs on its
own) and a JSON report (``task-vector-transplant/1``).

Where the reference copies a tensor the donor or anchor lacks and warns on a shape mismatch, this tool refuses
unless the config lists the tensor under ``tensors.copy_from_target``; likewise a source tensor the target lacks
(``tensors.allow_extra_in_sources``) and a tensor whose relative delta exceeds ``tensors.max_relative_delta``
(``tensors.unbounded_delta``). Every refusal that needs no tensor data is raised before the first write. The
data-dependent ones (a non-finite value, the delta bound) are raised while shards are written: the shards finished
by then stay on disk, no shard is left partly written, and the refused output gets no index, so a rerun refuses its
non-empty directory rather than building on it. A dtype difference between the models (the Nano release keeps
``A_log`` and ``D`` in F32 where the Base has BF16) is reported, never refused.

At alpha 0 the target tensor is written unchanged: the float arithmetic would turn a negative zero in the target
into a positive one, and the output is meant to be the target bit for bit. The finiteness checks run all the same.

Usage:
    python scripts/checkpoint/task_vector_transplant.py --config <operation yaml> [--dry-run]

Nothing else is accepted on the command line: the YAML states the models, the alphas, the output root and naming
template, the tensor rules, the dtype policy, the workers and the provenance, and may name a ``base_config``,
composed as training configs are. The shipped ones are the ``transplant_*.yaml`` files of
``configs/control_pretraining/grafting/replication/``, each composing that directory's ``transplant_common.yaml``.
``--dry-run`` runs every check and prints the plan without writing. One target shard is one task of a process
pool, largest first; each worker holds about one output shard, the largest tensor in the target's dtype, and six
float32 copies of its elements (the two source tensors, bounded as float32, and four float32 temporaries). That
estimate for all workers is refused against the host memory ``available_memory_bytes`` reports, before any write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import multiprocessing
import os
import re
import shutil
import socket
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors import safe_open


# Run as a script, only scripts/checkpoint/ is on sys.path; the repo root makes the shared modules importable.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from scripts.checkpoint.safetensors_shards import (  # noqa: E402
    INDEX_FILE,
    ShardError,
    TensorMeta,
    index_directory,
    save_shard_atomically,
    shard_tensors,
    write_index,
)
from scripts.data.file_digest import file_sha256  # noqa: E402
from scripts.mapping_keys import require_types  # noqa: E402
from scripts.mapping_values import require_absolute_path, require_int, require_number, require_string  # noqa: E402
from scripts.telemetry.code_revision import code_revision  # noqa: E402
from scripts.training.config_compose import load_composed_yaml  # noqa: E402


logger = logging.getLogger(__name__)

REPORT_FORMAT = "task-vector-transplant/1"
CONFIG_COPY_NAME = "task_vector_config.yaml"
REPORT_NAME = "task_vector_report.json"
COMPUTE_DTYPE = "float32"
STORE_DTYPE = "target"
MEMINFO_PATH = "/proc/meminfo"
NUMA_NODES_DIR = "/sys/devices/system/node"
# The two models that are not donors: a donor labelled with one of these names would replace that model in the checks.
ROLES = ("target", "anchor")
# An HF cache snapshot: models--<org>--<name>/snapshots/<commit sha>. The path pins the Hub revision.
HUB_SNAPSHOT = re.compile(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{40})$")
# The keys of a mapping provenance entry for a model, in the order of the snapshot path's repo and revision.
PROVENANCE_KEYS = ("repo", "revision")
NAME = re.compile(r"[A-Za-z0-9._-]+")

SPEC: dict[str, Any] = {
    "target": str,
    "anchor": str,
    "donors": list,
    "alphas": list,
    "output_root": str,
    "output_name": str,
    "tensors": {
        "copy_from_target": list,
        "allow_extra_in_sources": list,
        "max_relative_delta": (int, float),
        "unbounded_delta": list,
    },
    "dtype": {"compute": str, "store": str},
    "compute": {"workers": int, "torch_threads_per_worker": int},
    "provenance": dict,
}
DONOR_SPEC: dict[str, Any] = {"label": str, "path": str}


class TransplantError(ValueError):
    """The configuration, the models or the values refuse the transplant.

    Raised before the first write, it leaves nothing written. Raised while shards are written (a non-finite value,
    the delta bound), it leaves the shards finished by then on disk and no index for the refused output, whose
    non-empty directory a rerun refuses; an output completed before it keeps its index and report.
    """


@dataclass(frozen=True)
class Config:
    """A validated operation config: the composed YAML's values in the types the tool needs.

    ``composed_text`` is the composed mapping as YAML, the file saved beside every output, and ``sha256`` its hash. The
    leaf file at ``path`` may name a ``base_config`` that the saved copy no longer needs, so its own hash is
    ``leaf_sha256``.
    """

    path: Path
    leaf_sha256: str
    composed: dict[str, Any]
    target: Path
    anchor: Path
    donors: dict[str, Path]
    alphas: tuple[float, ...]
    output_root: Path
    output_name: str
    copy_from_target: tuple[str, ...]
    allow_extra_in_sources: tuple[str, ...]
    max_relative_delta: float
    unbounded_delta: tuple[str, ...]
    workers: int
    torch_threads_per_worker: int
    provenance: dict[str, Any]

    @cached_property
    def composed_text(self) -> str:
        return yaml.safe_dump(self.composed, sort_keys=True)

    @cached_property
    def sha256(self) -> str:
        return hashlib.sha256(self.composed_text.encode()).hexdigest()


@dataclass(frozen=True)
class Model:
    """An indexed HF model directory: its tensors by name, its index metadata and the Hub identity its path encodes."""

    path: Path
    tensors: dict[str, TensorMeta]
    metadata: dict[str, Any]

    @cached_property
    def realpath(self) -> Path:
        return self.path.resolve()

    @cached_property
    def hub(self) -> tuple[str | None, str | None]:
        """The Hub repository and revision of the model's HF cache snapshot path, (None, None) for any other path."""
        return hub_identity(self.realpath)

    @cached_property
    def by_shard(self) -> dict[str, dict[str, TensorMeta]]:
        """The tensors each shard holds, by shard file name and then tensor name, both sorted."""
        grouped: dict[str, dict[str, TensorMeta]] = {}
        for name in sorted(self.tensors):
            grouped.setdefault(self.tensors[name].shard, {})[name] = self.tensors[name]
        return dict(sorted(grouped.items()))

    @property
    def shards(self) -> list[str]:
        """The shard file names, sorted."""
        return list(self.by_shard)

    def shard_bytes(self, shard: str) -> int:
        """The payload bytes of the tensors ``shard`` holds."""
        return sum(meta.nbytes for meta in self.by_shard[shard].values())

    def describe(self) -> dict[str, Any]:
        """The report's description of the model."""
        hub_repo, hub_revision = self.hub
        return {
            "path": str(self.path),
            "realpath": str(self.realpath),
            "hub_repo": hub_repo,
            "hub_revision": hub_revision,
            "shards": len(self.shards),
            "tensors": len(self.tensors),
        }


@dataclass(frozen=True)
class TensorPlan:
    """What happens to each target tensor for one donor: copied, with the reasons, or else merged; what is exempt."""

    copy_reasons: dict[str, list[str]]
    unbounded: frozenset[str]
    extra_in_sources: dict[str, list[str]]
    dtype_differs: list[str]


@dataclass(frozen=True)
class Output:
    """One output directory: a donor (its label and its model) at an alpha, with the tensor plan that donor gets."""

    donor: str
    donor_model: Model
    alpha: float
    directory: Path
    plan: TensorPlan


@dataclass(frozen=True)
class ShardTask:
    """One target shard of one output, as a worker process receives it.

    ``target_meta`` holds the shard's tensors in name order, which is the order they are written in; ``donor_meta`` and
    ``anchor_meta`` what the sources hold of those names; ``copy`` the names taken from the target unmerged.
    """

    target_dir: Path
    donor_dir: Path
    anchor_dir: Path
    output_dir: Path
    shard: str
    target_meta: dict[str, TensorMeta]
    donor_meta: dict[str, TensorMeta]
    anchor_meta: dict[str, TensorMeta]
    copy: frozenset[str]
    alpha: float
    max_relative_delta: float
    unbounded: frozenset[str]


@dataclass(frozen=True)
class ShardResult:
    """A written and verified shard: one report row per tensor, and the time it took."""

    rows: list[dict[str, Any]]
    seconds: float


def _model_directory(key: str, value: str) -> Path:
    try:
        path = Path(require_absolute_path(value, key, error=TransplantError))
    except TransplantError as error:
        raise TransplantError(
            f"{error}; a Hub id is resolved outside the tool (HF_HOME=... hf download <repo> --revision <sha>, "
            f"then name the snapshot directory)"
        ) from error
    if not path.is_dir():
        raise TransplantError(f"{key}: {value} is not a directory")
    return path


def _patterns(key: str, values: list[Any]) -> tuple[str, ...]:
    for value in values:
        if not isinstance(value, str):
            raise TransplantError(f"{key}: every entry must be a regex string, got {value!r}")
        try:
            re.compile(value)
        except re.error as error:
            raise TransplantError(f"{key}: {value!r} is not a regex: {error}") from error
    return tuple(values)


def _alphas(values: list[Any]) -> tuple[float, ...]:
    if not values:
        raise TransplantError("alphas: must hold at least one value")
    alphas = [
        require_number(value, f"alphas[{index}]", -math.inf, inclusive=True, error=TransplantError)
        for index, value in enumerate(values)
    ]
    if len(set(alphas)) != len(alphas):
        raise TransplantError(f"alphas: duplicate values in {values}")
    return tuple(alphas)


def _donors(values: list[Any]) -> dict[str, Path]:
    if not values:
        raise TransplantError("donors: must hold at least one entry")
    donors: dict[str, Path] = {}
    for index, entry in enumerate(values):
        where = f"donors[{index}]"
        donor = require_types(entry, where, DONOR_SPEC, error=TransplantError)
        label = donor["label"]
        if label in ROLES:
            raise TransplantError(f"{where}.label: {label!r} names a model role of the transplant, not a donor")
        if not NAME.fullmatch(label):
            raise TransplantError(f"{where}.label: {label!r} may only hold letters, digits, '.', '_' and '-'")
        if label in donors:
            raise TransplantError(f"{where}.label: {label!r} is used twice")
        donors[label] = _model_directory(f"{where}.path", donor["path"])
    return donors


def load_config(path: Path) -> Config:
    """Read the operation YAML at ``path`` (with its ``base_config`` chain) and validate every value.

    Reads only the config files and stats the model directories; raises ``TransplantError`` on any problem.
    """
    try:
        loaded = load_composed_yaml(path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise TransplantError(f"{path}: cannot be read as a config: {error}") from error
    composed = require_types(loaded, "config", SPEC, error=TransplantError)
    tensors, dtype, compute = composed["tensors"], composed["dtype"], composed["compute"]
    if dtype["compute"] != COMPUTE_DTYPE or dtype["store"] != STORE_DTYPE:
        raise TransplantError(
            f"dtype: compute must be {COMPUTE_DTYPE!r} and store {STORE_DTYPE!r}, the one policy this tool implements "
            f"(float32 arithmetic, each tensor stored in the target's dtype); got {dtype}"
        )
    require_absolute_path(composed["output_root"], "output_root", error=TransplantError)
    require_string(composed["output_name"], "output_name", error=TransplantError)
    bound = require_number(
        tensors["max_relative_delta"], "tensors.max_relative_delta", 0, inclusive=False, error=TransplantError
    )
    for key in ("workers", "torch_threads_per_worker"):
        require_int(compute[key], f"compute.{key}", 1, error=TransplantError)
    return Config(
        path=path,
        leaf_sha256=file_sha256(path),
        composed=composed,
        target=_model_directory("target", composed["target"]),
        anchor=_model_directory("anchor", composed["anchor"]),
        donors=_donors(composed["donors"]),
        alphas=_alphas(composed["alphas"]),
        output_root=Path(composed["output_root"]),
        output_name=composed["output_name"],
        copy_from_target=_patterns("tensors.copy_from_target", tensors["copy_from_target"]),
        allow_extra_in_sources=_patterns("tensors.allow_extra_in_sources", tensors["allow_extra_in_sources"]),
        max_relative_delta=float(bound),
        unbounded_delta=_patterns("tensors.unbounded_delta", tensors["unbounded_delta"]),
        workers=compute["workers"],
        torch_threads_per_worker=compute["torch_threads_per_worker"],
        provenance=composed["provenance"],
    )


def hub_identity(realpath: Path) -> tuple[str | None, str | None]:
    """The Hub repository and revision an HF cache snapshot path encodes, or (None, None) for any other directory."""
    match = HUB_SNAPSHOT.search(str(realpath))
    if match is None:
        return None, None
    org, name, revision = match.groups()
    return f"{org}/{name}", revision


def index_model(path: Path) -> Model:
    """Index the HF model directory at ``path`` from its safetensors index and shard headers."""
    return Model(path, *index_directory(path))


def check_provenance(config: Config, models: dict[str, Model]) -> None:
    """Refuse a provenance ``repo`` or ``revision`` stated for a model that its snapshot path does not confirm.

    ``models`` maps ``target``, ``anchor`` and each donor label to its model. A mapping entry of one of them states
    ``repo`` and ``revision`` only, so a misspelt key is refused rather than copied into the report unchecked. Any
    other provenance entry (a string, or a name that is no model's) is free.
    """
    for role, model in models.items():
        entry = config.provenance.get(role)
        if not isinstance(entry, dict):
            continue
        unknown = sorted(str(key) for key in entry if key not in PROVENANCE_KEYS)
        if unknown:
            raise TransplantError(
                f"provenance.{role}: unknown keys {unknown}, a mapping states {list(PROVENANCE_KEYS)} only "
                f"(a note belongs in a string entry)"
            )
        for key, parsed in zip(PROVENANCE_KEYS, model.hub, strict=True):
            if key not in entry:
                continue
            if parsed is None:
                raise TransplantError(
                    f"provenance.{role}.{key}: {entry[key]!r} cannot be confirmed, {model.realpath} is not an HF "
                    f"cache snapshot (models--<org>--<name>/snapshots/<sha>)"
                )
            if entry[key] != parsed:
                raise TransplantError(f"provenance.{role}.{key}: {entry[key]!r} disagrees with the path's {parsed!r}")


def _matching(key: str, patterns: tuple[str, ...], names: list[str], must_match: bool) -> set[str]:
    """The names any pattern fullmatches; with ``must_match``, a pattern matching none of ``names`` is a refusal."""
    matched: set[str] = set()
    for pattern in patterns:
        regex = re.compile(pattern)
        hits = {name for name in names if regex.fullmatch(name)}
        if must_match and not hits:
            raise TransplantError(f"{key}: {pattern!r} matches no tensor")
        matched |= hits
    return matched


def plan_tensors(target: Model, donor: Model, anchor: Model, config: Config) -> TensorPlan:
    """Decide merge or copy for every target tensor and raise every data-free tensor refusal.

    A target tensor missing from the donor or anchor, or held there in another shape, is refused unless
    ``tensors.copy_from_target`` lists it, in which case it is copied and the finding is its reason. A donor or anchor
    tensor the target lacks is refused unless ``tensors.allow_extra_in_sources`` lists it.
    """
    names = sorted(target.tensors)
    listed = _matching("tensors.copy_from_target", config.copy_from_target, names, must_match=True)
    unbounded = _matching("tensors.unbounded_delta", config.unbounded_delta, names, must_match=True)
    sources = {"donor": donor, "anchor": anchor}
    extra = {role: sorted(set(source.tensors) - set(target.tensors)) for role, source in sources.items()}
    # A pattern that matches none of this donor's extras is checked against every donor's, in plan_outputs.
    allowed = _matching(
        "tensors.allow_extra_in_sources",
        config.allow_extra_in_sources,
        sorted(set(extra["donor"]) | set(extra["anchor"])),
        must_match=False,
    )
    refused_extra = {role: [n for n in found if n not in allowed] for role, found in extra.items()}
    if any(refused_extra.values()):
        raise TransplantError(
            f"tensors the target lacks (list them under tensors.allow_extra_in_sources to ignore them): "
            f"donor {refused_extra['donor']}, anchor {refused_extra['anchor']}"
        )
    copy_reasons: dict[str, list[str]] = {}
    refusals: list[str] = []
    dtype_differs: list[str] = []
    for name in names:
        meta = target.tensors[name]
        issues: list[str] = []
        for role, source in sources.items():
            if name not in source.tensors:
                issues.append(f"missing_in_{role}")
            elif source.tensors[name].shape != meta.shape:
                issues.append(
                    f"shape_mismatch_{role}: {list(source.tensors[name].shape)} != target {list(meta.shape)}"
                )
        if name in listed:
            copy_reasons[name] = ["listed", *issues]
        elif issues:
            refusals.append(f"{name}: {'; '.join(issues)}")
        elif donor.tensors[name].dtype != meta.dtype or anchor.tensors[name].dtype != meta.dtype:
            dtype_differs.append(name)
    if refusals:
        raise TransplantError(
            f"{len(refusals)} target tensors cannot be merged (list them under tensors.copy_from_target to copy them "
            f"from the target instead):\n  " + "\n  ".join(refusals)
        )
    return TensorPlan(
        copy_reasons=copy_reasons,
        unbounded=frozenset(unbounded),
        extra_in_sources=extra,
        dtype_differs=dtype_differs,
    )


def _output_name(template: str, donor: str, alpha: float) -> str:
    try:
        name = template.format(donor=donor, alpha=alpha)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as error:
        raise TransplantError(f"output_name: {template!r} may only use {{donor}} and {{alpha}}: {error!r}") from error
    if not NAME.fullmatch(name) or name in (".", ".."):
        raise TransplantError(f"output_name: {template!r} gives {name!r}, which is not a plain directory name")
    return name


def _check_output_root(output_root: Path, inputs: dict[str, Model]) -> None:
    """Refuse an output root that is, contains or lies inside one of the models."""
    resolved = output_root.resolve()
    for role, model in inputs.items():
        if resolved.is_relative_to(model.realpath) or model.realpath.is_relative_to(resolved):
            raise TransplantError(f"output_root {output_root} and the {role} {model.realpath} contain one another")


def _models_by_role(target: Model, anchor: Model, donors: dict[str, Model]) -> dict[str, Model]:
    """The models of a run by the name the checks and the provenance give each: its role, or a donor's label."""
    return {**dict(zip(ROLES, (target, anchor), strict=True)), **donors}


def _check_output_directory(directory: Path) -> None:
    if directory.exists():
        if not directory.is_dir():
            raise TransplantError(f"output {directory} exists and is not a directory")
        if any(directory.iterdir()):
            raise TransplantError(f"output {directory} is not empty; remove it or name another output_root")


def plan_outputs(config: Config, target: Model, anchor: Model, donors: dict[str, Model]) -> list[Output]:
    """Every output of the config, with its tensor plan, after every data-free refusal about outputs and tensors."""
    _check_output_root(config.output_root, _models_by_role(target, anchor, donors))
    plans = {label: plan_tensors(target, donor, anchor, config) for label, donor in donors.items()}
    # One config serves every donor, so an allow_extra_in_sources pattern that only some donors have extras for (the MTP
    # head, say) is checked against the extras of all of them and the anchor together.
    extras = sorted({name for plan in plans.values() for names in plan.extra_in_sources.values() for name in names})
    _matching("tensors.allow_extra_in_sources", config.allow_extra_in_sources, extras, must_match=True)
    outputs: list[Output] = []
    seen: dict[str, tuple[str, float]] = {}
    for label in donors:
        for alpha in config.alphas:
            name = _output_name(config.output_name, label, alpha)
            if name in seen:
                raise TransplantError(
                    f"output_name: {config.output_name!r} gives {name!r} for both {seen[name]} and {(label, alpha)}"
                )
            seen[name] = (label, alpha)
            directory = config.output_root / name
            _check_output_directory(directory)
            outputs.append(
                Output(donor=label, donor_model=donors[label], alpha=alpha, directory=directory, plan=plans[label])
            )
    return outputs


def memory_estimate_bytes(target: Model, workers: int) -> int:
    """Host memory the run holds at once.

    Per worker: one output shard, the target tensor, two source tensors and four float32 temporaries, each sized by
    the largest tensor, the sources bounded as float32.
    """
    largest_shard = max(target.shard_bytes(shard) for shard in target.shards)
    largest_tensor = max(meta.nbytes for meta in target.tensors.values())
    largest_numel = max(meta.numel for meta in target.tensors.values())
    per_worker = largest_shard + largest_tensor + (2 + 4) * 4 * largest_numel
    return workers * per_worker


def _cpuless_free_bytes() -> int:
    """The free bytes of the NUMA nodes under ``NUMA_NODES_DIR`` whose ``cpulist`` is empty, from their ``meminfo``."""
    free = 0
    for node in sorted(Path(NUMA_NODES_DIR).glob("node[0-9]*")):
        if (node / "cpulist").read_text().strip():
            continue
        for line in (node / "meminfo").read_text().splitlines():
            if " MemFree:" in line:
                free += int(line.split()[3]) * 1024
    return free


def available_memory_bytes() -> int:
    """``MemAvailable`` of ``MEMINFO_PATH`` less the free memory of the CPU-less NUMA nodes, in bytes.

    The nodes are read by ``_cpuless_free_bytes``. Raises ``TransplantError`` when the file has no ``MemAvailable``.
    """
    # A GH200 node lists each GPU's memory as a CPU-less NUMA node, and MemAvailable counts it as host memory.
    with open(MEMINFO_PATH) as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 - _cpuless_free_bytes()
    raise TransplantError(f"{MEMINFO_PATH} has no MemAvailable line")


def _init_worker(torch_threads: int) -> None:
    torch.set_num_threads(torch_threads)


def _finite(tensor: torch.Tensor, what: str) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise TransplantError(f"{what} holds a non-finite value")


def _squared_norm(tensor: torch.Tensor) -> float:
    """The squared Euclidean norm of ``tensor``, summed in float64."""
    flat = tensor.to(torch.float64).flatten()
    return float(torch.dot(flat, flat))


def _checked_squared_norm(tensor: torch.Tensor, what: str) -> float:
    """``_squared_norm`` of ``tensor``, refusing it (naming ``what``) when it holds a non-finite value.

    The float64 sum of squares of finite values cannot overflow, so only a non-finite value makes the norm not finite,
    and only then is the tensor scanned.
    """
    squared = _squared_norm(tensor)
    if not math.isfinite(squared):
        _finite(tensor, what)
    return squared


def merge_tensor(
    target: torch.Tensor, donor: torch.Tensor, anchor: torch.Tensor, alpha: float
) -> tuple[torch.Tensor, float, float, float]:
    """``(target + alpha * (donor - anchor))`` in float32, cast to the target's dtype, with its norms in float64.

    Returns the merged tensor, the squared norm of the change ``alpha * (donor - anchor)`` in float32 (taken before
    the cast to the target's dtype, so it can differ from the change the merged tensor holds), the squared norm of the
    target and the largest absolute entry of that change. Refuses a non-finite value in any input or in
    ``donor - anchor`` before alpha is applied, so alpha 0 cannot mask one. At alpha 0 the target is returned as is
    (see the module docstring).
    """
    diff = donor.to(torch.float32) - anchor.to(torch.float32)
    target_sq = _checked_squared_norm(target, "the target tensor")
    diff_sq = _squared_norm(diff)
    if not math.isfinite(diff_sq):
        # A value that is not finite in a source or in the delta (an overflowing float32 difference included) makes
        # the delta's norm not finite: only then are the tensors scanned, to name the one that holds it.
        _finite(donor, "the donor tensor")
        _finite(anchor, "the anchor tensor")
        _finite(diff, "the delta donor - anchor")
    delta_sq = alpha * alpha * diff_sq
    max_abs_delta = abs(alpha) * float(diff.abs().max()) if diff.numel() else 0.0
    if alpha == 0.0:
        return target, delta_sq, target_sq, max_abs_delta
    merged = (target.to(torch.float32) + alpha * diff).to(target.dtype)
    return merged, delta_sq, target_sq, max_abs_delta


def _relative(delta_sq: float, target_sq: float) -> float | None:
    return math.sqrt(delta_sq / target_sq) if target_sq > 0 else None


def verify_output_shard(path: Path, expected: dict[str, TensorMeta]) -> None:
    """Refuse a written shard whose header names, dtypes or shapes differ from the target's.

    The shard's size against its header is checked by ``save_shard_atomically`` before the shard is published.
    """
    held = shard_tensors(path.parent, path.name)
    if set(held) != set(expected):
        raise TransplantError(f"{path}: holds {sorted(held)} where the target shard holds {sorted(expected)}")
    for name, meta in expected.items():
        if held[name].dtype != meta.dtype or held[name].shape != meta.shape:
            raise TransplantError(
                f"{path}: {name} written as {held[name].dtype} {list(held[name].shape)}, the target has "
                f"{meta.dtype} {list(meta.shape)}"
            )


def process_shard(task: ShardTask) -> ShardResult:
    """Write one output shard: the target shard's tensors, merged with the sources' same-named tensors or copied.

    Runs in a worker process. The shard is written atomically and verified against the target's header before the
    result is returned; a refusal leaves no partial file.
    """
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    out: dict[str, torch.Tensor] = {}
    with ExitStack() as stack:
        target_file = stack.enter_context(safe_open(str(task.target_dir / task.shard), framework="pt"))
        handles: dict[tuple[str, str], Any] = {}

        def source(role: str, directory: Path, meta: dict[str, TensorMeta], name: str) -> torch.Tensor:
            key = (role, meta[name].shard)
            if key not in handles:
                handles[key] = stack.enter_context(safe_open(str(directory / meta[name].shard), framework="pt"))
            return handles[key].get_tensor(name)

        for name, meta in task.target_meta.items():
            tensor = target_file.get_tensor(name)
            row: dict[str, Any] = {
                "name": name,
                "shard": task.shard,
                "shape": list(meta.shape),
                "target_dtype": meta.dtype,
                "donor_dtype": task.donor_meta[name].dtype if name in task.donor_meta else None,
                "anchor_dtype": task.anchor_meta[name].dtype if name in task.anchor_meta else None,
                "action": "copy" if name in task.copy else "merge",
            }
            try:
                if name in task.copy:
                    delta_sq, target_sq, max_abs_delta = 0.0, _checked_squared_norm(tensor, "the target tensor"), 0.0
                    out[name] = tensor
                else:
                    donor = source("donor", task.donor_dir, task.donor_meta, name)
                    anchor = source("anchor", task.anchor_dir, task.anchor_meta, name)
                    out[name], delta_sq, target_sq, max_abs_delta = merge_tensor(tensor, donor, anchor, task.alpha)
            except TransplantError as error:
                raise TransplantError(f"{name} ({task.shard}): {error}") from error
            relative = _relative(delta_sq, target_sq)
            over_bound = delta_sq > 0 if relative is None else relative > task.max_relative_delta
            if over_bound and name not in task.unbounded:
                shown = "undefined, the target norm is zero" if relative is None else f"{relative:.4g}"
                raise TransplantError(
                    f"{name} ({task.shard}): relative delta {shown} exceeds tensors.max_relative_delta "
                    f"{task.max_relative_delta}; list it under tensors.unbounded_delta to allow it"
                )
            row.update(
                delta_sq=delta_sq,
                target_sq=target_sq,
                delta_norm=math.sqrt(delta_sq),
                target_norm=math.sqrt(target_sq),
                relative=relative,
                max_abs_delta=max_abs_delta,
            )
            rows.append(row)
    path = task.output_dir / task.shard
    save_shard_atomically(out, path)
    del out
    verify_output_shard(path, task.target_meta)
    return ShardResult(rows=rows, seconds=time.monotonic() - started)


def copy_non_weight_files(target_dir: Path, output_dir: Path, shards: list[str]) -> dict[str, Any]:
    """Copy the target's top-level regular files except its shards, its index and a transplant's own config and
    report (a target that is itself a transplant output carries them); symlinks are dereferenced, directories skipped.

    Returns the report's ``files`` entry: the names copied and the names skipped with the reason.
    """
    skip = {name: "shard" for name in shards}
    skip[INDEX_FILE] = "index"
    skip[CONFIG_COPY_NAME] = "written by this run"
    skip[REPORT_NAME] = "written by this run"
    copied: list[str] = []
    skipped: dict[str, str] = {}
    for entry in sorted(target_dir.iterdir(), key=lambda p: p.name):
        if entry.name in skip:
            skipped[entry.name] = skip[entry.name]
        elif entry.is_dir():
            skipped[entry.name] = "directory"
        elif entry.is_file():
            shutil.copyfile(entry, output_dir / entry.name)
            copied.append(entry.name)
        else:
            skipped[entry.name] = "not a regular file"
    return {"copied": copied, "skipped": skipped}


def _parameters(target: Model) -> int:
    return sum(meta.numel for meta in target.tensors.values())


def build_report(
    config: Config,
    target: Model,
    anchor: Model,
    output: Output,
    rows: list[dict[str, Any]],
    files: dict[str, Any],
    run: dict[str, Any],
) -> dict[str, Any]:
    """The report of one output: models, config, provenance, run, totals, the plan's findings and every tensor."""
    rows = sorted(rows, key=lambda row: row["name"])
    delta_sq = sum(row["delta_sq"] for row in rows)
    target_sq = sum(row["target_sq"] for row in rows)
    bounded = [row for row in rows if row["relative"] is not None]
    worst = max(bounded, key=lambda row: row["relative"]) if bounded else None
    copied_by_reason = Counter(reason for reasons in output.plan.copy_reasons.values() for reason in reasons)
    return {
        "format": REPORT_FORMAT,
        "models": {
            "target": target.describe(),
            "anchor": anchor.describe(),
            "donor": {"label": output.donor, **output.donor_model.describe()},
        },
        "alpha": output.alpha,
        "output": str(output.directory),
        "config": {
            "path": str(config.path),
            "sha256": config.sha256,
            "leaf_sha256": config.leaf_sha256,
            "composed": config.composed,
        },
        "provenance": config.provenance,
        "code_revision": code_revision(_REPO_ROOT),
        "run": run,
        "totals": {
            "tensors": len(rows),
            "parameters": _parameters(target),
            "merged": len(rows) - len(output.plan.copy_reasons),
            "copied": dict(copied_by_reason),
            "dtype_differs": len(output.plan.dtype_differs),
            "delta_sq": delta_sq,
            "target_sq": target_sq,
            "relative_delta_norm": _relative(delta_sq, target_sq),
            "max_relative": None if worst is None else {"tensor": worst["name"], "relative": worst["relative"]},
        },
        "copied_from_target": output.plan.copy_reasons,
        "extra_in_sources": output.plan.extra_in_sources,
        "dtype_differs": output.plan.dtype_differs,
        "files": files,
        "tensors": [{k: v for k, v in row.items() if k not in ("delta_sq", "target_sq")} for row in rows],
    }


def _shard_tasks(config: Config, target: Model, anchor: Model, output: Output) -> list[ShardTask]:
    donor = output.donor_model
    return [
        ShardTask(
            target_dir=target.path,
            donor_dir=donor.path,
            anchor_dir=anchor.path,
            output_dir=output.directory,
            shard=shard,
            target_meta=held,
            donor_meta={name: donor.tensors[name] for name in held if name in donor.tensors},
            anchor_meta={name: anchor.tensors[name] for name in held if name in anchor.tensors},
            copy=frozenset(name for name in held if name in output.plan.copy_reasons),
            alpha=output.alpha,
            max_relative_delta=config.max_relative_delta,
            unbounded=output.plan.unbounded,
        )
        for shard, held in target.by_shard.items()
    ]


def _finish_output(
    config: Config,
    target: Model,
    anchor: Model,
    output: Output,
    results: dict[str, ShardResult],
    run: dict[str, Any],
    started: float,
) -> None:
    files = copy_non_weight_files(target.path, output.directory, target.shards)
    (output.directory / CONFIG_COPY_NAME).write_text(config.composed_text)
    rows = [row for result in results.values() for row in result.rows]
    seconds = time.monotonic() - started
    run = {
        **run,
        "finished": datetime.now(timezone.utc).isoformat(),
        "seconds": seconds,
        "shard_seconds": {shard: result.seconds for shard, result in sorted(results.items())},
    }
    report = build_report(config, target, anchor, output, rows, files, run)
    (output.directory / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n")
    # The index goes last: a directory that has one holds a finished output, with its config and report beside it.
    write_index(output.directory, target.tensors, target.metadata)
    totals = report["totals"]
    print(
        f"WROTE {output.directory}: {totals['merged']:,} merged, {len(output.plan.copy_reasons):,} copied, "
        f"relative_delta_norm {totals['relative_delta_norm']}, {seconds:.0f} s"
    )


def run_outputs(config: Config, target: Model, anchor: Model, outputs: list[Output]) -> None:
    """Write every output: one process-pool task per target shard, largest first, then each output's files, config
    copy, report and, last, its index once all its shards are in.

    The first worker exception cancels the pending tasks and is re-raised; the running ones finish their shard
    (written whole or not at all), no index is written for the failed output, and a rerun refuses the directory.
    """
    started = time.monotonic()
    run_start = {
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "started": datetime.now(timezone.utc).isoformat(),
        "workers": config.workers,
        "torch_threads_per_worker": config.torch_threads_per_worker,
    }
    tasks: list[tuple[Output, ShardTask]] = []
    for output in outputs:
        output.directory.mkdir(parents=True, exist_ok=True)
        tasks.extend((output, task) for task in _shard_tasks(config, target, anchor, output))
    tasks.sort(key=lambda pair: -target.shard_bytes(pair[1].shard))
    results: dict[Path, dict[str, ShardResult]] = {output.directory: {} for output in outputs}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=config.workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(config.torch_threads_per_worker,),
    ) as pool:
        futures = {pool.submit(process_shard, task): (output, task) for output, task in tasks}
        try:
            for future in as_completed(futures):
                output, task = futures[future]
                result = future.result()
                results[output.directory][task.shard] = result
                logger.info(
                    "%s: %s done in %.0f s (%d/%d shards)",
                    output.directory.name,
                    task.shard,
                    result.seconds,
                    len(results[output.directory]),
                    len(target.shards),
                )
                if len(results[output.directory]) == len(target.shards):
                    _finish_output(config, target, anchor, output, results[output.directory], run_start, started)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="the operation YAML (see the module docstring)")
    parser.add_argument("--dry-run", action="store_true", help="run every check and print the plan; write nothing")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Validate the config and the models, plan every output, and write them unless ``--dry-run``.

    Raises ``TransplantError`` (or ``ShardError`` from the index reader) on a refusal; the ``__main__`` block turns
    that into a ``REFUSED`` line and exit status 1.
    """
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    logger.info("config %s (sha256 %s)", config.path, config.sha256)
    target = index_model(config.target)
    if not (config.target / "config.json").is_file():
        raise TransplantError(f"target: {config.target} has no config.json")
    anchor = index_model(config.anchor)
    donors = {label: index_model(path) for label, path in config.donors.items()}
    check_provenance(config, _models_by_role(target, anchor, donors))
    outputs = plan_outputs(config, target, anchor, donors)
    estimate, available = memory_estimate_bytes(target, config.workers), available_memory_bytes()
    print(
        f"target {target.path}: {len(target.tensors)} tensors in {len(target.shards)} shards, {_parameters(target):,} parameters"
    )
    for output in outputs:
        plan = output.plan
        print(
            f"PLAN {output.directory}: donor {output.donor} alpha {output.alpha}: "
            f"{len(target.tensors) - len(plan.copy_reasons):,} merges, {len(plan.copy_reasons):,} copies, "
            f"{len(plan.dtype_differs):,} dtype differences, "
            f"{sum(len(v) for v in plan.extra_in_sources.values()):,} extra tensors in the sources"
        )
    print(
        f"memory estimate {estimate / 2**30:.1f} GiB for {config.workers} workers, host memory available "
        f"{available / 2**30:.1f} GiB"
    )
    if estimate > available:
        raise TransplantError(
            f"compute.workers {config.workers} needs an estimated {estimate / 2**30:.1f} GiB, the host has "
            f"{available / 2**30:.1f} GiB available; lower the workers"
        )
    if args.dry_run:
        print("DRY RUN: nothing written")
        return 0
    run_outputs(config, target, anchor, outputs)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (TransplantError, ShardError) as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        raise SystemExit(1)
