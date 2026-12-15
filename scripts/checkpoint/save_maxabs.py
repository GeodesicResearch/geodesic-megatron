# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The largest absolute value of each model tensor of a torch_dist save, judged against an earlier save's table.

The spec (YAML) holds ``factor``, ``floor`` and ``tensor_prefixes``. The tool tables each tensor whose key starts with
one of the prefixes. A tensor fails when its value is over ``factor`` times the reference table's value for that
tensor, or when the value is not a number. A reference value below ``floor`` counts as ``floor``. A tensor that the
reference lacks fails too, because two saves of one run hold the same tensors. The first save of a run from random
weights has no earlier save, so ``--reference none`` tables it and passes it without a comparison.

The tool writes the save's table (JSON), then its verdict line. The line starts with the outcome
(``scripts/telemetry/gate_outcome.py``): PASS, FAIL, or NOT EVALUATED when the save or the reference cannot be read.
The tool writes the verdict under a temporary name and then renames it, so a reader that finds the file finds the
whole line. The exit status is the outcome's: 0, 1 or 2. A spec that cannot be used ends with status 2 and writes no
verdict.

``scripts/training/save_check.py`` runs this tool for each save of a guarded stage. That module passes ``none`` as the
reference of a first save from random weights. It also reads the first words of each verdict line.
``tests/unit_tests/test_save_maxabs.py`` checks that the two modules hold the same values.

USAGE
    python scripts/checkpoint/save_maxabs.py --spec <spec.yaml> --save <iter_dir> --reference <table.json | none> \
        --table <out table.json> --verdict <out verdict>
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import pickle
import sys
from pathlib import Path

import torch
import yaml
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata


REPO_ROOT = Path(__file__).resolve().parents[2]
# Run as a script, only scripts/checkpoint/ is on sys.path; the repo root makes the shared modules importable.
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from scripts.mapping_keys import require_keys  # noqa: E402
from scripts.mapping_values import require_number, require_string  # noqa: E402
from scripts.telemetry.gate_outcome import (  # noqa: E402
    FAIL,
    NOT_EVALUATED,
    PASS,
    SPEC_ERRORS,
    exit_status,
    unusable_spec_status,
)

from pipeline.checkpoint_tracker import iteration_number  # noqa: E402


logger = logging.getLogger(__name__)

SPEC_KEYS = frozenset({"factor", "floor", "tensor_prefixes"})
# The reference that reads as "no earlier save"; scripts/training/save_check.py passes it.
NO_REFERENCE = "none"
# What reading a save or a reference table raises when it cannot be read: a missing or unreadable file, metadata or
# JSON that does not parse, a key the table lacks, a chunk stored with a transform, and a chunk torch cannot load.
READ_ERRORS = (OSError, ValueError, KeyError, RuntimeError, pickle.UnpicklingError)


def load_spec(path: Path) -> dict:
    """The spec's three settings. Raises ValueError on a missing or unknown key, a factor that is not a finite number
    above 1, a floor that is not a finite number above 0, or prefixes that are not a non-empty list of non-empty
    strings."""
    raw = require_keys(yaml.safe_load(Path(path).read_text()), str(path), SPEC_KEYS)
    prefixes = raw["tensor_prefixes"]
    if not isinstance(prefixes, list) or not prefixes:
        raise ValueError(f"{path}: tensor_prefixes must be a non-empty list, not {prefixes!r}")
    return {
        "factor": require_number(raw["factor"], f"{path}: factor", 1.0, inclusive=False),
        "floor": require_number(raw["floor"], f"{path}: floor", 0.0, inclusive=False),
        "tensor_prefixes": tuple(
            require_string(prefix, f"{path}: tensor_prefixes[{index}]") for index, prefix in enumerate(prefixes)
        ),
    }


def tensor_maxabs(save: Path, prefixes: tuple[str, ...]) -> dict[str, float]:
    """The largest absolute value of each tensor of ``save`` whose key starts with one of ``prefixes``.

    A torch_dist save is a PyTorch DCP folder. Its metadata names each tensor's chunks and where each chunk is stored:
    a ``torch.save`` blob at an offset of a ``.distcp`` file. Each chunk is read on its own, on the CPU, with no
    process group, and a tensor's value is the largest over its chunks. A NaN in any chunk makes the value NaN.

    Raises:
        ValueError: the save holds no such tensor, or a chunk is stored with a transform (compression, say), so its
            bytes are not a ``torch.save`` blob.
    """
    metadata = FileSystemReader(str(save)).read_metadata()
    largest: dict[str, float] = {}
    for key, entry in metadata.state_dict_metadata.items():
        if not isinstance(entry, TensorStorageMetadata) or not key.startswith(prefixes):
            continue
        value = 0.0
        for chunk in entry.chunks:
            info = metadata.storage_data[MetadataIndex(key, chunk.offsets)]
            if getattr(info, "transform_descriptors", None):
                raise ValueError(f"{key}: a chunk is stored with transforms {info.transform_descriptors}")
            with open(Path(save) / info.relative_path, "rb") as stream:
                stream.seek(info.offset)
                blob = stream.read(info.length)
            tensor = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
            if tensor.numel():
                value = max(value, float(tensor.abs().max().float()), key=lambda v: (math.isnan(v), v))
        largest[key] = value
    if not largest:
        raise ValueError(f"{save} holds no tensor whose key starts with {list(prefixes)}")
    return largest


def judge(largest: dict[str, float], reference: dict[str, float], factor: float, floor: float) -> tuple[list, list]:
    """The tensors the reference lacks, and those whose value is over ``factor`` times the reference's (floored at
    ``floor``) or not a number, largest first."""
    missing = sorted(name for name in largest if name not in reference)
    over = sorted(
        (name for name in largest if name in reference and not largest[name] <= factor * max(reference[name], floor)),
        key=lambda name: -largest[name] if not math.isnan(largest[name]) else -math.inf,
    )
    return missing, over


def verdict(iteration: int, largest: dict[str, float], reference_path: str, spec: dict) -> tuple[str, str]:
    """(PASS or FAIL, the verdict line) of the table of the save at ``iteration`` against the table at
    ``reference_path``, or against none."""
    if reference_path == NO_REFERENCE:
        return PASS, f"PASS iteration {iteration} against no reference: {len(largest)} tensors tabled"
    reference = json.loads(Path(reference_path).read_text())
    missing, over = judge(largest, reference["tensors"], spec["factor"], spec["floor"])
    against = f"the save of iteration {reference['iteration']} ({reference_path})"
    if missing or over:
        shown = ", ".join(f"{n} {largest[n]:.4g} vs {reference['tensors'][n]:.4g}" for n in over[:5])
        return FAIL, (
            f"FAIL iteration {iteration} against {against}: {len(over)} of {len(largest)} tensors over "
            f"{spec['factor']:g} times the reference (floor {spec['floor']:g}): {shown or 'none'}; "
            f"{len(missing)} not in the reference: {', '.join(missing[:5]) or 'none'}"
        )
    worst = max(largest, key=lambda n: largest[n] / max(reference["tensors"][n], spec["floor"]))
    ratio = largest[worst] / max(reference["tensors"][worst], spec["floor"])
    return PASS, (
        f"PASS iteration {iteration} against {against}: {len(largest)} tensors within {spec['factor']:g} times; "
        f"the largest ratio is {ratio:.3g} ({worst})"
    )


def judge_save(save: Path, reference_path: str, spec: dict, table_path: Path) -> tuple[str, str]:
    """Table ``save`` into ``table_path`` and judge it: (outcome, the verdict line). A save or a reference that
    cannot be read is NOT EVALUATED, and the line names the error."""
    try:
        iteration = iteration_number(save)
        largest = tensor_maxabs(save, spec["tensor_prefixes"])
        table = {"save": str(save), "iteration": iteration, "spec": spec, "tensors": largest}
        table_path.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
        return verdict(iteration, largest, reference_path, spec)
    except READ_ERRORS as error:
        return NOT_EVALUATED, f"NOT EVALUATED {save} against {reference_path}: {type(error).__name__}: {error}"


def main(argv: list[str] | None = None) -> int:
    """Table the save, judge it and write the table and the verdict; return the outcome's exit status."""
    parser = argparse.ArgumentParser(description="Judge a save's largest absolute values against an earlier save's.")
    parser.add_argument("--spec", type=Path, required=True, help="factor, floor and tensor_prefixes (YAML)")
    parser.add_argument("--save", type=Path, required=True, help="The save's iter_NNNNNNN folder")
    parser.add_argument("--reference", required=True, help="The earlier save's table (JSON), or 'none'")
    parser.add_argument("--table", type=Path, required=True, help="Where to write this save's table")
    parser.add_argument("--verdict", type=Path, required=True, help="Where to write the one-line verdict")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        spec = load_spec(args.spec)
    except SPEC_ERRORS as error:
        return unusable_spec_status(args.spec, error)
    outcome, line = judge_save(args.save, args.reference, spec, args.table)
    partial = args.verdict.with_name(args.verdict.name + ".partial")
    partial.write_text(line + "\n")
    os.replace(partial, args.verdict)
    logger.info(line)
    return exit_status([outcome])


if __name__ == "__main__":
    sys.exit(main())
