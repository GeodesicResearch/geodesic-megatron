#!/usr/bin/env python3
# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Check that a packed SFT corpus's tokenization does not depend on the container image that ran it: tokenize a
stratified sample of the corpus's rows with the packer's own code under two images and compare every row's ids and
loss mask.

The packer renders each chat row with the tokenizer's chat template and takes the loss mask from the template's
generation markers (``tokenize_dataset`` in ``src/megatron/bridge/data/datasets/packed_sequence.py``), so the ids and
the mask come from the image's transformers, tokenizers and jinja2. What follows, laying the tokenized rows into packs,
moves lists without changing them. Three steps share one config:

* ``sample`` draws the rows. Each row of the corpus's source (its prepare config's dataset, revision and subset) falls
  into the first cell that holds for it: ``long`` (its length column is at least ``long_tokens``), ``agentic`` (it
  declares tools or holds a message of role ``tool``), ``multi_turn`` (it holds two assistant messages or more), else
  ``plain``. ``rows_per_cell`` rows of each cell are drawn, the cells in that order, by one
  ``numpy.random.default_rng(seed)``. Their lines are copied byte for byte from the corpus's shards' ``training.jsonl``
  files: a ``split`` corpus's shards, read in order, are its prepared JSONL, one line per source row. It writes
  ``sample.jsonl`` and ``sample.json`` (the inputs, the seed, each cell's size and each sampled row with its cell) to
  ``out_dir``.
* ``tokenize --label <label>`` runs inside one image. It tokenizes a copy of ``sample.jsonl`` in ``out_dir/<label>``
  with ``tokenize_dataset``, the tokenizer ``pack_sft_dataset.build_packing_tokenizer`` loads and the settings every
  shard's pack manifest records, as the packer did. It writes ``rows.tsv`` (per row: its stored length, the
  ``ids_hash`` of its ids and of its loss mask's 0/1 values, and its positions carrying loss) and ``environment.json``
  (the image and the versions of the libraries the tokenization runs on).
* ``compare --labels <a> <b> --report-out <json>`` compares two tokenizations row by row. The verdict is PASS only when
  both hold exactly the sampled rows and each row's length, ids and mask agree. The report (never written over an
  existing file) gives both environments, each one's share of positions carrying loss, the sample's cells, and the rows
  that differ by cell with the first of them.

The config (YAML, exact keys)::

    corpus: {table: <corpora table>, subset: <its pack row>}   # a split pack row; the table relative to the repo root
    sample: {seed: 0, rows_per_cell: 500, long_tokens: 16384, length_column: n_tokens}
    out_dir: /shared/.../environment_check                    # absolute

Usage (inside the container; on Verda ``GEODESIC_CONTAINER_IMAGE_TAG`` at submission picks the image)::

    python configs/control_pretraining/pack_environment_check.py sample --config <check.yaml>
    python configs/control_pretraining/pack_environment_check.py tokenize --config <check.yaml> --label <label>
    python configs/control_pretraining/pack_environment_check.py compare --config <check.yaml> --labels <a> <b> \\
        --report-out <json>

Exit status 0 on success (and on PASS), 1 on FAIL or an input the check cannot use, 2 when the report already exists.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpora_table import DATA_BASE, REPO_ROOT  # noqa: E402
from corpus_documents import EXAMPLES, CorpusCheckFailed, dataset_columns, integer_column  # noqa: E402
from packed_corpus_checks import PackCheckConfigError, PackedCorpus, packed_corpus  # noqa: E402


if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
from scripts.data.audit_pack_digests import ids_hash  # noqa: E402
from scripts.data.file_digest import file_sha256  # noqa: E402
from scripts.data.pack_sft_dataset import build_packing_tokenizer, pack_manifest_path  # noqa: E402
from scripts.mapping_keys import require_keys  # noqa: E402
from scripts.mapping_values import require_absolute_path, require_int, require_string  # noqa: E402
from scripts.telemetry.code_revision import code_revision  # noqa: E402
from scripts.telemetry.gate_outcome import FAIL, PASS  # noqa: E402


CONFIG_KEYS = frozenset({"corpus", "sample", "out_dir"})
SAMPLE_KEYS = frozenset({"seed", "rows_per_cell", "long_tokens", "length_column"})
CELLS = ("long", "agentic", "multi_turn", "plain")  # a row falls into the first that holds for it
# The chat columns the cells are read from, each as the one leaf it needs.
ROLES = "messages.list.element.role"
TOOLS = "tools.list.element.type"
READ_BYTES = 1 << 26  # bytes of a shard's JSONL read at once
LIBRARIES = ("transformers", "tokenizers", "jinja2", "datasets", "huggingface_hub", "numpy", "pyarrow", "torch")
ROW_FIELDS = ("row", "length", "ids_hash", "mask_hash", "loss_positions")
SAMPLE_JSONL = "sample.jsonl"
SAMPLE_RECORD = "sample.json"
ROWS = "rows.tsv"
ENVIRONMENT = "environment.json"


class EnvironmentCheckError(Exception):
    """A config, sample or tokenization the check cannot use."""


@dataclass(frozen=True)
class EnvironmentCheck:
    """A check's config as read: the corpus, the sample's settings and where the check writes."""

    path: Path
    corpus: PackedCorpus
    seed: int
    rows_per_cell: int
    long_tokens: int
    length_column: str
    out_dir: Path


def read_check(path: Path, data_base: Path) -> EnvironmentCheck:
    """A check's config, read and refused whole: exactly ``corpus`` (a ``split`` pack row, ``packed_corpus``),
    ``sample`` (exactly ``SAMPLE_KEYS``) and ``out_dir`` (absolute). Raises EnvironmentCheckError."""
    try:
        loaded = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise EnvironmentCheckError(f"{path}: cannot read an environment check: {error}") from error
    config = require_keys(loaded, f"{path}: an environment check", CONFIG_KEYS, error=EnvironmentCheckError)
    sample = require_keys(config["sample"], f"{path}: sample", SAMPLE_KEYS, error=EnvironmentCheckError)
    try:
        corpus = packed_corpus(config["corpus"], f"{path}: corpus", data_base)
    except PackCheckConfigError as error:
        raise EnvironmentCheckError(str(error)) from error
    if corpus.row.shard_mode != "split":
        raise EnvironmentCheckError(
            f"{path}: corpus {corpus.row.subset} is shard_mode {corpus.row.shard_mode}, and its rows are read from "
            "the shards of a split corpus"
        )
    return EnvironmentCheck(
        path=path.resolve(),
        corpus=corpus,
        seed=require_int(sample["seed"], f"{path}: sample.seed", 0, error=EnvironmentCheckError),
        rows_per_cell=require_int(
            sample["rows_per_cell"], f"{path}: sample.rows_per_cell", 1, error=EnvironmentCheckError
        ),
        long_tokens=require_int(sample["long_tokens"], f"{path}: sample.long_tokens", 1, error=EnvironmentCheckError),
        length_column=require_string(
            sample["length_column"], f"{path}: sample.length_column", error=EnvironmentCheckError
        ),
        out_dir=Path(require_absolute_path(config["out_dir"], f"{path}: out_dir", error=EnvironmentCheckError)),
    )


# ---------------------------------------------------------------------------------------------
# The sample
# ---------------------------------------------------------------------------------------------


def row_cells(table, lengths: np.ndarray, long_tokens: int) -> np.ndarray:
    """Each source row's cell, an index into ``CELLS``, from its length and its ``ROLES`` and ``TOOLS`` leaves."""
    import pyarrow.compute as pc

    messages = table.column("messages").combine_chunks()
    roles = pc.struct_field(pc.list_flatten(messages), "role")
    parents = pc.list_parent_indices(messages).to_numpy()

    def messages_of_role(role: str) -> np.ndarray:
        is_role = pc.fill_null(pc.equal(roles, role), False).to_numpy(zero_copy_only=False)
        return np.bincount(parents[is_role], minlength=len(lengths))

    tools = pc.fill_null(pc.list_value_length(table.column("tools")), 0).to_numpy()
    holds = {
        "long": lengths >= long_tokens,
        "agentic": (tools > 0) | (messages_of_role("tool") > 0),
        "multi_turn": messages_of_role("assistant") >= 2,
    }
    cells = np.full(len(lengths), CELLS.index("plain"))
    for name in reversed(CELLS[:-1]):
        cells[holds[name]] = CELLS.index(name)
    return cells


def draw(cells: np.ndarray, rows_per_cell: int, seed: int) -> np.ndarray:
    """``rows_per_cell`` distinct rows of each cell, drawn in ``CELLS`` order by one ``numpy.random.default_rng(seed)``,
    all of them ascending. Raises EnvironmentCheckError for a cell of fewer rows."""
    generator = np.random.default_rng(seed)
    drawn = []
    for index, name in enumerate(CELLS):
        members = np.flatnonzero(cells == index)
        if len(members) < rows_per_cell:
            raise EnvironmentCheckError(f"cell {name} holds {len(members):,} rows, fewer than {rows_per_cell:,}")
        drawn.append(generator.choice(members, size=rows_per_cell, replace=False))
    return np.sort(np.concatenate(drawn))


def copy_lines(files: list[Path], rows: np.ndarray, out: Path) -> int:
    """Copy the lines ``rows`` (ascending and distinct, 0-based over ``files`` read in order as one stream) byte for
    byte to ``out``, in that order, and return how many lines the files hold. Raises EnvironmentCheckError for a file
    whose last line has no newline."""
    line = 0
    with out.open("xb") as sink:
        for path in files:
            pending = b""
            with path.open("rb") as source:
                while chunk := source.read(READ_BYTES):
                    data = pending + chunk
                    ends = np.flatnonzero(np.frombuffer(data, dtype=np.uint8) == ord("\n"))
                    low, high = np.searchsorted(rows, [line, line + len(ends)])
                    for row in rows[low:high].tolist():
                        index = row - line
                        sink.write(data[ends[index - 1] + 1 if index else 0 : ends[index] + 1])
                    line += len(ends)
                    pending = data[ends[-1] + 1 :] if len(ends) else data
            if pending:
                raise EnvironmentCheckError(f"{path} does not end in a newline")
    return line


def shard_files(corpus: PackedCorpus) -> list[Path]:
    """The ``training.jsonl`` of each of the corpus's shards, in order."""
    return [corpus.root / name / "training.jsonl" for name, _ in corpus.shards]


def take_sample(check: EnvironmentCheck) -> dict:
    """Draw the sample, copy its lines to ``out_dir/sample.jsonl`` and write and return its record
    (``out_dir/sample.json``). Raises EnvironmentCheckError, and leaves no sample, when the source or the shards do not
    hold the table's rows."""
    corpus, scalars = check.corpus, check.corpus.scalars
    try:
        table = dataset_columns(
            scalars["dataset"], scalars.get("revision"), corpus.row.subset, [check.length_column, ROLES, TOOLS]
        )
        lengths = integer_column(table, check.length_column)
    except CorpusCheckFailed as error:
        raise EnvironmentCheckError(str(error)) from error
    if len(lengths) != corpus.row.docs:
        raise EnvironmentCheckError(f"the source has {len(lengths):,} rows, the table says {corpus.row.docs:,}")
    cells = row_cells(table, lengths, check.long_tokens)
    rows = draw(cells, check.rows_per_cell, check.seed)
    check.out_dir.mkdir(parents=True, exist_ok=True)
    partial = check.out_dir / f"{SAMPLE_JSONL}.partial"
    files = shard_files(corpus)
    lines = copy_lines(files, rows, partial)
    if lines != corpus.row.docs:
        partial.unlink()
        raise EnvironmentCheckError(f"the shards hold {lines:,} lines, the table says {corpus.row.docs:,} rows")
    partial.rename(check.out_dir / SAMPLE_JSONL)
    record = {
        "config": {"path": str(check.path), "sha256": file_sha256(check.path)},
        "code_revision": code_revision(str(REPO_ROOT)),
        "source": {
            "dataset": scalars["dataset"],
            "revision": scalars.get("revision"),
            "config": corpus.row.subset,
            "length_column": check.length_column,
        },
        "jsonl": [str(path) for path in files],
        "seed": check.seed,
        "rows_per_cell": check.rows_per_cell,
        "long_tokens": check.long_tokens,
        "cells": {name: int(np.count_nonzero(cells == index)) for index, name in enumerate(CELLS)},
        "rows": [{"row": row, "cell": CELLS[cells[row]], "length": int(lengths[row])} for row in rows.tolist()],
    }
    with (check.out_dir / SAMPLE_RECORD).open("x") as out:
        json.dump(record, out, indent=1)
        out.write("\n")
    return record


def read_sample(check: EnvironmentCheck) -> dict:
    """The record ``sample`` wrote to ``out_dir``."""
    path = check.out_dir / SAMPLE_RECORD
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise EnvironmentCheckError(f"{path}: no sample record to read: {error}") from error


# ---------------------------------------------------------------------------------------------
# One image's tokenization
# ---------------------------------------------------------------------------------------------


def pack_settings(corpus: PackedCorpus) -> dict:
    """The settings every shard's pack manifest records (``pack_sft_dataset.pack_manifest_path``), which must agree.
    Raises EnvironmentCheckError."""
    manifests = []
    for _, parquet in corpus.shards:
        path = pack_manifest_path(parquet)
        try:
            manifests.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError) as error:
            raise EnvironmentCheckError(f"{path}: no pack manifest to read: {error}") from error
    differing = [name for (name, _), manifest in zip(corpus.shards, manifests) if manifest != manifests[0]]
    if differing:
        raise EnvironmentCheckError(f"shards {differing} were packed with settings other than {corpus.shards[0][0]}'s")
    return manifests[0]


def environment(label: str) -> dict:
    """What a tokenization ran on: the label, the container image Apptainer names, Python, the machine and the
    version of each of ``LIBRARIES``."""
    from importlib.metadata import version

    return {
        "label": label,
        "image": os.environ.get("APPTAINER_CONTAINER"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "libraries": {name: version(name) for name in LIBRARIES},
    }


def tokenize(check: EnvironmentCheck, label: str) -> Path:
    """Tokenize the sample as the packer did, in this image, and write ``rows.tsv`` and ``environment.json`` to
    ``out_dir/<label>``, which must not exist. Returns that directory."""
    from megatron.bridge.data.datasets.packed_sequence import tokenize_dataset

    record = read_sample(check)
    settings = pack_settings(check.corpus)
    out = check.out_dir / label
    try:
        out.mkdir(parents=True)
    except FileExistsError as error:
        raise EnvironmentCheckError(f"{out} exists") from error
    jsonl = out / SAMPLE_JSONL
    shutil.copyfile(check.out_dir / SAMPLE_JSONL, jsonl)
    documents = tokenize_dataset(
        jsonl,
        build_packing_tokenizer(check.corpus.scalars["tokenizer"]),
        settings["seq_length"],
        settings["seed"],
        dict(settings["dataset_kwargs"]),
        pad_seq_to_mult=check.corpus.scalars["pad-seq-to-mult"],
        num_tokenizer_workers=1,
    )
    rows = [entry["row"] for entry in record["rows"]]
    if len(documents) != len(rows):
        raise EnvironmentCheckError(f"{jsonl}: {len(documents):,} rows tokenized, the sample holds {len(rows):,}")
    lines = ["\t".join(ROW_FIELDS)]
    for row, document in zip(rows, documents):
        ids, mask = document["input_ids"], np.asarray(document["loss_mask"], dtype=np.int32)
        values = (row, len(ids), ids_hash(ids), ids_hash(mask), int(np.count_nonzero(mask)))
        lines.append("\t".join(str(value) for value in values))
    (out / ROWS).write_text("\n".join(lines) + "\n")
    (out / ENVIRONMENT).write_text(json.dumps(environment(label), indent=1) + "\n")
    return out


# ---------------------------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------------------------


def read_rows(path: Path) -> dict[int, dict[str, int]]:
    """A ``rows.tsv``, by row: its fields after the row. Raises EnvironmentCheckError."""
    try:
        header, *lines = path.read_text().splitlines()
    except (OSError, ValueError) as error:
        raise EnvironmentCheckError(f"{path}: no tokenization to read: {error}") from error
    if tuple(header.split("\t")) != ROW_FIELDS:
        raise EnvironmentCheckError(f"{path}: the header is not {ROW_FIELDS}")
    rows = {}
    for line in lines:
        row, *values = (int(value) for value in line.split("\t"))
        rows[row] = dict(zip(ROW_FIELDS[1:], values))
    return rows


def compare(check: EnvironmentCheck, labels: tuple[str, str]) -> dict:
    """Compare two labels' tokenizations of the sample row by row and return the report."""
    record = read_sample(check)
    cell_of = {entry["row"]: entry["cell"] for entry in record["rows"]}
    tokenized = {label: read_rows(check.out_dir / label / ROWS) for label in labels}
    failures = [
        f"{label} tokenized {len(tokenized[label]):,} rows, not the sample's {len(cell_of):,}"
        for label in labels
        if set(tokenized[label]) != set(cell_of)
    ]
    first, second = (tokenized[label] for label in labels)
    differing = [row for row in sorted(cell_of) if row in first and row in second and first[row] != second[row]]
    if differing:
        failures.append(
            f"rows whose length, ids or mask differ between {labels[0]} and {labels[1]}: "
            f"{len(differing):,} of {len(cell_of):,}"
        )
    environments = {}
    for label in labels:
        path = check.out_dir / label / ENVIRONMENT
        try:
            environments[label] = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise EnvironmentCheckError(f"{path}: no environment to read: {error}") from error
    return {
        "verdict": FAIL if failures else PASS,
        "failures": failures,
        "config": {"path": str(check.path), "sha256": file_sha256(check.path)},
        "code_revision": code_revision(str(REPO_ROOT)),
        "sample": {key: record[key] for key in ("source", "seed", "rows_per_cell", "long_tokens", "cells")},
        "environments": environments,
        "loss_share": {
            label: sum(row["loss_positions"] for row in rows.values()) / sum(row["length"] for row in rows.values())
            for label, rows in tokenized.items()
        },
        "differing": {
            "count": len(differing),
            "by_cell": {cell: sum(cell_of[row] == cell for row in differing) for cell in CELLS},
            "examples": [
                {"row": row, "cell": cell_of[row], **{label: tokenized[label][row] for label in labels}}
                for row in differing[:EXAMPLES]
            ],
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Run one step of the check and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("sample", "tokenize", "compare"):
        step = steps.add_parser(name)
        step.add_argument("--config", type=Path, required=True, help="the check's config")
        step.add_argument(
            "--data-base", type=Path, default=DATA_BASE, help=f"the corpus roots' base (default: {DATA_BASE})"
        )
        if name == "tokenize":
            step.add_argument("--label", required=True, help="the name of this image's tokenization")
        if name == "compare":
            step.add_argument("--labels", nargs=2, required=True, help="the two tokenizations to compare")
            step.add_argument("--report-out", type=Path, required=True, help="the report; an existing file is refused")
    args = parser.parse_args(argv)
    try:
        check = read_check(args.config, args.data_base)
        if args.step == "sample":
            record = take_sample(check)
            print(f"sample: {len(record['rows']):,} rows, cells {record['cells']}, in {check.out_dir}")
            return 0
        if args.step == "tokenize":
            print(f"tokenization: {tokenize(check, args.label)}")
            return 0
        if args.report_out.exists():
            parser.error(f"{args.report_out} exists")
        report = compare(check, tuple(args.labels))
    except EnvironmentCheckError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    with args.report_out.open("x") as out:
        json.dump(report, out, indent=1)
        out.write("\n")
    print(f"loss share: {report['loss_share']}")
    print(f"differing rows: {report['differing']['count']:,} {report['differing']['by_cell']}")
    for failure in report["failures"]:
        print(f"  - {failure}", file=sys.stderr)
    print(f"verdict: {report['verdict']}")
    return 0 if report["verdict"] == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
