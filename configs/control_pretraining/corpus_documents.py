#!/usr/bin/env python3
# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Per-document operations on a tokenized corpus: check it against its dataset, its digests or a parent.

Every operation reads a ``.bin/.idx`` through Megatron's own index reader and streams the ids in
chunks of whole documents, each chunk read in one call (``chunk_views``). Nothing loops over tokens in Python.

A document is what ``tools/preprocess_data.py --append-eod`` writes for one dataset row: the
row's ids followed by the EOD, as one sequence, or, for an empty text, no sequence and no ids at
all (an empty document, which therefore has no EOD).

* **Per-document checks** (``check_documents``, run by ``verify_corpora.py`` for every table row
  that declares the document-check columns). Document ``i`` of the built corpus must hold exactly
  as many of ``count_token`` as the prepare config's dataset states in ``count_column`` at row
  ``i`` (the document's last position, its EOD, is excluded by position), and every non-empty
  document must end in the EOD the corpus was tokenized with (``appended_eod``); the whole
  ``.bin`` must hold exactly the column's sum, so a token sitting in an EOD slot is caught too;
  the corpus must have one document per dataset row; and the dataset's ``row_column`` must hold
  ``first_row + i`` at row ``i``, so its rows, and with them the documents, are the source's in
  order. A row may also name a ``length_column``, each row's length in tokens before the build
  changed its text: the checks then report, and never fail on, the documents whose built length is
  not that length plus the EOD (``length_drift``). Only those columns are read from the dataset: by
  range request on the Hub, or with the same column projection from a local copy laid out as the
  Hub repository is (``hub_parquet``). The text is never read.
* **Digests** (``check-hashes``). A digest list holding, per row of a corpus's source subset,
  ``n_tokens`` (its ids without the EOD), ``ids_hash`` (the 64-bit BLAKE2b of those ids as
  little-endian int32 bytes, read as a little-endian signed integer) and ``source_row`` (its row
  index), is checked against every document: its length (``n_tokens`` + 1, or 0 for a row of no
  ids, which is an empty document), the EOD at the last position of a non-empty one (by
  position: an EOD id inside a document is an ordinary token), and the digest of the ids before
  it. A sliced corpus may instead have one list per shard, each judged alone (``--shard``) against that
  shard's rows. Mismatches are counted and reported by class, with examples; nothing is written. What is
  checked against what is a config's statement, not the command line's (``read_digest_checks``):
  the config names the corpora table and, per subset, where its digest list is (a
  dataset-builder local build) or that it is still pending.
  The EOD id is derived from the corpus's own tokenize record and tokenizer, and the digest list's
  dataset-builder record must name the corpus's source subset and tokenizer.
* **Copying** (``copy_documents``, ``check_copied_documents``). Documents are taken from one parent
  prefix or several in turn, ids byte for byte, into a new prefix with its own ``.idx``, and the
  written corpus is compared document by document with its parents;
  ``scripts/data/held_out_documents.py`` writes a validation corpus through them.
* **Parents** (``check-parent``). A corpus built from part of another corpus's source is checked against
  that corpus: a config names, per subset, the parent's subset and the column of the corpus's dataset that
  holds the row of the parent each document is, and every document must be that parent document byte for
  byte (``check_copied_documents``), the rows strictly increasing. Nothing is written but a report.

Usage (inside the container; as a job through ``corpus_job.sbatch``)::

    python configs/control_pretraining/corpus_documents.py check-hashes --config <digest checks.yaml> \\
        --subset <subset> [--shard N] [--report-out <json>]
    python configs/control_pretraining/corpus_documents.py check-parent --config <parent checks.yaml> \\
        --subset <subset> [--report-out <json>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpora_table import (  # noqa: E402
    DATA_BASE,
    REPO_ROOT,
    Checker,
    CorpusRow,
    read_corpora_table,
    subset_prepare_config,
    tokenized_prefixes,
)
from hub_parquet import hub_file_url, hub_parquet_files, local_parquet_files, read_hub_file  # noqa: E402


if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
from scripts.data.file_digest import file_sha256  # noqa: E402
from scripts.data.prepare_revisions import FULL_SHA, tokenizer_revision  # noqa: E402
from scripts.mapping_keys import require_keys  # noqa: E402
from scripts.telemetry.code_revision import code_revision  # noqa: E402


TOKEN_DTYPE = np.dtype("<i4")
CHUNK_TOKENS = 1 << 26  # ids streamed per step: 256 MiB of int32
EXAMPLES = 20  # mismatching documents named per check
HUB_READ_THREADS = 16  # parquet files of a Hub config read at once, each by range request
HASH_CLASSES = ("length", "eod", "hash")
PARTIAL = ".partial"  # suffix of a written corpus's files until every check has passed

# A digest-check config: the corpora table, and per tokenize row of it, one digest source.
DIGEST_CONFIG_KEYS = frozenset({"table", "subsets"})
DIGEST_SOURCES = ("saved", "pending")
DIGEST_COLUMNS = ("n_tokens", "ids_hash", "source_row")
# The dataset-builder step that writes a digest list, and the columns it names for its outputs.
DIGEST_KERNEL = "tokenize_count"
DIGEST_KERNEL_OUTPUTS = {"output_column": "n_tokens", "ids_hash_column": "ids_hash"}

# A parent-check config: two corpora tables, and per subset of the first its parent subset and rows column.
PARENT_CONFIG_KEYS = frozenset({"table", "parent_table", "subsets"})
PARENT_SUBSET_KEYS = frozenset({"parent_subset", "parent_rows_column"})


class CorpusCheckFailed(Exception):
    """A corpus, or an input describing it, is not what it must be."""


def bin_path(prefix: Path, suffix: str = "") -> Path:
    """A prefix's ids file (``suffix`` names a not-yet-final copy)."""
    return Path(f"{prefix}.bin{suffix}")


def idx_path(prefix: Path, suffix: str = "") -> Path:
    """A prefix's index file (``suffix`` names a not-yet-final copy)."""
    return Path(f"{prefix}.idx{suffix}")


def provenance_path(prefix: Path) -> Path:
    """A prefix's record, named as the tokenize step names its own, so readers of that record find it."""
    return Path(f"{prefix}.provenance.json")


def read_record(path: Path) -> dict:
    """A JSON record a check relies on; a missing or malformed one is a failure of the check."""
    if not path.is_file():
        raise CorpusCheckFailed(f"missing {path}")
    record = json.loads(path.read_text())
    if not isinstance(record, dict):
        raise CorpusCheckFailed(f"{path}: expected a JSON object")
    return record


def recorded(record: dict, where: object, *keys: str):
    """``record[keys[0]][keys[1]]...``; a record that lacks one of them is refused, never read as empty."""
    value = record
    for depth, key in enumerate(keys):
        if not isinstance(value, dict) or key not in value:
            raise CorpusCheckFailed(f"{where}: records no {'.'.join(keys[: depth + 1])}")
        value = value[key]
    return value


@dataclass(frozen=True)
class DocumentIndex:
    """A corpus's documents: each one's length (its EOD included; 0 for an empty document) and first position in
    the ``.bin``."""

    sizes: np.ndarray
    starts: np.ndarray

    @property
    def docs(self) -> int:
        return len(self.sizes)

    @property
    def sequences(self) -> int:
        """How many sequences the ``.idx`` holds: one per non-empty document."""
        return int(np.count_nonzero(self.sizes))

    @property
    def tokens(self) -> int:
        return int(self.sizes.sum())


def read_index(index_file: Path, data_file: Path) -> DocumentIndex:
    """Read an ``.idx`` with Megatron's reader and check that it describes ``data_file`` as a corpus of documents.

    The campaign's corpora are what ``preprocess_data.py`` writes: per document one non-empty
    sequence ending in its EOD, or no sequence for an empty text, as int32 ids laid end to end. So
    the index must say exactly that: int32, at most one sequence per document, no empty sequence,
    pointers contiguous from 0, and a ``.bin`` exactly as long.
    """
    from megatron.core.datasets.indexed_dataset import _IndexReader

    for path in (index_file, data_file):
        if not path.is_file():
            raise CorpusCheckFailed(f"missing {path}")
    index = _IndexReader(str(index_file), multimodal=False)
    if np.dtype(index.dtype) != np.dtype(np.int32):
        raise CorpusCheckFailed(f"{index_file}: ids are {np.dtype(index.dtype)}, not int32")
    lengths = index.sequence_lengths.astype(np.int64)
    boundaries = index.document_indices.astype(np.int64)
    per_document = np.diff(boundaries)
    if boundaries[0] != 0 or boundaries[-1] != len(lengths) or not np.isin(per_document, (0, 1)).all():
        raise CorpusCheckFailed(f"{index_file}: not at most one sequence per document")
    empty = np.flatnonzero(lengths < 1)
    if empty.size:
        raise CorpusCheckFailed(
            f"{index_file}: sequence {empty[0]} is empty; an empty document has no sequence, and every sequence ends "
            "in its EOD"
        )
    sizes = np.zeros(len(per_document), dtype=np.int64)
    sizes[per_document == 1] = lengths
    starts = np.zeros(len(sizes), dtype=np.int64)
    np.cumsum(sizes[:-1], out=starts[1:])
    if not np.array_equal(index.sequence_pointers, starts[per_document == 1] * TOKEN_DTYPE.itemsize):
        raise CorpusCheckFailed(f"{index_file}: the documents are not laid end to end from the start of the .bin")
    expected = int(sizes.sum()) * TOKEN_DTYPE.itemsize
    if data_file.stat().st_size != expected:
        raise CorpusCheckFailed(f"{data_file} is {data_file.stat().st_size} bytes, its index describes {expected}")
    return DocumentIndex(sizes, starts)


def token_memmap(path: Path) -> np.ndarray:
    """A ``.bin``'s ids, memory-mapped; numpy cannot map an empty file, which holds none."""
    if path.stat().st_size == 0:
        return np.zeros(0, dtype=TOKEN_DTYPE)
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


def document_chunks(index: DocumentIndex, chunk_tokens: int = CHUNK_TOKENS) -> list[tuple[int, int]]:
    """``[lo, hi)`` document ranges of about ``chunk_tokens`` ids each; a longer document is a chunk alone."""
    ends = index.starts + index.sizes
    chunks, lo = [], 0
    while lo < index.docs:
        hi = max(int(np.searchsorted(ends, index.starts[lo] + chunk_tokens, side="right")), lo + 1)
        chunks.append((lo, hi))
        lo = hi
    return chunks


def chunk_views(
    data_file: Path, index: DocumentIndex, chunk_tokens: int
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """``(lo, hi, view, starts)``: documents ``[lo, hi)`` of about ``chunk_tokens`` ids (``document_chunks``) as one
    array, and each one's start within it.

    Each chunk is read in one call rather than through a memory map: a network filesystem serves one large read many
    times faster than a map's page faults. A read that returns fewer ids than the index describes is refused.
    """
    with open(data_file, "rb") as handle:
        for lo, hi in document_chunks(index, chunk_tokens):
            first = int(index.starts[lo])
            last = int(index.starts[hi - 1] + index.sizes[hi - 1])
            handle.seek(first * TOKEN_DTYPE.itemsize)
            view = np.fromfile(handle, dtype=TOKEN_DTYPE, count=last - first)
            if view.size != last - first:
                raise CorpusCheckFailed(
                    f"{data_file}: read {view.size} ids from id {first}, the index describes {last - first}"
                )
            yield lo, hi, view, index.starts[lo:hi] - first


# ---------------------------------------------------------------------------------------------
# Reading columns of a dataset without its text
# ---------------------------------------------------------------------------------------------


def _has_column(parquet, column: str) -> bool:
    """Whether a parquet file holds ``column``: a top-level column, or a nested leaf named by its path
    (``messages.list.element.role``), which is read as its top-level column holding that leaf alone."""
    leaves = {parquet.schema.column(index).path for index in range(len(parquet.schema))}
    return column in parquet.schema_arrow.names or column in leaves


def _parquet_columns(source, columns: list[str], name: str):
    """The named columns (``_has_column``) of one parquet file (a path or an open handle), refusing a file that lacks
    one."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(source, pre_buffer=True)
    missing = [column for column in columns if not _has_column(parquet, column)]
    if missing:
        raise CorpusCheckFailed(f"{name} has no column {missing}; it has {parquet.schema_arrow.names}")
    # The files of one config are concatenated, and each carries its writer's schema metadata.
    return parquet.read(columns=columns).replace_schema_metadata(None)


def _parquet_row_values(source, group: int, offsets: list[int], column: str, name: str) -> list:
    """The values of ``column`` (``_has_column``) at ``offsets`` of row group ``group`` of one parquet file, refusing a
    file that lacks the column. Only that column of that row group is read."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(source, pre_buffer=True)
    if not _has_column(parquet, column):
        raise CorpusCheckFailed(f"{name} has no column {[column]}; it has {parquet.schema_arrow.names}")
    # A leaf path is read as its top-level column, so the one column read is taken by position.
    return parquet.read_row_group(group, columns=[column]).column(0).take(offsets).to_pylist()


def _row_group_rows(source) -> list[int]:
    """The rows of each row group of one parquet file, read from its footer."""
    import pyarrow.parquet as pq

    metadata = pq.ParquetFile(source).metadata
    return [metadata.row_group(group).num_rows for group in range(metadata.num_row_groups)]


def _apply(source, work):
    """``work(source)``: how a file of a local copy is read."""
    return work(source)


@dataclass(frozen=True)
class ConfigFile:
    """One train parquet file of a dataset config: its name, and ``read(work)``, which opens the file and returns
    ``work(source)``, ``source`` being a local path or a Hub file opened by range request (``read_hub_file``)."""

    name: str
    read: Callable[[Callable], object]


def config_files(dataset: str, revision: str | None, config: str) -> list[ConfigFile]:
    """The train parquet files of a dataset config, in the order the loader concatenates them.

    ``dataset`` is a Hub dataset, read at ``revision`` (a full commit SHA) by range request; or a local directory laid
    out as the Hub repository is. Both choose the config's files by ``hub_parquet``'s one rule. A local directory is
    one snapshot, so ``revision`` is not consulted for it.
    """
    local = Path(dataset)
    if local.is_dir():
        try:
            files = local_parquet_files(local, config)
        except FileNotFoundError as error:
            raise CorpusCheckFailed(str(error)) from error
        return [ConfigFile(str(path), partial(_apply, path)) for path in files]

    if not FULL_SHA.fullmatch(str(revision)):
        raise CorpusCheckFailed(
            f"{dataset}: revision {revision!r} is not a full commit SHA, so it names no fixed data"
        )
    from huggingface_hub import HfFileSystem

    filesystem = HfFileSystem()
    try:
        files = hub_parquet_files(dataset, revision, config)
    except FileNotFoundError as error:
        raise CorpusCheckFailed(str(error)) from error
    urls = [hub_file_url(dataset, revision, path) for path in files]
    return [ConfigFile(url, partial(read_hub_file, filesystem, url)) for url in urls]


def dataset_columns(dataset: str, revision: str | None, config: str, columns: list[str]):
    """The named columns of a dataset config's train split (``config_files``), in the order the loader concatenates
    its files. Only these columns' chunks and each file's footer are read."""
    import pyarrow as pa

    def read(file: ConfigFile):
        return file.read(lambda source: _parquet_columns(source, columns, file.name))

    files = config_files(dataset, revision, config)
    with ThreadPoolExecutor(HUB_READ_THREADS) as pool:
        return pa.concat_tables(list(pool.map(read, files)))


def dataset_rows(dataset: str, revision: str | None, config: str, column: str, rows: np.ndarray) -> list:
    """The values of ``column`` at ``rows`` of a dataset config's train split (``config_files``), row ``i`` being the
    ``i``-th row of its files concatenated, in the order of ``rows``.

    Each file's footer is read, and then that column of only the row groups that hold one of the rows. Raises
    CorpusCheckFailed for a row outside the split or a file that lacks the column.
    """
    files = config_files(dataset, revision, config)
    with ThreadPoolExecutor(HUB_READ_THREADS) as pool:
        sizes = list(pool.map(lambda file: file.read(_row_group_rows), files))
    owners = [(index, group) for index, groups in enumerate(sizes) for group in range(len(groups))]
    starts = np.cumsum([0] + [rows_of_group for groups in sizes for rows_of_group in groups])
    rows = np.asarray(rows, dtype=np.int64)
    outside = rows[(rows < 0) | (rows >= starts[-1])]
    if outside.size:
        raise CorpusCheckFailed(f"{dataset} config {config}: row {outside[0]} is outside its {starts[-1]} rows")
    groups = np.searchsorted(starts, rows, side="right") - 1
    wanted: dict[int, list[int]] = {}
    for row, group in zip(rows.tolist(), groups.tolist()):
        wanted.setdefault(group, []).append(row - int(starts[group]))

    def read(group: int) -> dict[int, object]:
        index, within = owners[group]
        file = files[index]
        offsets = sorted(set(wanted[group]))
        values = file.read(lambda source: _parquet_row_values(source, within, offsets, column, file.name))
        return dict(zip(offsets, values))

    with ThreadPoolExecutor(HUB_READ_THREADS) as pool:
        found = dict(zip(wanted, pool.map(read, wanted)))
    return [found[group][row - int(starts[group])] for row, group in zip(rows.tolist(), groups.tolist())]


def saved_columns(stage_dir: Path, columns: list[str]):
    """The named columns of a dataset-builder local build: ``<stage_dir>/train``, as ``save_to_disk`` wrote it."""
    import datasets

    split = stage_dir / "train"
    if not split.is_dir():
        raise CorpusCheckFailed(f"{stage_dir}: no saved train split at {split}")
    saved = datasets.load_from_disk(str(split))
    missing = [column for column in columns if column not in saved.column_names]
    if missing:
        raise CorpusCheckFailed(f"{split} has no column {missing}; it has {saved.column_names}")
    # The arrow format applies any indices mapping, so row i of the table is row i of the split.
    return saved.select_columns(columns).with_format("arrow")[:]


def integer_column(table, name: str) -> np.ndarray:
    """One integer column of an arrow table as int64, refusing a missing column, nulls and any other type."""
    import pyarrow as pa

    if name not in table.column_names:
        raise CorpusCheckFailed(f"no column {name!r}; the table has {table.column_names}")
    column = table.column(name)
    if not pa.types.is_integer(column.type):
        raise CorpusCheckFailed(f"column {name!r} is {column.type}, not integers")
    if column.null_count:
        raise CorpusCheckFailed(f"column {name!r} has {column.null_count} nulls")
    return np.asarray(column.to_numpy(), dtype=np.int64)


# ---------------------------------------------------------------------------------------------
# Per-document checks
# ---------------------------------------------------------------------------------------------


# What ``last_ids`` reports for an empty document, which has no last id. It is only reported: a corrupt document can
# end in this very value, so whether a document is empty is read from its size, never from this.
NO_ID = -1


def last_ids(view: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Each document's last id, read from a chunk ``view`` at ``starts`` with ``sizes``; ``NO_ID`` for an empty one."""
    last = np.full(len(sizes), NO_ID, dtype=np.int64)
    present = sizes > 0
    last[present] = view[starts[present] + sizes[present] - 1]
    return last


def lacks_eod(last: np.ndarray, sizes: np.ndarray, eod_id: int) -> np.ndarray:
    """The documents that hold ids (``sizes`` > 0) but whose last id (``last_ids``) is not ``eod_id``.

    ``--append-eod`` ends every non-empty document in the EOD and writes nothing for an empty text,
    so an empty document is never missing one.
    """
    return (sizes > 0) & (last != eod_id)


@dataclass(frozen=True)
class DocumentScan:
    """What one pass over a corpus's ids measures, per document and in all."""

    counts: np.ndarray  # each document's count of the token, its last position (the EOD slot) excluded
    total: int  # the token's count over every position of the .bin
    last: np.ndarray  # each document's last id (``last_ids``)


def scan_documents(data_file: Path, index: DocumentIndex, token: int) -> DocumentScan:
    """Count ``token`` in every document of a ``.bin`` and read each one's last id, in one pass over it."""
    counts = np.zeros(index.docs, dtype=np.int64)
    last = np.zeros(index.docs, dtype=np.int64)
    total = 0
    for lo, hi, view, starts in chunk_views(data_file, index, CHUNK_TOKENS):
        sizes = index.sizes[lo:hi]
        last[lo:hi] = last_ids(view, starts, sizes)
        hits = np.flatnonzero(view == token)
        total += int(hits.size)
        if hits.size:
            ends = starts + sizes
            document = np.searchsorted(ends, hits, side="right")
            counted = hits != ends[document] - 1
            counts[lo:hi] += np.bincount(document[counted], minlength=hi - lo)
    return DocumentScan(counts, total, last)


def _name_failures(checker: Checker, messages: list[str], named: int) -> int:
    """Record ``messages`` while fewer than ``EXAMPLES`` of their kind are named; return how many now are."""
    room = max(EXAMPLES - named, 0)
    for message in messages[:room]:
        checker.expect(False, message)
    return named + min(len(messages), room)


def check_source_order(row: CorpusRow, positions: np.ndarray, checker: Checker) -> int:
    """Check that dataset row ``i`` holds source index ``first_row + i`` in ``row_column``; return how many do not."""
    expected = row.first_row + np.arange(len(positions), dtype=np.int64)
    misplaced = np.flatnonzero(positions != expected)
    _name_failures(
        checker,
        [
            f"{row.subset}: row {r} holds {row.row_column} {positions[r]}, the source's row there is {expected[r]}"
            for r in misplaced[:EXAMPLES].tolist()
        ],
        0,
    )
    if misplaced.size > EXAMPLES:
        checker.expect(False, f"{row.subset}: {misplaced.size} rows in all are not the source's row in order")
    return int(misplaced.size)


def check_documents(row: CorpusRow, scalars: dict, checker: Checker, data_base: Path = DATA_BASE) -> dict:
    """Run a tokenize row's per-document checks (see the module docstring) and return the measurements.

    ``scalars`` is the row's prepare config; the dataset's ``row.count_column`` and
    ``row.row_column``, and ``row.length_column`` when the row names one, are read for the config
    named by the row's subset, and its row ``beg + i`` is document ``i`` of the prefix that holds
    rows ``[beg, end)`` (``tokenized_prefixes``). The EOD is the one ``appended_eod`` derives from
    the corpus's tokenize records. Each failure is recorded on ``checker`` — up to ``EXAMPLES`` of
    each kind naming a document or row, then one counting the rest. With a length column the
    measurements include ``length_drift`` (``drift_summary``), which is reported and never checked.
    """
    token, column = row.count_token, row.count_column
    # A prepare config may leave the revision out; dataset_columns then refuses a Hub read, and a
    # local copy, which is one snapshot, has none to consult.
    revision = scalars.get("revision")
    report: dict = {
        "token": token,
        "column": column,
        "row_column": row.row_column,
        "first_row": row.first_row,
        "dataset": scalars["dataset"],
        "revision": revision,
    }
    try:
        eod = appended_eod(row, scalars, data_base)
        columns = [column, row.row_column] + ([row.length_column] if row.length_column else [])
        table = dataset_columns(scalars["dataset"], revision, row.subset, columns)
        expected = integer_column(table, column)
        positions = integer_column(table, row.row_column)
        source_lengths = integer_column(table, row.length_column) if row.length_column else None
        prefixes = tokenized_prefixes(row, data_base)
    except (CorpusCheckFailed, ValueError, OSError) as error:
        checker.expect(False, f"{row.subset}: the per-document checks could not run: {error}")
        return report
    report.update(rows=len(expected), expected_total=int(expected.sum()), eod=eod)
    checker.expect(
        len(expected) == row.docs, f"{row.subset}: {column} has {len(expected)} rows, the table says {row.docs}"
    )
    report["rows_out_of_order"] = check_source_order(row, positions, checker)

    documents = total = miscounted = without_eod = named_counts = named_eods = 0
    drifts: list[np.ndarray] = []
    for entry in prefixes:
        label = row.subset if entry.shard is None else f"{row.subset} shard{entry.shard}"
        beg, end = entry.rows
        want = expected[beg:end]
        try:
            index = read_index(idx_path(entry.prefix), bin_path(entry.prefix))
        except CorpusCheckFailed as error:
            checker.expect(False, f"{label}: {error}")
            continue
        if not checker.expect(
            index.docs == len(want),
            f"{label}: holds {index.docs} documents, {column}'s rows {beg}:{end} number {len(want)}",
        ):
            continue
        scan = scan_documents(bin_path(entry.prefix), index, token)
        if source_lengths is not None:
            drifts.append(length_drift(index.sizes, source_lengths[beg:end]))
        documents += index.docs
        total += scan.total
        wrong = np.flatnonzero(scan.counts != want)
        miscounted += int(wrong.size)
        named_counts = _name_failures(
            checker,
            [
                f"{label}: document {d} (row {beg + d}) holds {scan.counts[d]} of token {token}, {column} says {want[d]}"
                for d in wrong[:EXAMPLES].tolist()
            ],
            named_counts,
        )
        unended = np.flatnonzero(lacks_eod(scan.last, index.sizes, eod["id"]))
        without_eod += int(unended.size)
        named_eods = _name_failures(
            checker,
            [
                f"{label}: document {d} (row {beg + d}) ends in id {scan.last[d]}, not the EOD {eod['id']}"
                for d in unended[:EXAMPLES].tolist()
            ],
            named_eods,
        )
        checker.expect(
            scan.total == int(want.sum()),
            f"{label}: the .bin holds {scan.total} of token {token}, {column} sums to {int(want.sum())} over its rows",
        )
    if miscounted > named_counts:
        checker.expect(
            False, f"{row.subset}: {miscounted} documents in all hold a count of token {token} {column} does not"
        )
    if without_eod > named_eods:
        checker.expect(False, f"{row.subset}: {without_eod} non-empty documents in all do not end in the EOD")
    checker.expect(
        total == int(expected.sum()),
        f"{row.subset}: the corpus holds {total} of token {token}, {column} sums to {int(expected.sum())}",
    )
    report.update(documents=documents, total=total, mismatched_documents=miscounted, documents_without_eod=without_eod)
    if source_lengths is not None:
        report["length_drift"] = drift_summary(row.length_column, np.concatenate(drifts) if drifts else np.zeros(0))
    return report


def length_drift(sizes: np.ndarray, source_lengths: np.ndarray) -> np.ndarray:
    """Each document's built length less its source length plus the EOD (an empty source text is a document of no
    ids, so of no EOD): 0 where the build kept the source's length, negative where it shortened the document."""
    return sizes.astype(np.int64) - np.where(source_lengths > 0, source_lengths + 1, 0)


def drift_summary(column: str, drift: np.ndarray) -> dict:
    """What the per-document checks report, never fail, about the build's length drift from ``column``."""
    changed = drift[drift != 0]
    return {
        "column": column,
        "documents": int(changed.size),
        "net_tokens": int(drift.sum()),
        "min": int(changed.min()) if changed.size else 0,
        "max": int(changed.max()) if changed.size else 0,
    }


# ---------------------------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------------------------


def document_digests(view: np.ndarray, starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Each document's ids digest: 64-bit BLAKE2b of its first ``lengths`` ids as little-endian int32 bytes, signed."""
    raw = memoryview(view).cast("B")
    width = TOKEN_DTYPE.itemsize
    digests = bytearray(8 * len(lengths))
    for k, (start, length) in enumerate(zip(starts.tolist(), lengths.tolist())):
        digests[8 * k : 8 * k + 8] = hashlib.blake2b(
            raw[width * start : width * (start + length)], digest_size=8
        ).digest()
    return np.frombuffer(bytes(digests), dtype="<i8")


def check_hashes(
    row: CorpusRow, payload, eod_id: int, data_base: Path = DATA_BASE, span: tuple[int, int] | None = None
) -> dict:
    """Check every document of a tokenized corpus's subset rows ``span`` (all of them when None) against a digest
    list's ``n_tokens`` and ``ids_hash``, by class.

    The prefixes holding ``span`` must cover it exactly (a shard's rows, or every row); anything else raises. The
    list describes those rows: its row ``i`` is subset row ``first + i``, so it describes document
    ``first + i - beg`` of the prefix holding rows ``[beg, end)``. A list whose row count differs from the span's,
    or whose ``source_row`` is not ``first + i`` at row ``i`` (rows dropped, repeated or reordered on the way),
    cannot be aligned, so it is reported as that and nothing else. Per document: ``length`` (the document is not ``n_tokens`` + 1 long, or,
    for a row of no ids, not empty: an empty text is written as no sequence at all), ``eod`` (it
    holds ids and its last id is not ``eod_id``) and ``hash`` (the digest of all but its last id,
    of no ids for an empty document, is not ``ids_hash``, judged only where the length agrees).
    """
    n_tokens = integer_column(payload, "n_tokens")
    ids_hash = integer_column(payload, "ids_hash")
    source_row = integer_column(payload, "source_row")
    first, stop = (0, row.docs) if span is None else span
    held = [entry for entry in tokenized_prefixes(row, data_base)]
    prefixes = [entry for entry in held if first <= entry.rows[0] and entry.rows[1] <= stop]
    edges = [first, *[edge for entry in prefixes for edge in entry.rows], stop]
    if not prefixes or edges[::2] != edges[1::2]:
        raise CorpusCheckFailed(
            f"{row.subset}: rows {first}:{stop} are not exactly the rows of some of its prefixes, which hold "
            f"{[list(entry.rows) for entry in held]}"
        )
    report: dict = {"subset": row.subset, "rows": len(n_tokens), "documents": stop - first, "eod_id": eod_id}
    report["row_count_matches"] = len(n_tokens) == stop - first
    report["source_rows_in_order"] = bool(np.array_equal(source_row, first + np.arange(len(source_row))))
    report["mismatches"] = {name: 0 for name in HASH_CLASSES}
    report["prefixes"] = []
    if not (report["row_count_matches"] and report["source_rows_in_order"]):
        report["ok"] = False
        return report

    for entry in prefixes:
        beg, end = entry.rows
        index = read_index(idx_path(entry.prefix), bin_path(entry.prefix))
        if index.docs != end - beg:
            raise CorpusCheckFailed(
                f"{entry.prefix}: holds {index.docs} documents, its rows {beg}:{end} number {end - beg}"
            )
        bad = {name: np.zeros(index.docs, dtype=bool) for name in HASH_CLASSES}
        last = np.zeros(index.docs, dtype=np.int64)
        digest = np.zeros(index.docs, dtype=np.int64)
        rows = n_tokens[beg - first : end - first]
        bad["length"] = length_drift(index.sizes, rows) != 0
        ids = np.maximum(index.sizes - 1, 0)  # each document's ids before its EOD; an empty one has neither
        for lo, hi, view, starts in chunk_views(bin_path(entry.prefix), index, CHUNK_TOKENS):
            last[lo:hi] = last_ids(view, starts, index.sizes[lo:hi])
            digest[lo:hi] = document_digests(view, starts, ids[lo:hi])
        bad["eod"] = lacks_eod(last, index.sizes, eod_id)
        bad["hash"] = (digest != ids_hash[beg - first : end - first]) & ~bad["length"]
        examples = {}
        for name in HASH_CLASSES:
            report["mismatches"][name] += int(bad[name].sum())
            examples[name] = [
                {
                    "document": document,
                    "row": beg + document,
                    "ids": int(ids[document]),
                    "n_tokens": int(n_tokens[beg - first + document]),
                    "last_id": int(last[document]),
                    "digest": int(digest[document]),
                    "ids_hash": int(ids_hash[beg - first + document]),
                }
                for document in np.flatnonzero(bad[name])[:EXAMPLES].tolist()
            ]
        report["prefixes"].append(
            {
                "shard": entry.shard,
                "prefix": str(entry.prefix),
                "rows": [beg, end],
                "mismatches": {name: int(bad[name].sum()) for name in HASH_CLASSES},
                "examples": examples,
            }
        )
    report["ok"] = not any(report["mismatches"].values())
    return report


@dataclass(frozen=True)
class DigestCheck:
    """One subset's digest check, or one shard's, as a digest-check config states it."""

    config: Path
    config_sha256: str
    row: CorpusRow
    shard: int | None  # the shard checked alone, or None for the whole subset
    rows: tuple[int, int]  # the subset rows the digest list describes
    saved: Path  # a dataset-builder local build's stage directory, holding train/ and _provenance.json


def _tokenize_rows(table: object, key: str, path: Path) -> tuple[Path, dict[str, CorpusRow]]:
    """The corpora table a check config names under ``key`` (relative to the repo root) and its tokenize rows by
    subset. Raises CorpusCheckFailed when ``key`` names no table that exists."""
    if not isinstance(table, str) or not table:
        raise CorpusCheckFailed(f"{path}: {key} must name a corpora table")
    named = REPO_ROOT / table
    if not named.is_file():
        raise CorpusCheckFailed(f"{path}: no corpora table at {named}")
    return named, {row.subset: row for row in read_corpora_table(named) if row.kind == "tokenize"}


def _digest_source(entry, where: str) -> tuple[str, object]:
    """``(kind, value)`` of one subset's entry: a saved directory or a pending reason."""
    source = require_keys(entry, where, frozenset(), frozenset(DIGEST_SOURCES), error=CorpusCheckFailed)
    kinds = [kind for kind in DIGEST_SOURCES if kind in source]
    if len(kinds) != 1:
        raise CorpusCheckFailed(f"{where}: names exactly one of {list(DIGEST_SOURCES)}, not {kinds}")
    (kind,) = kinds
    value = source[kind]
    if not isinstance(value, str) or not value.strip():
        raise CorpusCheckFailed(f"{where}.{kind}: must be a non-empty string")
    # A saved directory is named absolute or relative to the repo root, as the tables name their configs.
    return kind, (REPO_ROOT / value if kind == "saved" else value)


def _shard_sources(entry, row: CorpusRow, where: str) -> dict[int, tuple[str, object]]:
    """A sliced row's per-shard sources (``shards: {<k>: <source>}``), which must name every one of its shards."""
    shards = require_keys(entry, where, frozenset({"shards"}), error=CorpusCheckFailed)["shards"]
    if row.shard_mode != "slice":
        raise CorpusCheckFailed(f"{where}: names a source per shard, but {row.subset} is not sliced")
    if not isinstance(shards, dict) or any(type(shard) is not int for shard in shards):
        raise CorpusCheckFailed(f"{where}.shards must map each shard index to its source")
    if sorted(shards) != list(range(row.shards)):
        raise CorpusCheckFailed(f"{where}.shards must name each of its shards 0..{row.shards - 1} once")
    return {shard: _digest_source(source, f"{where}.shards.{shard}") for shard, source in shards.items()}


def read_digest_checks(path: Path, subset: str, shard: int | None) -> DigestCheck:
    """One subset's digest check, or one shard's, from a digest-check config, which is read and refused whole.

    The config holds exactly ``table`` (a corpora table, named relative to the repo root) and
    ``subsets``, which must name every tokenize row of that table and nothing else, each with
    exactly one source: ``saved: <dataset-builder stage directory>`` or
    ``pending: <why there is no digest list yet>``. A sliced row may instead name one source per
    shard, ``shards: {0: <source>, 1: <source>, ...}``, each describing that shard's rows; such a
    subset is checked one ``shard`` at a time, and a subset with one source is checked whole. A
    pending subset or shard is refused when asked for, and no entry is skipped when it is not.
    """
    try:
        loaded = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise CorpusCheckFailed(f"{path}: cannot read a digest-check config: {error}") from error
    config = require_keys(loaded, f"{path}: a digest-check config", DIGEST_CONFIG_KEYS, error=CorpusCheckFailed)
    table, rows = _tokenize_rows(config["table"], "table", path)
    entries = config["subsets"]
    if not isinstance(entries, dict):
        raise CorpusCheckFailed(f"{path}: subsets must map each subset to its digest source")
    unknown = sorted(str(name) for name in set(entries) - set(rows))
    missing = sorted(set(rows) - set(entries))
    if unknown or missing:
        raise CorpusCheckFailed(
            f"{path}: subsets must be exactly the tokenize rows of {table}; unknown {unknown}, missing {missing}"
        )
    sources = {
        name: (
            _shard_sources(entry, rows[name], f"{path}: subsets.{name}")
            if isinstance(entry, dict) and "shards" in entry
            else _digest_source(entry, f"{path}: subsets.{name}")
        )
        for name, entry in entries.items()
    }
    if subset not in sources:
        raise CorpusCheckFailed(f"{path}: no subset {subset!r}; it lists {sorted(sources)}")
    row, source = rows[subset], sources[subset]
    if isinstance(source, dict):
        if shard not in source:
            raise CorpusCheckFailed(
                f"{path}: {subset} has a digest list per shard, so a check names one of {sorted(source)}, not {shard}"
            )
        (kind, value), span = source[shard], row.slice_ranges()[shard]
        where = f"{subset} shard {shard}"
    else:
        if shard is not None:
            raise CorpusCheckFailed(f"{path}: {subset} has one digest list for the whole subset; it names no shard")
        (kind, value), span, where = source, (0, row.docs), subset
    if kind == "pending":
        raise CorpusCheckFailed(f"{path}: {where} is pending ({value}), so there is no digest list to check against")
    return DigestCheck(
        config=path.resolve(),
        config_sha256=file_sha256(path),
        row=row,
        shard=shard,
        rows=span,
        saved=value,
    )


def appended_eod(row: CorpusRow, scalars: dict, data_base: Path = DATA_BASE) -> dict:
    """The id ``--append-eod`` wrote after every document of a tokenized corpus, and what it was derived from.

    Each prefix's tokenize record (``count_idx_tokens.py``'s ``parameters``) names the tokenizer
    the tokenize ran and that it appended EODs, but not the id: the id is that tokenizer's EOS,
    which is what Megatron's ``HuggingFaceTokenizer.eod`` appends. Every record must name the
    prepare config's tokenizer, at the commit the config pins (no commit when it pins none), with
    ``append_eod=true``; a record naming another tokenizer means the corpus is not the one its
    config describes, and no EOD is derived from either. The EOS is read from that commit.
    """
    from transformers import AutoTokenizer

    tokenizer = recorded(scalars, row.config, "tokenizer")
    pinned = tokenizer_revision(scalars, str(row.config))
    records = []
    for entry in tokenized_prefixes(row, data_base):
        path = provenance_path(entry.prefix)
        record = read_record(path)
        parameters = recorded(record, path, "parameters")
        stated = (
            recorded(record, path, "parameters", "tokenizer"),
            parameters.get("tokenizer_revision"),  # absent when the tokenize ran an unpinned tokenizer
            recorded(record, path, "parameters", "append_eod"),
        )
        if stated != (tokenizer, pinned, "true"):
            raise CorpusCheckFailed(
                f"{path}: records tokenizer {stated[0]!r} at commit {stated[1]!r} with append_eod={stated[2]!r}, but "
                f"{row.config} names {tokenizer!r} at commit {pinned!r} with --append-eod; the corpus's EOD cannot be "
                "derived"
            )
        records.append(str(path))
    eod = AutoTokenizer.from_pretrained(tokenizer, revision=pinned).eos_token_id
    if not isinstance(eod, int):
        raise CorpusCheckFailed(f"{tokenizer} has no EOS token, so --append-eod appended nothing to derive")
    return {"id": eod, "tokenizer": tokenizer, "tokenizer_revision": pinned, "records": records}


def check_digest_record(record: dict, where: str, row: CorpusRow, scalars: dict, rows: tuple[int, int]) -> dict:
    """A digest list's record must name the corpus's source and tokenizer, and the columns that are read.

    The list must have been computed from the train split of the corpus's own subset of its prepare
    config's dataset (the slice ``train[beg:end]`` of the ``rows`` it describes, when those are not all
    of them), by exactly one ``tokenize_count`` step running the prepare config's tokenizer
    into ``n_tokens`` and ``ids_hash``. The source revision is reported beside the corpus's, not
    required to equal it: a revision that changed nothing in the subset gives the same text, and the
    document-by-document comparison is what decides.
    """
    source = {key: recorded(record, where, "resolved_source", key) for key in ("repo", "subset", "split")}
    split = "train" if rows == (0, row.docs) else f"train[{rows[0]}:{rows[1]}]"
    expected = {"repo": recorded(scalars, row.config, "dataset"), "subset": row.subset, "split": split}
    if source != expected:
        raise CorpusCheckFailed(f"{where}: the digests were computed from {source}, the corpus is {expected}")
    # Only a kernel step names a kernel (a `project` step has none), so the steps are found by it.
    steps = [
        step
        for step in recorded(record, where, "config", "transform")
        if isinstance(step, dict) and step.get("kernel") == DIGEST_KERNEL
    ]
    if len(steps) != 1:
        raise CorpusCheckFailed(f"{where}: records {len(steps)} {DIGEST_KERNEL} steps, not one")
    (step,) = steps
    stated = {
        key: recorded(step, f"{where} ({DIGEST_KERNEL} step)", key) for key in ("tokenizer", *DIGEST_KERNEL_OUTPUTS)
    }
    wanted = {"tokenizer": recorded(scalars, row.config, "tokenizer"), **DIGEST_KERNEL_OUTPUTS}
    if stated != wanted:
        raise CorpusCheckFailed(f"{where}: the {DIGEST_KERNEL} step states {stated}, the check needs {wanted}")
    return {
        "record": where,
        "source_revision": recorded(record, where, "resolved_source", "resolved_revision"),
        DIGEST_KERNEL: step,
    }


def run_digest_check(check: DigestCheck, data_base: Path = DATA_BASE) -> dict:
    """Check one subset's corpus against its digest list; the report records every input that decided it."""
    row = check.row
    scalars = subset_prepare_config(row.config, row.subset)
    eod = appended_eod(row, scalars, data_base)
    record = check.saved / "_provenance.json"
    digests = check_digest_record(read_record(record), str(record), row, scalars, check.rows)
    payload = saved_columns(check.saved, list(DIGEST_COLUMNS))
    return {
        **check_hashes(row, payload, eod["id"], data_base, check.rows),
        "shard": check.shard,
        "config": {"path": str(check.config), "sha256": check.config_sha256},
        "code_revision": code_revision(str(REPO_ROOT)),
        "table": str(row.table),
        # A prepare config may pin no revision, which the report then states as null.
        "corpus": {"config": str(row.config), "dataset": scalars["dataset"], "revision": scalars.get("revision")},
        "eod": eod,
        "digests": {"saved": str(check.saved), **digests},
    }


# ---------------------------------------------------------------------------------------------
# Writing a corpus of copied documents
# ---------------------------------------------------------------------------------------------


def parent_record(prefix: Path, index: DocumentIndex) -> dict:
    """The parent prefix's tokenize record, which must agree with the files it describes and state its tokenizer.

    A copied corpus's record carries the parent's ``parameters`` forward, so that it states the
    tokenizer that built its documents as a tokenize record does: a copied prefix has no prepare
    record beside it to fall back on, so a parent record without one is refused.
    """
    path = provenance_path(prefix)
    record = read_record(path)
    totals = (recorded(record, path, "totals", "num_documents"), recorded(record, path, "totals", "total_tokens"))
    if totals != (index.docs, index.tokens):
        raise CorpusCheckFailed(
            f"{path} records {totals[0]} documents and {totals[1]} tokens, the files hold {index.docs} and {index.tokens}"
        )
    recorded(record, path, "parameters", "tokenizer")
    return record


def attributable_code_revision() -> str:
    """The commit of the code this runs, which a written corpus's record names; code that names none writes none."""
    revision = code_revision(str(REPO_ROOT))
    if revision.startswith("UNRESOLVED"):
        raise CorpusCheckFailed(f"the code this runs is unattributable: {revision}")
    return revision


def write_record(path: Path, record: dict) -> None:
    """Write a record under a temporary name and rename it, so a reader never finds part of one."""
    partial = Path(f"{path}{PARTIAL}")
    partial.write_text(json.dumps(record, indent=1) + "\n")
    os.replace(partial, path)


def commit_corpus(prefix: Path, record: dict) -> None:
    """Give a corpus written under its partial names, every check passed, its final names, its record last."""
    os.replace(bin_path(prefix, PARTIAL), bin_path(prefix))
    os.replace(idx_path(prefix, PARTIAL), idx_path(prefix))
    write_record(provenance_path(prefix), record)


@dataclass(frozen=True)
class CopiedDocuments:
    """The documents ``local`` (its own document indices, in the order to copy) of one parent prefix."""

    prefix: Path
    index: DocumentIndex
    local: np.ndarray


def copy_documents(sources: list[CopiedDocuments], data_file: Path, index_file: Path) -> None:
    """Write each source's documents, source after source in the order given, ids byte for byte, as one corpus."""
    from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder

    builder = IndexedDatasetBuilder(str(data_file), dtype=np.int32)
    for source in sources:
        tokens = token_memmap(bin_path(source.prefix))
        for document in source.local.tolist():
            start, size = int(source.index.starts[document]), int(source.index.sizes[document])
            # An empty document is written as preprocess_data.py writes one: no sequence, not an empty one.
            builder.add_document(tokens[start : start + size], [size] if size else [])
    builder.finalize(str(index_file))


def check_copied_documents(sources: list[CopiedDocuments], index_file: Path, data_file: Path) -> DocumentIndex:
    """The written corpus must hold exactly each source's documents, source after source, in order, byte for byte."""
    out = read_index(index_file, data_file)
    expected = sum(len(source.local) for source in sources)
    if out.docs != expected:
        raise CorpusCheckFailed(f"{index_file}: holds {out.docs} documents, {expected} were to be copied")
    out_tokens, first = token_memmap(data_file), 0
    for source in sources:
        sizes = out.sizes[first : first + len(source.local)]
        differs = np.flatnonzero(sizes != source.index.sizes[source.local])
        if differs.size:
            k, document = first + int(differs[0]), int(source.local[differs[0]])
            raise CorpusCheckFailed(
                f"{index_file}: document {k} is {out.sizes[k]} ids, parent document {document} of {source.prefix} "
                f"is {source.index.sizes[document]}"
            )
        parent_tokens = token_memmap(bin_path(source.prefix))
        for k, document in enumerate(source.local.tolist(), start=first):
            start, size, origin = int(out.starts[k]), int(out.sizes[k]), int(source.index.starts[document])
            if not np.array_equal(out_tokens[start : start + size], parent_tokens[origin : origin + size]):
                raise CorpusCheckFailed(
                    f"{data_file}: document {k} differs from parent document {document} of {source.prefix}"
                )
        first += len(source.local)
    return out


# ---------------------------------------------------------------------------------------------
# Documents of a parent corpus
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParentCheck:
    """One subset's parent check, as a parent-check config states it."""

    config: Path
    config_sha256: str
    row: CorpusRow  # the corpus
    parent: CorpusRow  # the corpus whose documents it holds
    rows_column: str  # the column of the corpus's dataset holding each document's row of the parent's subset


def read_parent_checks(path: Path, subset: str) -> ParentCheck:
    """One subset's parent check from a parent-check config, which is read and refused whole.

    The config holds exactly ``table`` and ``parent_table`` (corpora tables, named relative to the repo root) and
    ``subsets``, which maps a subset of ``table`` to exactly ``parent_subset`` (a tokenize row of ``parent_table``)
    and ``parent_rows_column`` (the column of the subset's dataset that holds, per document, its row of the parent's
    subset). Every entry is checked, whichever subset is asked for. Raises CorpusCheckFailed on a config of another
    shape and on a subset it does not name.
    """
    try:
        loaded = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise CorpusCheckFailed(f"{path}: cannot read a parent-check config: {error}") from error
    config = require_keys(loaded, f"{path}: a parent-check config", PARENT_CONFIG_KEYS, error=CorpusCheckFailed)
    table, rows = _tokenize_rows(config["table"], "table", path)
    parent_table, parents = _tokenize_rows(config["parent_table"], "parent_table", path)
    entries = config["subsets"]
    if not isinstance(entries, dict):
        raise CorpusCheckFailed(f"{path}: subsets must map each subset to its parent")
    checks = {}
    for name, raw in entries.items():
        entry = require_keys(raw, f"{path}: subsets.{name}", PARENT_SUBSET_KEYS, error=CorpusCheckFailed)
        column = entry["parent_rows_column"]
        if not isinstance(column, str) or not column:
            raise CorpusCheckFailed(f"{path}: subsets.{name}.parent_rows_column must name a dataset column")
        if name not in rows:
            raise CorpusCheckFailed(f"{path}: {name} is not a tokenize row of {table}")
        if entry["parent_subset"] not in parents:
            raise CorpusCheckFailed(
                f"{path}: parent_subset {entry['parent_subset']!r} is not a tokenize row of {parent_table}"
            )
        checks[name] = ParentCheck(
            config=path.resolve(),
            config_sha256=file_sha256(path),
            row=rows[name],
            parent=parents[entry["parent_subset"]],
            rows_column=column,
        )
    if subset not in checks:
        raise CorpusCheckFailed(f"{path}: no subset {subset!r}; it lists {sorted(checks)}")
    return checks[subset]


def run_parent_check(check: ParentCheck, data_base: Path = DATA_BASE) -> dict:
    """Check that a corpus holds, in order and byte for byte, the documents of its parent that its dataset names.

    Document ``i`` of the corpus must be document ``rows[i]`` of the parent, ``rows`` being the dataset's
    ``check.rows_column`` at the prepare config's pinned revision (only that column is read); the rows must number
    the corpus's documents, increase strictly and lie inside the parent. The corpus must be one prefix of all its
    rows, and the parent may be sliced. Raises CorpusCheckFailed on the first document that differs
    (``check_copied_documents``) and on input that cannot be checked; the report of a pass records every input.
    """
    row, parent = check.row, check.parent
    scalars = subset_prepare_config(row.config, row.subset)
    revision = scalars.get("revision")
    table = dataset_columns(scalars["dataset"], revision, row.subset, [check.rows_column])
    rows = integer_column(table, check.rows_column)
    if len(rows) != row.docs:
        raise CorpusCheckFailed(f"{row.subset}: {check.rows_column} has {len(rows)} rows, the table says {row.docs}")
    if rows.size and (rows[0] < 0 or rows[-1] >= parent.docs or (np.diff(rows) <= 0).any()):
        raise CorpusCheckFailed(
            f"{row.subset}: {check.rows_column} is not strictly increasing within the parent's {parent.docs} rows"
        )
    held = tokenized_prefixes(row, data_base)
    if len(held) != 1 or held[0].rows != (0, row.docs):
        raise CorpusCheckFailed(
            f"{row.subset}: a corpus checked against a parent is one prefix of all its rows, not "
            f"{[list(entry.rows) for entry in held]}"
        )
    sources = []
    for entry in tokenized_prefixes(parent, data_base):
        beg, end = entry.rows
        local = rows[(rows >= beg) & (rows < end)] - beg
        if local.size:
            index = read_index(idx_path(entry.prefix), bin_path(entry.prefix))
            sources.append(CopiedDocuments(entry.prefix, index, local))
    own = check_copied_documents(sources, idx_path(held[0].prefix), bin_path(held[0].prefix))
    return {
        "subset": row.subset,
        "ok": True,
        "documents": own.docs,
        "tokens": own.tokens,
        "rows_column": check.rows_column,
        "parent": {
            "subset": parent.subset,
            "table": str(parent.table),
            "documents": parent.docs,
            "prefixes": [str(source.prefix) for source in sources],
        },
        "corpus": {"config": str(row.config), "dataset": scalars["dataset"], "revision": revision},
        "prefix": str(held[0].prefix),
        "config": {"path": str(check.config), "sha256": check.config_sha256},
        "code_revision": code_revision(str(REPO_ROOT)),
        "table": str(row.table),
    }


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run a digest check or a parent check; non-zero on any failure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    hashes = commands.add_parser(
        "check-hashes", help="check a tokenized corpus against its digest list, as a digest-check config states it"
    )
    parent = commands.add_parser(
        "check-parent",
        help="check a corpus against the documents of its parent corpus, as a parent-check config states it",
    )
    for command, config_help in (
        (hashes, "the digest-check config: the corpora table and each subset's source"),
        (parent, "the parent-check config: the two corpora tables and each subset's parent"),
    ):
        command.add_argument("--config", type=Path, required=True, help=config_help)
        command.add_argument("--subset", required=True, help="the subset to check")
        command.add_argument("--report-out", type=Path, default=None, help="write the report here as JSON")
        command.add_argument(
            "--data-base", type=Path, default=DATA_BASE, help=f"the corpus roots' base (default: {DATA_BASE})"
        )
    hashes.add_argument(
        "--shard", type=int, default=None, help="the shard to check, for a subset with a digest list per shard"
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "check-hashes":
            report = run_digest_check(read_digest_checks(args.config, args.subset, args.shard), args.data_base)
        else:
            report = run_parent_check(read_parent_checks(args.config, args.subset), args.data_base)
    except (CorpusCheckFailed, ValueError) as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"report: {args.report_out}")
    if args.command == "check-hashes":
        print(
            f"{report['subset']}: {report['rows']:,} digest rows for {report['documents']:,} documents "
            f"(source rows in order: {report['source_rows_in_order']}); EOD {report['eod']['id']}; "
            f"digests from revision {report['digests']['source_revision']}, corpus prepared at "
            f"{report['corpus']['revision']}; mismatches {report['mismatches']}"
        )
    else:
        print(
            f"{report['subset']}: {report['documents']:,} documents are documents of {report['parent']['subset']} "
            f"({report['parent']['documents']:,}) at the rows of {report['rows_column']}, byte for byte, in order"
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
