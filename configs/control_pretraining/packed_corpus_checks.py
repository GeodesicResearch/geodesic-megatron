#!/usr/bin/env python3
# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Check a packed SFT corpus: given ids never occur, every document is one of a reference pack's when one is named,
and the documents are the corpus's source rows when its source checks are stated.

A packed corpus is what ``scripts/data/pack_sft_dataset.py`` writes for a corpora table's ``pack`` row: per shard one
parquet (``corpora_table.packed_parquet_path``) whose rows are packs, each holding ``input_ids``, ``loss_mask`` (one
entry per id, already shifted onto the labels) and ``seq_start_id`` (the offset at which each packed document begins,
the first at 0). A document is the span of a pack from its start to the next document's start, the last one's to the
end of the pack: its ids and its loss mask over that span. The span includes the padding the packer appends to each
document (``pad_document_for_packing``: the tokenizer's EOD with the mask off, up to the next multiple of
``pad-seq-to-mult`` plus one), which is decided by the document's own length and the pack geometry alone, and a pack
holds nothing after its last document. So two packs built by the packer at one tokenizer and geometry hold the same
span for the same conversation, whichever pack it lands in.

The checks, over every pack of every shard, nothing sampled but where said:

* **Containment** (only with a reference). Every document of the candidate must be a document of the reference, ids
  and loss mask alike. Each document is reduced to the 128-bit BLAKE2b of its length (8 bytes), its ids
  (little-endian int64) and its mask (one byte per id); the reference's digests form a set and each candidate document
  is looked up in it. The candidate may hold a document many times (a corpus refilled by repetition), and the
  reference may hold documents the candidate does not.
* **Absent ids.** Each listed id must occur nowhere in the candidate's ids, padding included.
* **Source checks** (only with a ``source`` block). The candidate's source rows are its prepare config's dataset at
  its revision, the config named by its subset, read as ``verify_corpora.py`` reads its columns (``dataset_columns``).
  Each candidate document's render is recovered as ``scripts/data/audit_pack_digests.py`` recovers it
  (``render_ids``): its ids less its trailing pad ids. A document without one fails. Then:

  - *Count parity.* The documents' render lengths must equal the source's length column as multisets, and the column
    must have the table's document count. A dropped, repeated or cut document fails.
  - *Sampled token parity.* A seeded sample of the source's rows is drawn (``sample_rows``). Each row's text column is
    tokenized with the candidate's tokenizer, no special tokens added. Its ``ids_hash`` must be the digest of some
    document's render, so a tokenizer or template that renders a row otherwise fails.
  - *The empty-system rule* (only with ``empty_system_rows``). The prepare drops a message's empty fields, so a
    leading system message of empty content reaches the chat template without content, and a template that takes the
    system block from that content renders none. The text column of such a row still opens with the block, the
    rule's ``leading_text``. The rule's rows are read by content (``empty_system_rows``): the first message is a system
    message with empty or null content, and the row declares no tools. They must number exactly ``rows``. Count
    parity then expects each of them ``tokens`` shorter than its length column, every other row at its length.
    Sampled parity tokenizes their text without the leading text, which it must begin with, and every other row's
    text whole.

Shards are scanned in parallel, a process per shard, one row group at a time. A shard of either corpus that is missing,
unreadable or holds a malformed pack (a column missing or of another type, a null, ``seq_start_id`` not starting at 0
and strictly increasing inside the pack, a mask of another length than the ids) is a failure, never skipped. The
verdict is PASS only when every shard was read, every corpus holds documents and every absent id counts 0; with a
reference, both corpora are packed at one tokenizer and geometry and every candidate document was found; and with
source checks, every document has a render and both parities hold.

The report (JSON, never written over an existing file) holds ``verdict``, the ``failures``, and per corpus and shard
the packs, documents, tokens, loss-bearing tokens and absent-id counts (and per corpus the distinct documents), the
first missing documents and absent-id occurrences with their shard, pack and offset, and its inputs: the config, the
corpora tables and prepare configs with their sha256, each corpus's dataset commit, the parquet paths and the code
revision. Without a reference, ``reference`` and ``containment`` are null. ``source`` holds the source checks'
inputs, the documents without a render, each parity's counts and first mismatches, the sampled rows, and the
rule's leading text, tokens and rows found; it is null without them.

What is checked is a config's statement (YAML; ``source`` and its ``empty_system_rows`` may be left out, every other
key is required)::

    candidate: {table: <corpora table>, subset: <its pack row>}   # tables named relative to the repo root
    reference: {table: <corpora table>, subset: <its pack row>}   # or null: no containment
    absent_token_ids: [500]
    workers: 64                                                   # shards scanned at once
    source:
      pad_token_id: 11            # the id the packer pads a document with
      render_ends_in_pad: false   # whether a row's render itself ends in that id
      length_column: n_tokens     # each source row's render length
      text_column: raw_text       # each source row's render
      sampled_rows: 2000
      seed: 0
      empty_system_rows:
        leading_text: "<|im_start|>system\\n<|im_end|>\\n"   # what the text column holds and the render omits
        tokens: 5
        rows: 313402

Usage (inside the container; as a job through ``corpus_job.sbatch``)::

    python configs/control_pretraining/packed_corpus_checks.py --config <checks.yaml> --report-out <json>

Exit status 0 on PASS, 1 on FAIL or a config that cannot be read, 2 when the report already exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpora_table import (  # noqa: E402
    DATA_BASE,
    PACK_GEOMETRY_KEYS,
    REPO_ROOT,
    Checker,
    CorpusRow,
    corpus_root,
    packed_parquet_path,
    read_corpora_table,
    subset_prepare_config,
)
from corpus_documents import (  # noqa: E402
    EXAMPLES,
    HUB_READ_THREADS,
    CorpusCheckFailed,
    config_files,
    dataset_columns,
    dataset_rows,
    has_column,
    integer_column,
)


if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
from scripts.data.audit_pack_digests import NoRender, beyond_other, ids_digest, ids_hash, render_ids  # noqa: E402
from scripts.data.file_digest import file_sha256  # noqa: E402
from scripts.data.packed_parquet import MalformedShard, iter_documents  # noqa: E402
from scripts.data.prepare_revisions import tokenizer_load_path, tokenizer_reference, tokenizer_revision  # noqa: E402
from scripts.mapping_keys import require_keys  # noqa: E402
from scripts.mapping_values import require_bool, require_int, require_string  # noqa: E402
from scripts.telemetry.code_revision import code_revision  # noqa: E402
from scripts.telemetry.gate_outcome import FAIL, PASS  # noqa: E402
from scripts.token_ids import require_token_id, require_token_id_list  # noqa: E402


CONFIG_KEYS = frozenset({"candidate", "reference", "absent_token_ids", "workers"})
OPTIONAL_CONFIG_KEYS = frozenset({"source"})
CORPUS_KEYS = frozenset({"table", "subset"})
SOURCE_KEYS = frozenset({"pad_token_id", "render_ends_in_pad", "length_column", "text_column", "sampled_rows", "seed"})
OPTIONAL_SOURCE_KEYS = frozenset({"empty_system_rows"})
EMPTY_SYSTEM_KEYS = frozenset({"leading_text", "tokens", "rows"})
# The chat columns the empty-system rule reads, each as the leaves it needs.
EMPTY_SYSTEM_COLUMNS = ("messages.list.element.role", "messages.list.element.content", "tools.list.element.type")
NO_RENDER = -1  # the render length a scan records for a document that has no render
# The prepare-config scalars both corpora must share for their packed documents to be comparable.
PACKING_SCALARS = ("tokenizer", *PACK_GEOMETRY_KEYS)
DIGEST_BYTES = 16
# Where a document sits: its pack (the row of its shard's parquet), its index in the pack, its offset and length.
LOCATION = np.dtype([("pack", np.int64), ("document", np.int64), ("start", np.int64), ("length", np.int64)])


class PackCheckConfigError(Exception):
    """A pack-check config that cannot be read, or that names a corpus other than a packed one."""


@dataclass(frozen=True)
class PackedCorpus:
    """One corpus of the check: a ``pack`` row of a corpora table, and its shards' parquet paths."""

    table: Path
    row: CorpusRow
    scalars: dict  # its prepare config as the prepare of its subset reads it (subset_prepare_config)
    root: Path
    shards: tuple[tuple[str, Path], ...]  # (shard name, parquet); the name is "" for an unsharded corpus

    def inputs(self) -> dict:
        """What the corpus was read from, as the report records it: its dataset commit is ``None`` when unpinned."""
        return {
            "table": str(self.table),
            "table_sha256": file_sha256(self.table),
            "subset": self.row.subset,
            "prepare_config": str(self.row.config),
            "prepare_config_sha256": file_sha256(self.row.config),
            "dataset": self.scalars["dataset"],
            "revision": self.scalars.get("revision"),
            **{key: self.scalars[key] for key in PACKING_SCALARS},
            "root": str(self.root),
        }


@dataclass(frozen=True)
class EmptySystemRows:
    """The rule for rows whose first message is a system message with empty (or null) content and that declare no
    tools: the prepare drops an empty field (``pipeline/data/records.py``), and a chat template that takes a leading
    system message's block from its content then renders no block, where the text column opens with
    ``leading_text`` (``tokens`` tokens). The source holds exactly ``rows`` such rows."""

    leading_text: str
    tokens: int
    rows: int


@dataclass(frozen=True)
class SourceChecks:
    """The checks of the candidate against its own source rows (its prepare config's dataset, revision and subset):
    how a packed document's render is recovered (``render_ids``), the column holding each row's render length, the
    column holding each row's render text, the sample of rows whose text is tokenized, and the empty-system rule
    (None: no row is rendered otherwise than its text column)."""

    pad_token_id: int
    render_ends_in_pad: bool
    length_column: str
    text_column: str
    sampled_rows: int
    seed: int
    empty_system: EmptySystemRows | None


@dataclass(frozen=True)
class PackCheckConfig:
    """A pack-check config as read: the candidate, the reference (None: no containment), the absent ids, the number
    of shards scanned at once and the source checks (None: none)."""

    path: Path
    sha256: str
    candidate: PackedCorpus
    reference: PackedCorpus | None
    absent_ids: tuple[int, ...]
    workers: int
    source: SourceChecks | None

    def corpora(self) -> dict[str, PackedCorpus]:
        """The corpora the checks scan, by side: the candidate, and the reference when there is one."""
        return {"candidate": self.candidate} | ({} if self.reference is None else {"reference": self.reference})


def packed_corpus(entry: object, where: str, data_base: Path) -> PackedCorpus:
    """The corpus a config entry ``{table, subset}`` names: a ``pack`` row of the table, its shards under its root in
    ``data_base`` (``corpus_root``) at the path its prepare config's tokenizer and geometry give
    (``packed_parquet_path``)."""
    spec = require_keys(entry, where, CORPUS_KEYS, error=PackCheckConfigError)
    table = REPO_ROOT / require_string(spec["table"], f"{where}.table", error=PackCheckConfigError)
    subset = require_string(spec["subset"], f"{where}.subset", error=PackCheckConfigError)
    if not table.is_file():
        raise PackCheckConfigError(f"{where}.table: no corpora table at {table}")
    try:
        (row,) = read_corpora_table(table, "all", [subset])
        scalars = subset_prepare_config(row.config, row.subset)
    except (OSError, ValueError) as error:
        raise PackCheckConfigError(f"{where}: {error}") from error
    if row.kind != "pack":
        raise PackCheckConfigError(f"{where}: {subset} is a {row.kind} row of {table}, not a pack")
    root = corpus_root(scalars["dataset"], row.subset, data_base)
    names = row.shard_names or [""]
    shards = tuple((name, packed_parquet_path(root / name, scalars)) for name in names)
    return PackedCorpus(table=table, row=row, scalars=scalars, root=root, shards=shards)


def empty_system_rule(entry: object, where: str) -> EmptySystemRows:
    """The empty-system rule a ``source`` block's ``empty_system_rows`` states, with exactly ``EMPTY_SYSTEM_KEYS``."""
    spec = require_keys(entry, where, EMPTY_SYSTEM_KEYS, error=PackCheckConfigError)
    return EmptySystemRows(
        leading_text=require_string(spec["leading_text"], f"{where}.leading_text", error=PackCheckConfigError),
        tokens=require_int(spec["tokens"], f"{where}.tokens", 1, error=PackCheckConfigError),
        rows=require_int(spec["rows"], f"{where}.rows", 0, error=PackCheckConfigError),
    )


def source_checks(entry: object, where: str) -> SourceChecks:
    """The source checks a config's ``source`` block states, with the keys ``SOURCE_KEYS`` and optionally
    ``empty_system_rows`` (``empty_system_rule``)."""
    spec = require_keys(entry, where, SOURCE_KEYS, OPTIONAL_SOURCE_KEYS, error=PackCheckConfigError)
    rule = spec.get("empty_system_rows")
    return SourceChecks(
        pad_token_id=require_token_id(spec["pad_token_id"], f"{where}.pad_token_id", error=PackCheckConfigError),
        render_ends_in_pad=require_bool(
            spec["render_ends_in_pad"], f"{where}.render_ends_in_pad", error=PackCheckConfigError
        ),
        length_column=require_string(spec["length_column"], f"{where}.length_column", error=PackCheckConfigError),
        text_column=require_string(spec["text_column"], f"{where}.text_column", error=PackCheckConfigError),
        sampled_rows=require_int(spec["sampled_rows"], f"{where}.sampled_rows", 1, error=PackCheckConfigError),
        seed=require_int(spec["seed"], f"{where}.seed", 0, error=PackCheckConfigError),
        empty_system=None if rule is None else empty_system_rule(rule, f"{where}.empty_system_rows"),
    )


def read_pack_checks(path: Path, data_base: Path) -> PackCheckConfig:
    """A pack-check config, read and refused whole: exactly ``candidate`` (``{table, subset}``), ``reference`` (the
    same, or null), ``absent_token_ids`` (distinct ids, possibly none) and ``workers`` (at least 1), and optionally
    ``source`` (``source_checks``). Raises PackCheckConfigError."""
    try:
        loaded = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise PackCheckConfigError(f"{path}: cannot read a pack-check config: {error}") from error
    config = require_keys(
        loaded, f"{path}: a pack-check config", CONFIG_KEYS, OPTIONAL_CONFIG_KEYS, error=PackCheckConfigError
    )
    reference = config["reference"]
    return PackCheckConfig(
        path=path.resolve(),
        sha256=file_sha256(path),
        candidate=packed_corpus(config["candidate"], f"{path}: candidate", data_base),
        reference=None if reference is None else packed_corpus(reference, f"{path}: reference", data_base),
        absent_ids=require_token_id_list(
            config["absent_token_ids"], f"{path}: absent_token_ids", allow_empty=True, error=PackCheckConfigError
        ),
        workers=require_int(config["workers"], f"{path}: workers", 1, error=PackCheckConfigError),
        source=source_checks(config["source"], f"{path}: source") if "source" in config else None,
    )


# ---------------------------------------------------------------------------------------------
# Scanning one shard
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShardScan:
    """What a scan of one shard found. ``error`` names why it could not be read whole; the rest is then empty."""

    error: str | None
    packs: int
    tokens: int
    loss_tokens: int
    digests: bytes  # DIGEST_BYTES per document, in the order the documents are stored
    locations: np.ndarray  # LOCATION per document, in the same order
    absent_counts: tuple[int, ...]  # per absent id, its occurrences in the shard's ids
    absent_examples: tuple[dict, ...]  # the first occurrences, at most EXAMPLES
    # With source checks, per document in the same order: its render's length (NO_RENDER for a document without one)
    # and its render's ``ids_digest`` as a little-endian int64 (0 without one); otherwise empty.
    render_lengths: np.ndarray
    render_digests: np.ndarray
    no_render_examples: tuple[dict, ...]  # the first documents without a render, at most EXAMPLES


def failed_scan(error: str, absent_ids: tuple[int, ...]) -> ShardScan:
    """The scan of a shard that could not be read whole."""
    empty = np.empty(0, dtype=np.int64)
    return ShardScan(error, 0, 0, 0, b"", np.empty(0, dtype=LOCATION), (0,) * len(absent_ids), (), empty, empty, ())


def document_digest(ids: np.ndarray, mask: np.ndarray) -> bytes:
    """The 128-bit BLAKE2b of one packed document: its length (8 bytes, little-endian), its ids (contiguous
    little-endian int64) and its loss mask (contiguous, one byte per id)."""
    digest = hashlib.blake2b(digest_size=DIGEST_BYTES)
    digest.update(len(ids).to_bytes(8, "little"))
    digest.update(ids)
    digest.update(mask)
    return digest.digest()


def scan_shard(parquet: Path, absent_ids: tuple[int, ...], source: SourceChecks | None) -> ShardScan:
    """Read one shard's parquet one row group at a time and return its documents' digests and locations, its totals
    and its absent-id counts, and with ``source`` each document's render (``render_ids``); a shard that cannot be read
    whole returns the reason instead (``failed_scan``)."""
    import pyarrow as pa

    digests, locations, examples = [], [], []
    render_lengths, render_digests, no_render = [], [], []
    counts = [0] * len(absent_ids)
    packs = tokens = loss_tokens = 0
    try:
        for found in iter_documents(parquet, "<i8", with_mask=True):
            packs, tokens = found.pack + 1, tokens + found.length
            loss_tokens += int(np.count_nonzero(found.mask))
            locations.append((found.pack, found.document, found.start, found.length))
            digests.append(document_digest(found.ids, found.mask))
            if source is not None:
                try:
                    render = render_ids(found.ids, source.pad_token_id, source.render_ends_in_pad)
                except NoRender as problem:
                    render_lengths.append(NO_RENDER)
                    render_digests.append(bytes(8))
                    if len(no_render) < EXAMPLES:
                        no_render.append(dict(zip(LOCATION.names, locations[-1])) | {"reason": str(problem)})
                else:
                    render_lengths.append(len(render))
                    render_digests.append(ids_digest(render))
            for index, token in enumerate(absent_ids):
                hits = np.flatnonzero(found.ids == token)
                counts[index] += len(hits)
                for position in hits[: max(EXAMPLES - len(examples), 0)].tolist():
                    examples.append(
                        {
                            "token_id": token,
                            "pack": found.pack,
                            "document": found.document,
                            "offset": found.start + position,
                        }
                    )
    except (OSError, pa.ArrowException, MalformedShard) as error:
        return failed_scan(f"{parquet}: {error}", absent_ids)
    return ShardScan(
        error=None,
        packs=packs,
        tokens=tokens,
        loss_tokens=loss_tokens,
        digests=b"".join(digests),
        locations=np.array(locations, dtype=LOCATION),
        absent_counts=tuple(counts),
        absent_examples=tuple(examples),
        render_lengths=np.array(render_lengths, dtype=np.int64),
        render_digests=np.frombuffer(b"".join(render_digests), dtype="<i8"),
        no_render_examples=tuple(no_render),
    )


def split_digests(blob: bytes) -> list[bytes]:
    """A scan's digests, one per document."""
    return [blob[i : i + DIGEST_BYTES] for i in range(0, len(blob), DIGEST_BYTES)]


# ---------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------


def scan_corpora(config: PackCheckConfig) -> dict[str, list[ShardScan]]:
    """Scan every shard of every corpus of the config, ``config.workers`` at a time, each in a process of its own,
    the candidate's with its source checks' render recovery; per corpus, the scans in shard order."""
    sides = config.corpora()
    tasks = [(side, name, parquet) for side, corpus in sides.items() for name, parquet in corpus.shards]
    scans: dict[str, list[ShardScan]] = {side: [] for side in sides}
    # Spawned, not forked: a forked child inherits whatever threads the parent holds (pyarrow's pool among them).
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=config.workers, mp_context=context) as pool:
        results = pool.map(
            scan_shard,
            [task[2] for task in tasks],
            [config.absent_ids] * len(tasks),
            [config.source if task[0] == "candidate" else None for task in tasks],
        )
        for (side, name, parquet), scan in zip(tasks, results):
            scans[side].append(scan)
            state = scan.error or f"{scan.packs:,} packs, {len(scan.locations):,} documents, {scan.tokens:,} tokens"
            print(f"{side} {name or parquet}: {state}", flush=True)
    return scans


def absent_counts(absent_ids: tuple[int, ...], counts: list[int]) -> dict[str, int]:
    """Absent-id counts keyed by the id, as the report states them."""
    return {str(token): count for token, count in zip(absent_ids, counts)}


def corpus_report(corpus: PackedCorpus, scans: list[ShardScan], absent_ids: tuple[int, ...], distinct: int) -> dict:
    """One corpus's part of the report: its inputs, each shard's counts, and its totals over the shards read."""
    shards = [
        {
            "shard": name,
            "parquet": str(parquet),
            "error": scan.error,
            "packs": scan.packs,
            "documents": len(scan.locations),
            "tokens": scan.tokens,
            "loss_tokens": scan.loss_tokens,
            "absent_id_counts": absent_counts(absent_ids, list(scan.absent_counts)),
        }
        for (name, parquet), scan in zip(corpus.shards, scans)
    ]
    totals = {key: sum(shard[key] for shard in shards) for key in ("packs", "documents", "tokens", "loss_tokens")}
    counts = [sum(scan.absent_counts[index] for scan in scans) for index in range(len(absent_ids))]
    return {
        **corpus.inputs(),
        "shards": shards,
        "totals": {**totals, "distinct_documents": distinct, "absent_id_counts": absent_counts(absent_ids, counts)},
    }


def digest_set(scans: list[ShardScan]) -> set[bytes]:
    """The distinct document digests of one corpus's scans."""
    return {digest for scan in scans for digest in split_digests(scan.digests)}


@dataclass(frozen=True)
class Containment:
    """How the candidate's documents stand against the reference's."""

    missing: int  # candidate documents, counted with their repeats, that are not reference documents
    examples: list[dict]  # the first of them, at most EXAMPLES, in shard and pack order


def containment(candidate: PackedCorpus, candidate_scans: list[ShardScan], known: set[bytes]) -> Containment:
    """Look every candidate document up among ``known``, the reference's document digests."""
    missing, examples = 0, []
    for (name, parquet), scan in zip(candidate.shards, candidate_scans):
        for digest, (pack, document, start, length) in zip(split_digests(scan.digests), scan.locations.tolist()):
            if digest in known:
                continue
            missing += 1
            if len(examples) < EXAMPLES:
                examples.append(
                    {
                        "shard": name,
                        "parquet": str(parquet),
                        "pack": pack,
                        "document": document,
                        "start": start,
                        "length": length,
                        "digest": digest.hex(),
                    }
                )
    return Containment(missing, examples)


# ---------------------------------------------------------------------------------------------
# The source checks
# ---------------------------------------------------------------------------------------------


def count_parity(
    corpus: PackedCorpus, scans: list[ShardScan], column: str, lengths: np.ndarray, checker: Checker
) -> dict:
    """Compare the render lengths of the packed documents with the source's length column as multisets: a length the
    column holds ``k`` times must be the render length of exactly ``k`` documents. Records each failure on
    ``checker`` and returns the report's section."""
    rendered = [scan.render_lengths != NO_RENDER for scan in scans]
    packed_lengths = np.concatenate([scan.render_lengths[kept] for scan, kept in zip(scans, rendered)])
    locations = np.concatenate([scan.locations[kept] for scan, kept in zip(scans, rendered)])
    shard_of = np.concatenate([np.full(np.count_nonzero(kept), index) for index, kept in enumerate(rendered)])
    order = np.argsort(packed_lengths, kind="stable")
    packed_sorted, column_sorted = packed_lengths[order], np.sort(lengths)
    extra = beyond_other(packed_sorted, column_sorted).mask
    missing = beyond_other(column_sorted, packed_sorted).mask
    extra_examples = [
        {
            "shard": corpus.shards[shard_of[index]][0],
            **dict(zip(LOCATION.names, locations[index].tolist())),
            "render_length": int(packed_lengths[index]),
        }
        for index in np.sort(order[extra])[:EXAMPLES]
    ]
    missing_rows = np.flatnonzero(np.isin(lengths, column_sorted[missing]))
    checker.expect(
        len(packed_lengths) == len(lengths),
        f"packed documents with a render: {len(packed_lengths):,}, rows of {column}: {len(lengths):,}",
    )
    checker.expect(
        not extra.any(),
        f"packed documents whose render length is beyond {column}'s count of it: {np.count_nonzero(extra):,}",
    )
    checker.expect(
        not missing.any(), f"rows of {column} with no packed document of their length: {np.count_nonzero(missing):,}"
    )
    return {
        "column": column,
        "rows": len(lengths),
        "documents": len(packed_lengths),
        "column_total": int(lengths.sum()),
        "render_tokens": int(packed_lengths.sum()),
        "extra_documents": {"count": int(np.count_nonzero(extra)), "examples": extra_examples},
        "missing_rows": {
            "count": int(np.count_nonzero(missing)),
            "examples": [{"row": int(row), "length": int(lengths[row])} for row in missing_rows[:EXAMPLES]],
        },
    }


def empty_system_mask(source, name: str) -> np.ndarray:
    """Per row of one parquet file of a chat dataset: whether its first message is a system message whose content is
    empty or null and it declares no tools. Only the ``EMPTY_SYSTEM_COLUMNS`` leaves are read."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(source, pre_buffer=True)
    missing = [column for column in EMPTY_SYSTEM_COLUMNS if not has_column(parquet, column)]
    if missing:
        raise CorpusCheckFailed(f"{name} has no column {missing}; it has {parquet.schema_arrow.names}")
    table = parquet.read(columns=list(EMPTY_SYSTEM_COLUMNS))
    messages = table.column("messages").combine_chunks()
    counts = pc.fill_null(pc.list_value_length(messages), 0).to_numpy(zero_copy_only=False)
    flat = pc.list_flatten(messages)
    firsts = np.searchsorted(pc.list_parent_indices(messages).to_numpy(), np.arange(len(messages)), side="left")
    system = pc.fill_null(pc.equal(pc.struct_field(flat, "role"), "system"), False).to_numpy(zero_copy_only=False)
    empty = pc.fill_null(pc.equal(pc.utf8_length(pc.struct_field(flat, "content")), 0), True)
    empty = empty.to_numpy(zero_copy_only=False)
    tools = pc.fill_null(pc.list_value_length(table.column("tools")), 0).to_numpy(zero_copy_only=False)
    rule = np.zeros(len(messages), dtype=bool)
    has_messages = counts > 0
    rule[has_messages] = system[firsts[has_messages]] & empty[firsts[has_messages]]
    return rule & (tools == 0)


def empty_system_rows(scalars: dict, config: str) -> np.ndarray:
    """``empty_system_mask`` over every row of a dataset config's train split (``config_files``), in its row order."""
    files = config_files(scalars["dataset"], scalars.get("revision"), config)
    with ThreadPoolExecutor(HUB_READ_THREADS) as pool:
        masks = list(pool.map(lambda file: file.read(lambda source: empty_system_mask(source, file.name)), files))
    return np.concatenate(masks) if masks else np.zeros(0, dtype=bool)


def sample_rows(rows: int, sampled: int, seed: int) -> np.ndarray:
    """The rows a sample draws: ``sampled`` distinct rows of ``rows``, drawn by ``numpy.random.default_rng(seed)``,
    ascending."""
    return np.sort(np.random.default_rng(seed).choice(rows, size=sampled, replace=False))


def candidate_tokenizer(corpus: PackedCorpus):
    """The Hugging Face tokenizer the corpus's prepare config names, loaded from ``tokenizer_load_path``: at the commit
    the config pins, or as the name loads now when it pins none."""
    from transformers import AutoTokenizer

    revision = tokenizer_revision(corpus.scalars, str(corpus.row.config))
    return AutoTokenizer.from_pretrained(
        tokenizer_load_path(tokenizer_reference(corpus.scalars["tokenizer"], revision))
    )


def sampled_parity(
    corpus: PackedCorpus,
    source: SourceChecks,
    scans: list[ShardScan],
    lengths: np.ndarray,
    rule_rows: np.ndarray,
    checker: Checker,
) -> dict:
    """Tokenize the text of a seeded sample of the source's rows with the corpus's tokenizer (no special tokens added)
    and look each one's ``ids_hash`` up among the packed documents' renders. A row of ``rule_rows`` (the empty-system
    rule's) is tokenized without the rule's leading text, which its text must begin with. Records each failure on
    ``checker`` and returns the report's section."""
    report = {
        "text_column": source.text_column,
        "seed": source.seed,
        "rows": [],
        "rule_rows": 0,
        "found": 0,
        "missing": None,
    }
    if not checker.expect(
        source.sampled_rows <= len(lengths),
        f"the sample of {source.sampled_rows:,} rows is larger than {source.length_column}'s {len(lengths):,} rows",
    ):
        return report
    rows = sample_rows(len(lengths), source.sampled_rows, source.seed)
    scalars = corpus.scalars
    texts = dataset_rows(scalars["dataset"], scalars.get("revision"), corpus.row.subset, source.text_column, rows)
    tokenizer = candidate_tokenizer(corpus)
    rule = source.empty_system
    if rule is not None:
        leading = len(tokenizer(rule.leading_text, add_special_tokens=False)["input_ids"])
        checker.expect(
            leading == rule.tokens, f"the leading text tokenizes to {leading} tokens, the config says {rule.tokens}"
        )
        sampled_rule = rule_rows[rows]
        unled = [i for i in np.flatnonzero(sampled_rule) if not texts[i].startswith(rule.leading_text)]
        checker.expect(not unled, f"sampled rule rows whose text does not begin with the leading text: {len(unled):,}")
        texts = [
            text[len(rule.leading_text) :] if ruled and text.startswith(rule.leading_text) else text
            for text, ruled in zip(texts, sampled_rule)
        ]
        report["rule_rows"] = int(np.count_nonzero(sampled_rule))
    ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    digests = np.array([ids_hash(row_ids) for row_ids in ids], dtype=np.int64)
    packed = np.concatenate([scan.render_digests[scan.render_lengths != NO_RENDER] for scan in scans])
    found = np.isin(digests, packed)
    missing = np.flatnonzero(~found)
    checker.expect(
        not missing.size, f"sampled rows that tokenize to no render the pack holds: {missing.size:,} of {len(rows):,}"
    )
    report.update(
        rows=rows.tolist(),
        found=int(np.count_nonzero(found)),
        missing={
            "count": int(missing.size),
            "examples": [
                {"row": int(rows[index]), "render_length": len(ids[index]), "length_column": int(lengths[rows[index]])}
                for index in missing[:EXAMPLES]
            ],
        },
    )
    return report


def source_report(corpus: PackedCorpus, source: SourceChecks, scans: list[ShardScan], checker: Checker) -> dict:
    """Run the source checks on the candidate's scans: every document must have a render, then count parity
    (``count_parity``) and sampled token parity (``sampled_parity``), which are skipped when a shard could not be read
    whole. Records each failure on ``checker`` and returns the report's section."""
    scalars = corpus.scalars
    refused = sum(int(np.count_nonzero(scan.render_lengths == NO_RENDER)) for scan in scans)
    examples = [
        {"shard": name, **example}
        for (name, _), scan in zip(corpus.shards, scans)
        for example in scan.no_render_examples
    ][:EXAMPLES]
    if refused:
        checker.expect(False, f"packed documents with no render: {refused:,}, the first at {examples[0]}")
    report = {
        "dataset": scalars["dataset"],
        "revision": scalars.get("revision"),
        "config": corpus.row.subset,
        "tokenizer": scalars["tokenizer"],
        "tokenizer_revision": tokenizer_revision(scalars, str(corpus.row.config)),
        "pad_token_id": source.pad_token_id,
        "render_ends_in_pad": source.render_ends_in_pad,
        "refused_documents": {"count": refused, "examples": examples},
        "count_parity": None,
        "sampled_parity": None,
        "error": None,
    }
    if any(scan.error for scan in scans):
        checker.expect(False, "the pack was not compared with its source, because a shard could not be read whole")
        return report
    column = source.length_column
    try:
        lengths = integer_column(
            dataset_columns(scalars["dataset"], scalars.get("revision"), corpus.row.subset, [column]), column
        )
        checker.expect(
            len(lengths) == corpus.row.docs, f"{column} has {len(lengths):,} rows, the table says {corpus.row.docs:,}"
        )
        rule = source.empty_system
        rule_rows = np.zeros(len(lengths), dtype=bool)
        if rule is not None:
            rule_rows = empty_system_rows(scalars, corpus.row.subset)
            if len(rule_rows) != len(lengths):
                raise CorpusCheckFailed(f"the rule read {len(rule_rows):,} rows, {column} has {len(lengths):,}")
            found = int(np.count_nonzero(rule_rows))
            checker.expect(
                found == rule.rows,
                f"rows whose first message is an empty system message and that declare no tools: {found:,}, "
                f"the config says {rule.rows:,}",
            )
        expected = lengths - (rule.tokens if rule is not None else 0) * rule_rows
        report["count_parity"] = count_parity(corpus, scans, column, expected, checker)
        report["sampled_parity"] = sampled_parity(corpus, source, scans, lengths, rule_rows, checker)
        if rule is not None:
            report["empty_system_rows"] = {
                "leading_text": rule.leading_text,
                "tokens": rule.tokens,
                "rows": found,
                "sampled": report["sampled_parity"]["rule_rows"],
            }
    except (CorpusCheckFailed, OSError, ValueError) as error:
        checker.expect(False, f"the source checks could not run: {error}")
        report["error"] = str(error)
    return report


def run_pack_checks(config: PackCheckConfig) -> dict:
    """Run the checks over every shard of every corpus of the config and return the report, whose ``verdict`` is PASS
    only when nothing failed."""
    checker = Checker()
    candidate, reference = config.candidate, config.reference
    if reference is not None:
        for key in PACKING_SCALARS:
            checker.expect(
                candidate.scalars[key] == reference.scalars[key],
                f"the candidate is packed at {key}={candidate.scalars[key]!r}, "
                f"the reference at {reference.scalars[key]!r}",
            )
    scans = scan_corpora(config)
    for side, corpus in config.corpora().items():
        for (name, _), scan in zip(corpus.shards, scans[side]):
            checker.expect(scan.error is None, f"{side} shard {name or corpus.root}: {scan.error}")
    digests = {side: digest_set(scans[side]) for side in scans}
    found = None if reference is None else containment(candidate, scans["candidate"], digests["reference"])
    report = {
        side: corpus_report(corpus, scans[side], config.absent_ids, len(digests[side]))
        for side, corpus in config.corpora().items()
    }
    for side in report:
        checker.expect(report[side]["totals"]["documents"] > 0, f"the {side} holds no documents")
    if found is not None:
        checker.expect(
            found.missing == 0, f"candidate documents that are not documents of the reference: {found.missing:,}"
        )
    counts = report["candidate"]["totals"]["absent_id_counts"]
    for token, count in counts.items():
        checker.expect(count == 0, f"occurrences of token id {token} in the candidate's ids: {count:,}")
    absent_examples = [
        {"shard": name, **example}
        for (name, _), scan in zip(candidate.shards, scans["candidate"])
        for example in scan.absent_examples
    ][:EXAMPLES]
    source = None if config.source is None else source_report(candidate, config.source, scans["candidate"], checker)
    return {
        "verdict": FAIL if checker.failures else PASS,
        "failures": checker.failures,
        "config": {"path": str(config.path), "sha256": config.sha256},
        "code_revision": code_revision(str(REPO_ROOT)),
        "absent_token_ids": list(config.absent_ids),
        "containment": None
        if found is None
        else {
            "candidate_documents": report["candidate"]["totals"]["documents"],
            "missing_documents": found.missing,
            "missing_examples": found.examples,
        },
        "absent_ids": {"counts": counts, "examples": absent_examples},
        "source": source,
        "reference": None,
        **report,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the checks a pack-check config states, write the report and return 0 on PASS, 1 on FAIL."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="the pack-check config: the corpora and the ids")
    parser.add_argument(
        "--report-out", type=Path, required=True, help="write the report here as JSON; an existing file is refused"
    )
    parser.add_argument(
        "--data-base", type=Path, default=DATA_BASE, help=f"the corpus roots' base (default: {DATA_BASE})"
    )
    args = parser.parse_args(argv)
    if args.report_out.exists():
        parser.error(f"{args.report_out} exists")
    try:
        config = read_pack_checks(args.config, args.data_base)
    except PackCheckConfigError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    report = run_pack_checks(config)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    with args.report_out.open("x") as out:
        json.dump(report, out, indent=1)
        out.write("\n")
    for side in config.corpora():
        totals = report[side]["totals"]
        print(
            f"{side} {report[side]['subset']}: {totals['packs']:,} packs, {totals['documents']:,} documents "
            f"({totals['distinct_documents']:,} distinct), {totals['tokens']:,} tokens, "
            f"{totals['loss_tokens']:,} loss-bearing"
        )
    if report["containment"] is not None:
        print(f"candidate documents not in the reference: {report['containment']['missing_documents']:,}")
    print(f"absent-id counts in the candidate: {report['absent_ids']['counts']}")
    source = report["source"]
    if source is not None:
        print(f"documents with no render: {source['refused_documents']['count']:,}")
        if source["count_parity"] is not None:
            parity = source["count_parity"]
            print(
                f"count parity: {parity['documents']:,} documents, {parity['rows']:,} rows, "
                f"{parity['extra_documents']['count']:,} extra, {parity['missing_rows']['count']:,} missing"
            )
        if source["sampled_parity"] is not None and source["sampled_parity"]["missing"] is not None:
            sampled = source["sampled_parity"]
            print(f"sampled parity: {sampled['found']:,} of {len(sampled['rows']):,} sampled rows found")
    print(f"report: {args.report_out}")
    for failure in report["failures"]:
        print(f"  - {failure}", file=sys.stderr)
    print(f"verdict: {report['verdict']}")
    return 0 if report["verdict"] == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
