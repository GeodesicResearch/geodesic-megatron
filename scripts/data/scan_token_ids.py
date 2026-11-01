#!/usr/bin/env python3
"""Find the documents of a training run's tokenized corpora that hold any of a set of token ids.

A continual pretraining from an NVIDIA ``*-Base-BF16`` checkpoint must read no token whose embedding row in
that checkpoint is zero (CLAUDE.md, "Tokenizer choice for Base CPT"). ``filter_zero_emb_docs.py`` screens a
corpus's text before it is tokenized. This tool checks corpora that are already tokenized, such as the shared
ClimbMix shards, as the run reads them: it takes the run's training config, reads its blend through the
``base_config`` chain, and scans the ``.bin`` token stream of every corpus the blend names. Each hit is mapped
to its document through Megatron's own index reader, so the report names the documents to remove.

    python scripts/data/scan_token_ids.py --config <training yaml> \
        --token-ids /projects/a5k/public/data/nano_base_zero_emb_ids.json --report-out <report.json> --workers 32

The id file holds one integer per line (``extract_base_zero_emb_ids.py`` writes it). The report records the
config and its sha256 (over the config and every config of its ``base_config`` chain), the ids, the code revision, and
per corpus the tokens scanned, the hits per id and every document that holds one. Exit status 0 means that no corpus
holds any of the ids, 1 that one does, and 2 that the scan itself failed (its traceback is printed and no report is
written), so a wrapper can tell a contaminated corpus from a crashed scan. Run it inside the container
(``pipeline_env_exec.sh``): the index reader is Megatron's.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


_REPO_ROOT = str(Path(__file__).resolve().parents[2])
# Run as a script, only scripts/data/ is on sys.path; the repo root makes the shared modules importable.
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from scripts.telemetry.code_revision import code_revision  # noqa: E402
from scripts.telemetry.gate_outcome import FAIL, NOT_EVALUATED, PASS, exit_status  # noqa: E402
from scripts.token_ids import read_token_id_file  # noqa: E402
from scripts.training.config_compose import composition_sha256, load_composed_yaml  # noqa: E402


# Tokens read per task: 512 MiB of int32, so a worker holds about 1 GiB with its mask.
CHUNK_TOKENS = 1 << 27

# Exit statuses, the pre-registered gates' (``gate_outcome``): a corpus that holds an id fails, and a scan that could
# not run is never mistaken for either verdict. A Python process that dies on an uncaught exception exits 1, the status
# of a hit, so `run` turns every failure into its own status; argparse's usage errors already exit 2.
EXIT_CLEAN, EXIT_HITS, EXIT_FAILED = (exit_status([outcome]) for outcome in (PASS, FAIL, NOT_EVALUATED))


def blend_prefixes(config: Path) -> list[str]:
    """The corpus prefixes of a training config's ``dataset.data_path``, weighted or not, read through its
    ``base_config`` chain as the launcher reads it. Raises ValueError when the config has no ``dataset.data_path``."""
    # Megatron is imported where it is used: the spawned scan workers import this module, need only numpy, and
    # would otherwise each spend seconds importing torch.
    from megatron.core.datasets.utils import get_blend_from_list

    data_path = load_composed_yaml(config).get("dataset", {}).get("data_path")
    if not data_path:
        raise ValueError(f"{config}: no dataset.data_path to scan")
    prefixes, _ = get_blend_from_list([str(item) for item in data_path])
    return list(prefixes)


def scan_chunk(bin_path: str, dtype: str, start: int, stop: int, token_ids: tuple[int, ...]) -> np.ndarray:
    """The positions in ``[start, stop)`` of a ``.bin`` token stream that hold any of ``token_ids``, which the
    stream's dtype can all hold."""
    stream_dtype = np.dtype(dtype)
    tokens = np.memmap(
        bin_path, dtype=stream_dtype, mode="r", offset=start * stream_dtype.itemsize, shape=(stop - start,)
    )
    return np.flatnonzero(np.isin(tokens, np.asarray(token_ids, dtype=stream_dtype))).astype(np.int64) + start


@dataclass(frozen=True)
class CorpusScan:
    """One corpus's scan: the tokens it holds, the hits per id, every document holding one, and the ids that its
    token dtype cannot hold (they cannot occur in it, so they were not looked for)."""

    prefix: str
    tokens_scanned: int
    documents: int
    hits_by_id: dict[int, int]
    documents_with_hits: list[int]
    ids_outside_dtype: list[int]


def scan_corpus(prefix: str, token_ids: frozenset[int], chunk_tokens: int, executor) -> CorpusScan:
    """Scan every token of the corpus at ``prefix`` (its ``.idx`` and ``.bin``) for ``token_ids``, ``chunk_tokens``
    per task on ``executor``, and map each hit to its document. Raises ValueError when the ``.bin`` size is not the
    token count its index gives."""
    from megatron.core.datasets.indexed_dataset import _IndexReader  # imported here, as in blend_prefixes

    index = _IndexReader(f"{prefix}.idx", multimodal=False)
    tokens = int(index.sequence_lengths.sum(dtype=np.int64))
    documents = index.document_indices.shape[0] - 1
    bin_path = f"{prefix}.bin"
    if Path(bin_path).stat().st_size != tokens * index.dtype_size:
        raise ValueError(f"{bin_path}: {Path(bin_path).stat().st_size} bytes, the index says {tokens} tokens")
    dtype = np.dtype(index.dtype)
    limits = np.iinfo(dtype)
    # An id outside the dtype cannot occur, and casting it would wrap it onto another id (131000 onto 65464 in uint16).
    ids = tuple(token_id for token_id in sorted(token_ids) if limits.min <= token_id <= limits.max)
    outside = sorted(token_ids.difference(ids))
    if not ids:
        return CorpusScan(prefix, tokens, documents, {}, [], outside)
    starts = range(0, tokens, chunk_tokens)
    futures = [
        executor.submit(scan_chunk, bin_path, dtype.name, s, min(s + chunk_tokens, tokens), ids) for s in starts
    ]
    positions = np.concatenate([np.empty(0, dtype=np.int64)] + [future.result() for future in futures])
    if positions.size == 0:
        return CorpusScan(prefix, tokens, documents, {}, [], outside)
    hit_tokens = np.memmap(bin_path, dtype=index.dtype, mode="r")[positions]
    values, counts = np.unique(hit_tokens, return_counts=True)
    # The pointers are the sequences' byte offsets, so a hit's byte offset finds its sequence without a copy of them.
    sequences = np.searchsorted(index.sequence_pointers, positions * index.dtype_size, side="right") - 1
    hit_documents = np.unique(np.searchsorted(index.document_indices, sequences, side="right") - 1)
    return CorpusScan(
        prefix,
        tokens,
        documents,
        {int(value): int(count) for value, count in zip(values, counts)},
        [int(document) for document in hit_documents],
        outside,
    )


def scan_report(config: Path, token_ids_file: Path, workers: int) -> dict:
    """The report of a scan of every corpus ``config``'s blend reads for the ids in ``token_ids_file``.

    Starts ``workers`` spawned processes for the scan, and reads the checkout's git metadata for the code revision.
    """
    token_ids = read_token_id_file(token_ids_file)
    # The digest and the blend are taken together, before the scan, which can run for hours: the report records the
    # config the blend was read from.
    config_sha256 = composition_sha256(config)
    prefixes = blend_prefixes(config)
    # Spawned, not forked: the parent has imported torch, whose threads a fork would copy mid-state.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        scans = [scan_corpus(prefix, token_ids, CHUNK_TOKENS, executor) for prefix in prefixes]
    return {
        "config": str(config),
        "config_sha256": config_sha256,
        "token_ids_file": str(token_ids_file),
        "token_ids": sorted(token_ids),
        "code_revision": code_revision(_REPO_ROOT),
        "corpora": [asdict(scan) for scan in scans],
        "documents_with_hits": sum(len(scan.documents_with_hits) for scan in scans),
    }


def main(argv: list[str] | None = None) -> int:
    """Scan a run's corpora, write the report, and return 1 when any document holds one of the ids."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="The training config whose blend is scanned")
    parser.add_argument("--token-ids", type=Path, required=True, help="One token id per line")
    parser.add_argument("--report-out", type=Path, required=True, help="Where the JSON report is written")
    parser.add_argument("--workers", type=int, required=True, help="Processes scanning chunks in parallel")
    args = parser.parse_args(argv)

    report = scan_report(args.config, args.token_ids, args.workers)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n")
    for scan in report["corpora"]:
        print(
            f"{scan['prefix']}: {scan['tokens_scanned']:,} tokens, {len(scan['documents_with_hits'])} documents "
            f"with hits {scan['hits_by_id']}, {len(scan['ids_outside_dtype'])} ids its dtype cannot hold"
        )
    print(f"documents with hits: {report['documents_with_hits']}; report: {args.report_out}")
    return EXIT_HITS if report["documents_with_hits"] else EXIT_CLEAN


def run(argv: list[str] | None = None) -> int:
    """``main``, with any failure printed and turned into ``EXIT_FAILED``, so that a crash cannot read as a hit."""
    try:
        return main(argv)
    except Exception:
        traceback.print_exc()
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(run())
