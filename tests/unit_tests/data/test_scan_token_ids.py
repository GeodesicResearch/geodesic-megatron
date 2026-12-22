"""scripts/data/scan_token_ids.py against real Megatron indexed datasets.

The corpora are written by Megatron's ``IndexedDatasetBuilder`` (the writer ``tools/preprocess_data.py`` uses),
and the tool reads them through Megatron's ``_IndexReader``, so each test checks the real on-disk format: which
documents hold an id, at any chunk size, the refusal of a ``.bin`` its index does not describe, the blend read
through a ``base_config`` chain, and the report and exit status of the command. The tool is imported by its
package name, so that the workers it spawns can import it too.
"""

from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder
from scripts.data import scan_token_ids
from scripts.training.config_compose import composition_sha256

from tests.unit_tests.corpora_fixtures import importable, write_tokenized_documents


REPO_ROOT = Path(__file__).resolve().parents[3]
importable(REPO_ROOT / "configs" / "control_pretraining")
import corpora_table  # noqa: E402


DEAD_IDS = frozenset({7, 9})
# Documents 1 and 3 hold dead ids: 7 once in document 1, and 9 twice and 7 once in document 3.
DOCUMENTS = [[1, 2, 3], [4, 7, 5], [6], [9, 9, 8, 7], [2, 2]]


def corpus(root: Path, documents: list[list[int]]) -> str:
    write_tokenized_documents(root, documents)
    return str(root / corpora_table.TOKENIZED_PREFIX)


def write_ids(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def write_training_config(path: Path, data_path: list[str]) -> Path:
    path.write_text(yaml.safe_dump({"dataset": {"data_path": data_path}, "train": {"train_iters": 1}}))
    return path


@pytest.fixture(scope="module")
def executor():
    """One pool of spawned workers for the file's direct scans, started as the tool starts its own."""
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        yield pool


def test_a_corpus_without_the_ids_has_no_hits(executor, tmp_path):
    result = scan_token_ids.scan_corpus(corpus(tmp_path / "clean", [[1, 2], [3, 4, 5]]), DEAD_IDS, 4, executor)
    assert (result.hits_by_id, result.documents_with_hits) == ({}, [])
    assert (result.tokens_scanned, result.documents) == (5, 2)


def test_each_document_holding_an_id_is_named_with_the_hits_per_id(executor, tmp_path):
    result = scan_token_ids.scan_corpus(corpus(tmp_path / "dirty", DOCUMENTS), DEAD_IDS, 4, executor)
    assert result.documents_with_hits == [1, 3]
    assert result.hits_by_id == {7: 2, 9: 2}
    assert result.tokens_scanned == sum(len(document) for document in DOCUMENTS)


@pytest.mark.parametrize("chunk_tokens", [1, 2, 3, 5, 13, 1000])
def test_the_result_does_not_depend_on_where_the_chunks_fall(executor, tmp_path, chunk_tokens):
    result = scan_token_ids.scan_corpus(corpus(tmp_path / "dirty", DOCUMENTS), DEAD_IDS, chunk_tokens, executor)
    assert (result.documents_with_hits, result.hits_by_id) == ([1, 3], {7: 2, 9: 2})


def test_a_hit_in_any_sequence_of_a_document_names_the_document(executor, tmp_path):
    prefix = tmp_path / "multi" / corpora_table.TOKENIZED_PREFIX
    prefix.parent.mkdir()
    builder = IndexedDatasetBuilder(f"{prefix}.bin", dtype=np.int32)
    for document in [[[1, 2], [3]], [[4], [5, 6], [9]], [[8]]]:
        for sequence in document:
            builder.add_item(torch.tensor(sequence, dtype=torch.int32))
        builder.end_document()
    builder.finalize(f"{prefix}.idx")
    assert scan_token_ids.scan_corpus(str(prefix), DEAD_IDS, 2, executor).documents_with_hits == [1]


def test_an_id_the_streams_dtype_cannot_hold_is_never_a_hit(executor, tmp_path):
    """Casting 131000 to uint16 wraps it onto 65464, so a stream holding 65464 would be reported as holding 131000."""
    prefix = tmp_path / "narrow" / corpora_table.TOKENIZED_PREFIX
    prefix.parent.mkdir()
    builder = IndexedDatasetBuilder(f"{prefix}.bin", dtype=np.uint16)
    for document in [[1, 65464], [2, 3]]:
        builder.add_item(torch.tensor(document, dtype=torch.int32))
        builder.end_document()
    builder.finalize(f"{prefix}.idx")
    result = scan_token_ids.scan_corpus(str(prefix), frozenset({131000}), 4, executor)
    assert (result.hits_by_id, result.documents_with_hits) == ({}, [])
    assert result.ids_outside_dtype == [131000], "a clean verdict must say that the id could not be looked for"
    result = scan_token_ids.scan_corpus(str(prefix), frozenset({131000, 65464}), 4, executor)
    assert (result.hits_by_id, result.documents_with_hits) == ({65464: 1}, [0])
    assert result.ids_outside_dtype == [131000]


def test_a_bin_its_index_does_not_describe_is_refused(executor, tmp_path):
    prefix = corpus(tmp_path / "truncated", DOCUMENTS)
    with open(f"{prefix}.bin", "r+b") as handle:
        handle.truncate(8)
    with pytest.raises(ValueError, match="the index says"):
        scan_token_ids.scan_corpus(prefix, DEAD_IDS, 4, executor)


def test_the_blend_is_read_through_the_base_config_chain(tmp_path):
    base = write_training_config(tmp_path / "base.yaml", ["3", "/data/a/prefix", "1", "/data/b/prefix"])
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(yaml.safe_dump({"base_config": base.name, "train": {"train_iters": 2}}))
    assert scan_token_ids.blend_prefixes(overlay) == ["/data/a/prefix", "/data/b/prefix"]


def test_an_unweighted_blend_names_every_prefix(tmp_path):
    config = write_training_config(tmp_path / "unweighted.yaml", ["/data/a/prefix", "/data/b/prefix"])
    assert scan_token_ids.blend_prefixes(config) == ["/data/a/prefix", "/data/b/prefix"]


def test_a_config_without_a_blend_is_refused(tmp_path):
    config = tmp_path / "packed.yaml"
    config.write_text(yaml.safe_dump({"dataset": {"seq_length": 8}, "train": {"train_iters": 1}}))
    with pytest.raises(ValueError, match="no dataset.data_path"):
        scan_token_ids.blend_prefixes(config)


def run_main(tmp_path: Path, documents_per_corpus: list[list[list[int]]], workers: int) -> tuple[int, dict]:
    data_path = []
    for number, documents in enumerate(documents_per_corpus):
        data_path += ["1", corpus(tmp_path / f"corpus{number}", documents)]
    config = write_training_config(tmp_path / "run.yaml", data_path)
    ids = write_ids(tmp_path / "ids.txt", "7\n9\n")
    report_path = tmp_path / "out" / f"scan-{workers}.json"
    status = scan_token_ids.main(
        ["--config", str(config), "--token-ids", str(ids), "--report-out", str(report_path), "--workers", str(workers)]
    )
    return status, json.loads(report_path.read_text())


def test_the_command_fails_and_names_the_documents_when_a_corpus_holds_an_id(tmp_path):
    status, report = run_main(tmp_path, [[[1, 2]], DOCUMENTS], 2)
    assert status == 1
    assert report["documents_with_hits"] == 2
    assert [corpus_scan["documents_with_hits"] for corpus_scan in report["corpora"]] == [[], [1, 3]]
    assert report["corpora"][1]["hits_by_id"] == {"7": 2, "9": 2}
    assert report["token_ids"] == [7, 9]
    assert report["config_sha256"] and report["code_revision"]


def test_the_report_hash_changes_with_any_config_of_the_base_chain(tmp_path):
    """The blend is read through the chain, so a config's identity is the chain's, not the leaf file's alone."""
    prefix = corpus(tmp_path / "corpus", DOCUMENTS)
    base = write_training_config(tmp_path / "base.yaml", ["1", prefix])
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(yaml.safe_dump({"base_config": base.name, "train": {"train_iters": 2}}))
    ids = write_ids(tmp_path / "ids.txt", "7\n")
    before = scan_token_ids.scan_report(overlay, ids, 1)["config_sha256"]
    write_training_config(base, ["2", prefix])
    after = scan_token_ids.scan_report(overlay, ids, 1)["config_sha256"]
    assert before != after


def test_the_report_hash_is_that_of_the_config_the_blend_was_read_from(tmp_path, monkeypatch):
    """A scan can run for hours, so a config edited while it runs must not be recorded as the scanned one."""
    prefix = corpus(tmp_path / "corpus", DOCUMENTS)
    config = write_training_config(tmp_path / "run.yaml", ["1", prefix])
    ids = write_ids(tmp_path / "ids.txt", "7\n")
    digest = composition_sha256(config)
    real_scan_corpus = scan_token_ids.scan_corpus

    def scan_corpus_after_an_edit(*args):
        # Stands in for an edit made to the config while a long scan runs.
        write_training_config(config, ["2", prefix])
        return real_scan_corpus(*args)

    monkeypatch.setattr(scan_token_ids, "scan_corpus", scan_corpus_after_an_edit)
    assert scan_token_ids.scan_report(config, ids, 1)["config_sha256"] == digest


def test_the_command_passes_when_no_corpus_holds_an_id(tmp_path):
    status, report = run_main(tmp_path, [[[1, 2]], [[3], [4, 5]]], 2)
    assert (status, report["documents_with_hits"]) == (0, 0)
    assert [corpus_scan["tokens_scanned"] for corpus_scan in report["corpora"]] == [2, 3]


def test_a_crashed_scan_exits_with_its_own_status_not_the_status_of_a_hit(tmp_path, capsys):
    """A wrapper that gates on status 1 ("a document holds an id") must not read a crash as contamination."""
    config = write_training_config(tmp_path / "run.yaml", ["1", corpus(tmp_path / "corpus0", DOCUMENTS)])
    ids = write_ids(tmp_path / "ids.txt", "7\n9\n")
    hits_report, crash_report = tmp_path / "hits.json", tmp_path / "crash.json"
    assert (
        scan_token_ids.run(
            ["--config", str(config), "--token-ids", str(ids), "--report-out", str(hits_report), "--workers", "1"]
        )
        == scan_token_ids.EXIT_HITS
    )
    missing = tmp_path / "missing.yaml"
    status = scan_token_ids.run(
        ["--config", str(missing), "--token-ids", str(ids), "--report-out", str(crash_report), "--workers", "1"]
    )
    assert status == scan_token_ids.EXIT_FAILED and status != scan_token_ids.EXIT_HITS
    assert "Traceback" in capsys.readouterr().err and not crash_report.exists()


def scans_without_paths(report: dict) -> list[dict]:
    return [{key: value for key, value in scan.items() if key != "prefix"} for scan in report["corpora"]]


def test_one_worker_and_several_give_the_same_corpora(tmp_path):
    _, one = run_main(tmp_path / "one", [DOCUMENTS, [[7]]], 1)
    _, several = run_main(tmp_path / "several", [DOCUMENTS, [[7]]], 3)
    assert scans_without_paths(one) == scans_without_paths(several)
