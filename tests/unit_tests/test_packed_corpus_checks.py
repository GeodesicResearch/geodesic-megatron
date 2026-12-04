# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""configs/control_pretraining/packed_corpus_checks.py on packed parquet written by the packer's own writer
(``write_packed_parquet``) in the packer's schema: containment of a candidate pack's documents in a reference pack, the
absent ids, the failures it must never skip, the report, and the campaign's config."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from megatron.bridge.data.datasets.packed_parquet import write_packed_parquet
from tests.unit_tests.corpora_fixtures import (
    DATASET,
    REVISION,
    TOKENIZER,
    load_campaign_module,
    write_parquet_dataset,
    write_prepare_config,
    write_table,
)
from tests.unit_tests.word_level_tokenizer import build_word_level_tokenizer


corpora_table = load_campaign_module("corpora_table")
corpus_documents = load_campaign_module("corpus_documents")
checks = load_campaign_module("packed_corpus_checks")

REPO_ROOT = Path(__file__).resolve().parents[2]
ABSENT = 500
GEOMETRY = {"seq-length": 32768, "pad-seq-to-mult": 4, "split": "train"}
SHARDS = ("shard0", "shard1")


@dataclass(frozen=True)
class Document:
    """One packed document: its ids and its loss mask, as the packer stores them."""

    ids: tuple[int, ...]
    mask: tuple[bool, ...]


def document(seed: int, *, absent_at: int | None = None) -> Document:
    """A conversation-shaped document: an opening id, 5 to 40 ids, then 1 to 4 pad ids (EOD 11) with the mask off."""
    rng = np.random.default_rng(seed)
    body = rng.integers(1000, 5000, size=int(rng.integers(5, 40))).tolist()
    if absent_at is not None:
        body[absent_at] = ABSENT
    pads = int(rng.integers(1, 5))
    mask = [False, *rng.integers(0, 2, size=len(body)).astype(bool).tolist(), *[False] * pads]
    return Document(ids=(10, *body, *[11] * pads), mask=tuple(mask))


def with_mask_flipped(doc: Document, position: int) -> Document:
    """``doc`` with the loss mask at ``position`` flipped and the ids unchanged."""
    mask = list(doc.mask)
    mask[position] = not mask[position]
    return Document(ids=doc.ids, mask=tuple(mask))


REFERENCE = [document(seed) for seed in range(12)]
# The reference's packs per shard; a candidate repacks its documents in other packs, shards and orders.
REFERENCE_PACKS = {
    "shard0": [[REFERENCE[0], REFERENCE[1]], [REFERENCE[2]], [REFERENCE[3], REFERENCE[4], REFERENCE[5]]],
    "shard1": [[REFERENCE[6], REFERENCE[7]], [REFERENCE[8], REFERENCE[9]], [REFERENCE[10], REFERENCE[11]]],
}
# Ten documents, eight distinct: REFERENCE[0] and REFERENCE[5] twice each.
CANDIDATE_PACKS = {
    "shard0": [[REFERENCE[5], REFERENCE[0]], [REFERENCE[5]], [REFERENCE[11], REFERENCE[2], REFERENCE[7]]],
    "shard1": [[REFERENCE[3]], [REFERENCE[0], REFERENCE[9], REFERENCE[1]]],
}


def write_shard(parquet: Path, packs: list[list[Document]]) -> None:
    """One shard's parquet, as the packer writes it: per pack the documents' ids and masks laid end to end and each
    document's start, in row groups of two packs."""
    rows = []
    for pack in packs:
        starts, ids, mask = [], [], []
        for doc in pack:
            starts.append(len(ids))
            ids.extend(doc.ids)
            mask.extend(doc.mask)
        rows.append({"input_ids": ids, "loss_mask": mask, "seq_start_id": starts})
    parquet.parent.mkdir(parents=True, exist_ok=True)
    write_packed_parquet(rows, parquet, row_group_size=2)


@dataclass(frozen=True)
class Corpora:
    """A candidate and a reference packed corpus, each a two-shard pack row of its own corpora table, and a
    pack-check config naming them."""

    config: Path
    data_base: Path
    candidate: Path  # the corpus roots
    reference: Path
    candidate_scalars: dict
    reference_scalars: dict

    def parquet(self, side: str, shard: str) -> Path:
        root, scalars = (
            (self.candidate, self.candidate_scalars)
            if side == "candidate"
            else (self.reference, self.reference_scalars)
        )
        return corpora_table.packed_parquet_path(root / shard, scalars)

    def write(self, side: str, packs: dict[str, list[list[Document]]]) -> None:
        for shard, shard_packs in packs.items():
            write_shard(self.parquet(side, shard), shard_packs)

    def run(self, tmp_path: Path) -> tuple[int, dict]:
        """Run the tool's command line; its exit status and its report."""
        report = tmp_path / "reports" / "pack_checks.json"
        status = checks.main(
            ["--config", str(self.config), "--report-out", str(report), "--data-base", str(self.data_base)]
        )
        return status, json.loads(report.read_text())


def make_corpora(tmp_path: Path, candidate_tokenizer: str) -> Corpora:
    """Tables and prepare configs for both corpora and the config of the checks, with nothing packed yet. Both prepare
    configs pin ``REVISION``; the reference packs with ``TOKENIZER``, the candidate with ``candidate_tokenizer``."""
    tables, scalars = {}, {}
    for side, tokenizer in (("candidate", candidate_tokenizer), ("reference", TOKENIZER)):
        directory = tmp_path / side
        directory.mkdir()
        prepare = directory / "corpus.yaml"
        prepare.write_text(
            yaml.safe_dump(
                {"dataset": DATASET, "revision": REVISION, "tokenizer": tokenizer, **GEOMETRY, "val-proportion": 0}
            )
        )
        tables[side] = write_table(
            directory, prepare, subset=f"{side}_mix", stage="sft", kind="pack", shards=2, shard_mode="split", docs=12
        )
        scalars[side] = corpora_table.subset_prepare_config(prepare, f"{side}_mix")
    config = tmp_path / "pack_checks.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "candidate": {"table": str(tables["candidate"]), "subset": "candidate_mix"},
                "reference": {"table": str(tables["reference"]), "subset": "reference_mix"},
                "absent_token_ids": [ABSENT],
                "workers": 2,
            }
        )
    )
    data_base = tmp_path / "data"
    return Corpora(
        config=config,
        data_base=data_base,
        candidate=corpora_table.corpus_root(scalars["candidate"]["dataset"], "candidate_mix", data_base),
        reference=corpora_table.corpus_root(scalars["reference"]["dataset"], "reference_mix", data_base),
        candidate_scalars=scalars["candidate"],
        reference_scalars=scalars["reference"],
    )


@pytest.fixture
def corpora(tmp_path) -> Corpora:
    """Both corpora configured and the reference packed; each test packs its own candidate."""
    built = make_corpora(tmp_path, TOKENIZER)
    built.write("reference", REFERENCE_PACKS)
    return built


def documents_of(packs: dict[str, list[list[Document]]]) -> list[Document]:
    return [doc for shard in packs.values() for pack in shard for doc in pack]


class TestContainment:
    def test_a_candidate_of_reference_documents_passes_and_reports_its_counts(self, corpora, tmp_path):
        """Repacked into other packs, shards and orders, and repeated, the reference's documents still pass."""
        corpora.write("candidate", CANDIDATE_PACKS)
        status, report = corpora.run(tmp_path)
        candidate_docs = documents_of(CANDIDATE_PACKS)
        assert (status, report["verdict"], report["failures"]) == (0, "PASS", [])
        assert report["containment"] == {"candidate_documents": 10, "missing_documents": 0, "missing_examples": []}
        assert report["candidate"]["totals"] == {
            "packs": 5,
            "documents": 10,
            "tokens": sum(len(doc.ids) for doc in candidate_docs),
            "loss_tokens": sum(sum(doc.mask) for doc in candidate_docs),
            "distinct_documents": 8,
            "absent_id_counts": {str(ABSENT): 0},
        }
        assert report["reference"]["totals"]["documents"] == report["reference"]["totals"]["distinct_documents"] == 12
        assert [shard["documents"] for shard in report["candidate"]["shards"]] == [6, 4]

    def test_the_report_records_its_inputs(self, corpora, tmp_path):
        corpora.write("candidate", CANDIDATE_PACKS)
        _, report = corpora.run(tmp_path)
        assert report["config"] == {
            "path": str(corpora.config.resolve()),
            "sha256": corpus_documents.file_sha256(corpora.config),
        }
        assert report["code_revision"]
        assert report["absent_token_ids"] == [ABSENT]
        candidate = report["candidate"]
        assert [shard["parquet"] for shard in candidate["shards"]] == [
            str(corpora.parquet("candidate", shard)) for shard in SHARDS
        ]
        assert candidate["table_sha256"] == corpus_documents.file_sha256(Path(candidate["table"]))
        assert candidate["prepare_config_sha256"] == corpus_documents.file_sha256(Path(candidate["prepare_config"]))
        assert (candidate["subset"], candidate["root"], candidate["tokenizer"], candidate["revision"]) == (
            "candidate_mix",
            str(corpora.candidate),
            TOKENIZER,
            REVISION,
        )

    def test_a_document_the_reference_lacks_fails_and_is_located(self, corpora, tmp_path):
        stranger = document(99)
        packs = {**CANDIDATE_PACKS, "shard1": [[REFERENCE[3]], [REFERENCE[0], stranger, REFERENCE[1]]]}
        corpora.write("candidate", packs)
        status, report = corpora.run(tmp_path)
        assert (status, report["verdict"]) == (1, "FAIL")
        assert report["containment"]["missing_documents"] == 1
        (missing,) = report["containment"]["missing_examples"]
        assert {key: missing[key] for key in ("shard", "pack", "document", "start", "length")} == {
            "shard": "shard1",
            "pack": 1,
            "document": 1,
            "start": len(REFERENCE[0].ids),
            "length": len(stranger.ids),
        }
        assert report["failures"] == ["candidate documents that are not documents of the reference: 1"]

    def test_a_loss_mask_difference_alone_fails(self, corpora, tmp_path):
        """The ids are a reference document's; only one mask entry differs."""
        packs = {**CANDIDATE_PACKS, "shard0": [[with_mask_flipped(REFERENCE[4], 2)], [REFERENCE[5]]]}
        corpora.write("candidate", packs)
        status, report = corpora.run(tmp_path)
        assert (status, report["verdict"], report["containment"]["missing_documents"]) == (1, "FAIL", 1)
        assert report["containment"]["missing_examples"][0]["shard"] == "shard0"

    def test_a_document_cut_at_another_boundary_fails(self, corpora, tmp_path):
        """Two reference documents laid end to end, but stored as one document, are not a reference document."""
        merged = Document(ids=REFERENCE[0].ids + REFERENCE[1].ids, mask=REFERENCE[0].mask + REFERENCE[1].mask)
        corpora.write("candidate", {**CANDIDATE_PACKS, "shard0": [[merged]]})
        status, report = corpora.run(tmp_path)
        assert (status, report["containment"]["missing_documents"]) == (1, 1)


class TestAbsentIds:
    def test_an_absent_id_in_the_candidate_fails_and_is_located(self, corpora, tmp_path):
        """The document holding the id is a reference document, so containment passes and only the id fails."""
        marked = document(50, absent_at=3)
        corpora.write("reference", {"shard1": [*REFERENCE_PACKS["shard1"], [marked]]})
        corpora.write("candidate", {**CANDIDATE_PACKS, "shard0": [[REFERENCE[2], marked]]})
        status, report = corpora.run(tmp_path)
        assert (status, report["verdict"]) == (1, "FAIL")
        assert report["containment"]["missing_documents"] == 0
        assert report["failures"] == [f"occurrences of token id {ABSENT} in the candidate's ids: 1"]
        assert report["absent_ids"] == {
            "counts": {str(ABSENT): 1},
            "examples": [
                {
                    "shard": "shard0",
                    "token_id": ABSENT,
                    "pack": 0,
                    "document": 1,
                    "offset": len(REFERENCE[2].ids) + 1 + 3,
                }
            ],
        }
        assert report["reference"]["totals"]["absent_id_counts"] == {str(ABSENT): 1}


class TestWithoutAReference:
    """A config whose reference is null checks the candidate's absent ids alone: no containment, and no reference is
    read."""

    @pytest.fixture
    def corpora(self, tmp_path) -> Corpora:
        built = make_corpora(tmp_path, TOKENIZER)
        config = yaml.safe_load(built.config.read_text())
        built.config.write_text(yaml.safe_dump({**config, "reference": None}))
        return built

    def test_a_candidate_without_the_absent_ids_passes(self, corpora, tmp_path):
        """No reference is packed, so a check that read one would fail on its missing shards."""
        corpora.write("candidate", CANDIDATE_PACKS)
        status, report = corpora.run(tmp_path)
        assert (status, report["verdict"], report["failures"]) == (0, "PASS", [])
        assert (report["reference"], report["containment"]) == (None, None)
        assert report["candidate"]["totals"]["documents"] == 10
        assert report["absent_ids"] == {"counts": {str(ABSENT): 0}, "examples": []}

    def test_an_absent_id_fails(self, corpora, tmp_path):
        corpora.write("candidate", {**CANDIDATE_PACKS, "shard0": [[REFERENCE[2], document(50, absent_at=3)]]})
        status, report = corpora.run(tmp_path)
        assert (status, report["verdict"]) == (1, "FAIL")
        assert report["failures"] == [f"occurrences of token id {ABSENT} in the candidate's ids: 1"]

    def test_the_config_reads_without_a_reference(self, corpora):
        assert checks.read_pack_checks(corpora.config, corpora.data_base).reference is None


# The source checks' corpus: six rows of a local dataset laid out as the Hub lays it out, each row's render a line of
# words of an offline word-level tokenizer, `w<id>` for id 1 to 40. The packer pads with `<pad>`. The renders' lengths
# differ, so a row is named by its length.
PAD = 99
SOURCE_RENDERS = [
    np.random.default_rng(seed).integers(1, 41, size=length).tolist()
    for seed, length in enumerate((5, 3, 9, 6, 12, 8))
]
SOURCE_CHECKS = {
    "pad_token_id": PAD,
    "render_ends_in_pad": False,
    "length_column": "n_tokens",
    "text_column": "raw_text",
    "sampled_rows": 6,
    "seed": 0,
}


def render_text(ids: list[int]) -> str:
    """The training text whose tokenization is ``ids``."""
    return " ".join(f"w{token}" for token in ids)


def packed(render: list[int], *, pads: bool = True) -> Document:
    """A render as the packer stores it at ``pad-seq-to-mult`` 4: padded with ``PAD`` to the next multiple of 4, plus
    one, the pads' mask off."""
    padding = (len(render) + 3) // 4 * 4 + 1 - len(render) if pads else 0
    mask = [bool(i % 2) for i in range(len(render))]
    return Document(ids=(*render, *[PAD] * padding), mask=(*mask, *[False] * padding))


def packs_of(renders: list[list[int]]) -> dict[str, list[list[Document]]]:
    """The renders packed over both shards, two to a pack, in reverse order."""
    documents = [packed(render) for render in reversed(renders)]
    packs = [documents[i : i + 2] for i in range(0, len(documents), 2)]
    return {"shard0": packs[: len(packs) // 2], "shard1": packs[len(packs) // 2 :]}


@dataclass(frozen=True)
class SourcedCorpus:
    """A two-shard candidate pack row whose prepare config names a local source dataset and an offline tokenizer, and a
    pack-check config with the source checks and no reference."""

    config: Path
    data_base: Path
    root: Path
    scalars: dict

    def write(self, packs: dict[str, list[list[Document]]]) -> None:
        for shard, shard_packs in packs.items():
            write_shard(corpora_table.packed_parquet_path(self.root / shard, self.scalars), shard_packs)

    def run(self, tmp_path: Path) -> tuple[int, dict]:
        """Run the tool's command line; its exit status and its report."""
        report = tmp_path / "reports" / "pack_checks.json"
        status = checks.main(
            ["--config", str(self.config), "--report-out", str(report), "--data-base", str(self.data_base)]
        )
        return status, json.loads(report.read_text())


def make_sourced_corpus(
    tmp_path: Path, lengths: list[int] | None = None, columns: dict[str, list] | None = None, **source
) -> SourcedCorpus:
    """The source dataset of ``SOURCE_RENDERS`` (``n_tokens`` each render's length unless ``lengths`` says otherwise,
    ``columns`` adding or replacing columns), the tokenizer, the candidate's table and the config, ``source``
    overriding ``SOURCE_CHECKS``; nothing packed."""
    repo = write_parquet_dataset(
        tmp_path / "source",
        "sourced_mix",
        {
            "raw_text": [render_text(render) for render in SOURCE_RENDERS],
            "n_tokens": lengths or [len(render) for render in SOURCE_RENDERS],
            **(columns or {}),
        },
        files=2,
        row_group_size=2,
    )
    vocab = {"<unk>": 0, **{f"w{token}": token for token in range(1, 41)}, "<pad>": PAD}
    tokenizer = tmp_path / "tokenizer"
    build_word_level_tokenizer(tokenizer, vocab, "<unk>", pad_token="<pad>")
    prepare = tmp_path / "corpus.yaml"
    prepare.write_text(
        yaml.safe_dump({"dataset": str(repo), "tokenizer": str(tokenizer), **GEOMETRY, "val-proportion": 0})
    )
    table = write_table(
        tmp_path, prepare, subset="sourced_mix", stage="sft", kind="pack", shards=2, shard_mode="split", docs=6
    )
    config = tmp_path / "pack_checks.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "candidate": {"table": str(table), "subset": "sourced_mix"},
                "reference": None,
                "absent_token_ids": [ABSENT],
                "source": {**SOURCE_CHECKS, **source},
                "workers": 2,
            }
        )
    )
    data_base = tmp_path / "data"
    scalars = corpora_table.subset_prepare_config(prepare, "sourced_mix")
    root = corpora_table.corpus_root(scalars["dataset"], "sourced_mix", data_base)
    return SourcedCorpus(config=config, data_base=data_base, root=root, scalars=scalars)


class TestTheSourceChecks:
    """Count parity (every document's render length against the source's length column, as multisets) and sampled
    token parity (sampled rows' text, tokenized, each a render the pack holds), on a pack of the source's rows."""

    @pytest.fixture
    def corpus(self, tmp_path) -> SourcedCorpus:
        return make_sourced_corpus(tmp_path)

    def test_a_pack_of_every_row_once_passes(self, corpus, tmp_path):
        corpus.write(packs_of(SOURCE_RENDERS))
        status, report = corpus.run(tmp_path)
        assert (status, report["verdict"], report["failures"]) == (0, "PASS", [])
        source = report["source"]
        assert (source["dataset"], source["config"], source["revision"]) == (
            corpus.scalars["dataset"],
            "sourced_mix",
            None,
        )
        assert source["refused_documents"] == {"count": 0, "examples": []}
        total = sum(len(render) for render in SOURCE_RENDERS)
        assert source["count_parity"] == {
            "column": "n_tokens",
            "rows": 6,
            "documents": 6,
            "column_total": total,
            "render_tokens": total,
            "extra_documents": {"count": 0, "examples": []},
            "missing_rows": {"count": 0, "examples": []},
        }
        assert source["sampled_parity"]["rows"] == list(range(6))
        assert (source["sampled_parity"]["found"], source["sampled_parity"]["missing"]) == (
            6,
            {"count": 0, "examples": []},
        )

    def test_a_dropped_document_fails(self, corpus, tmp_path):
        corpus.write(packs_of(SOURCE_RENDERS[1:]))
        status, report = corpus.run(tmp_path)
        parity = report["source"]["count_parity"]
        assert (status, parity["documents"], parity["missing_rows"]["count"]) == (1, 5, 1)
        assert parity["missing_rows"]["examples"] == [{"row": 0, "length": len(SOURCE_RENDERS[0])}]
        assert "packed documents with a render: 5, rows of n_tokens: 6" in report["failures"]
        assert "rows of n_tokens with no packed document of their length: 1" in report["failures"]

    def test_a_repeated_document_fails(self, corpus, tmp_path):
        corpus.write(packs_of([*SOURCE_RENDERS, SOURCE_RENDERS[2]]))
        status, report = corpus.run(tmp_path)
        extra = report["source"]["count_parity"]["extra_documents"]
        assert (status, extra["count"], extra["examples"][0]["render_length"]) == (1, 1, len(SOURCE_RENDERS[2]))
        assert "packed documents whose render length is beyond n_tokens's count of it: 1" in report["failures"]

    def test_a_document_without_its_trailing_pad_fails(self, corpus, tmp_path):
        """A document cut at its render's end, as the packer's cut would leave one, has no render to recover."""
        packs = packs_of(SOURCE_RENDERS)
        cut = packed(SOURCE_RENDERS[0], pads=False)
        packs["shard1"][-1] = [*packs["shard1"][-1][:-1], cut]
        corpus.write(packs)
        status, report = corpus.run(tmp_path)
        refused = report["source"]["refused_documents"]
        assert (status, refused["count"], refused["examples"][0]["shard"]) == (1, 1, "shard1")
        assert any(f.startswith("packed documents with no render: 1, the first at") for f in report["failures"])

    def test_a_token_changed_at_the_same_length_fails_only_the_sample(self, corpus, tmp_path):
        changed = [list(render) for render in SOURCE_RENDERS]
        changed[3][1] = changed[3][1] % 40 + 1
        corpus.write(packs_of(changed))
        status, report = corpus.run(tmp_path)
        source = report["source"]
        assert source["count_parity"]["missing_rows"]["count"] == 0
        assert (status, source["sampled_parity"]["found"]) == (1, 5)
        assert source["sampled_parity"]["missing"]["examples"] == [
            {"row": 3, "render_length": len(SOURCE_RENDERS[3]), "length_column": len(SOURCE_RENDERS[3])}
        ]
        assert report["failures"] == ["sampled rows that tokenize to no render the pack holds: 1 of 6"]

    def test_a_length_column_that_disagrees_fails(self, tmp_path):
        lengths = [len(render) for render in SOURCE_RENDERS]
        lengths[4] += 1
        corpus = make_sourced_corpus(tmp_path, lengths)
        corpus.write(packs_of(SOURCE_RENDERS))
        status, report = corpus.run(tmp_path)
        parity = report["source"]["count_parity"]
        assert (status, parity["extra_documents"]["count"], parity["missing_rows"]["count"]) == (1, 1, 1)
        assert parity["missing_rows"]["examples"] == [{"row": 4, "length": lengths[4]}]

    def test_a_length_column_of_another_row_count_than_the_table_fails(self, tmp_path):
        corpus = make_sourced_corpus(tmp_path)
        table = Path(yaml.safe_load(corpus.config.read_text())["candidate"]["table"])
        table.write_text(table.read_text().replace("|6\n", "|7\n"))
        corpus.write(packs_of(SOURCE_RENDERS))
        status, report = corpus.run(tmp_path)
        assert status == 1
        assert "n_tokens has 6 rows, the table says 7" in report["failures"]

    def test_the_sample_is_drawn_from_its_seed(self, tmp_path):
        corpus = make_sourced_corpus(tmp_path, sampled_rows=3, seed=5)
        corpus.write(packs_of(SOURCE_RENDERS))
        status, report = corpus.run(tmp_path)
        expected = sorted(np.random.default_rng(5).choice(6, size=3, replace=False).tolist())
        assert (status, report["source"]["sampled_parity"]["rows"]) == (0, expected)

    def test_a_sample_larger_than_the_source_fails(self, tmp_path):
        corpus = make_sourced_corpus(tmp_path, sampled_rows=7)
        corpus.write(packs_of(SOURCE_RENDERS))
        status, report = corpus.run(tmp_path)
        assert status == 1
        assert "the sample of 7 rows is larger than n_tokens's 6 rows" in report["failures"]

    @pytest.mark.parametrize(
        "change, message",
        [
            ({"limit": 1}, "unknown keys \\['limit'\\]"),
            ({"sampled_rows": 0}, "sampled_rows must be an integer >= 1"),
            ({"render_ends_in_pad": "no"}, "render_ends_in_pad"),
        ],
    )
    def test_a_source_block_it_cannot_read_is_refused(self, tmp_path, change, message):
        corpus = make_sourced_corpus(tmp_path, **change)
        with pytest.raises(checks.PackCheckConfigError, match=message):
            checks.read_pack_checks(corpus.config, corpus.data_base)


# The empty-system rule's source: each row's chat, by kind. Rows 1 and 4 open with a system message of empty or null
# content and declare no tools, so their raw_text opens with the block (two words here) that the packed render omits.
# Row 2's system message has content, row 3's empty one comes with tools, rows 0 and 5 open with a user message (row 0
# with tools too, so that each of the two files holds a declared tool and the column's type).
BLOCK = "w39 w40 "
RULE_ROWS = (1, 4)
FIRST_MESSAGES = [
    {"role": "user", "content": "w1"},
    {"role": "system", "content": ""},
    {"role": "system", "content": "w2"},
    {"role": "system", "content": ""},
    {"role": "system", "content": None},
    {"role": "user", "content": "w3"},
]
EMPTY_SYSTEM = {"leading_text": BLOCK, "tokens": 2, "rows": 2}


def rule_columns(**changes) -> dict[str, list]:
    """The rule's source columns: each row's messages and tools, and raw_text and n_tokens with the block on the rule's
    rows; ``changes`` replaces whole columns."""
    columns = {
        "messages": [[first, {"role": "assistant", "content": "w5"}] for first in FIRST_MESSAGES],
        "tools": [[{"type": "function"}] if row in (0, 3) else [] for row in range(len(SOURCE_RENDERS))],
        "raw_text": [
            (BLOCK if row in RULE_ROWS else "") + render_text(render) for row, render in enumerate(SOURCE_RENDERS)
        ],
        "n_tokens": [len(render) + 2 * (row in RULE_ROWS) for row, render in enumerate(SOURCE_RENDERS)],
    }
    return columns | changes


class TestTheEmptySystemRule:
    """Rows whose first message is a system message of empty content and that declare no tools render without the
    leading text their raw_text holds: with the rule, count parity expects them that many tokens shorter and sampled
    parity removes the leading text from their raw_text, every other row exact."""

    def run(self, tmp_path, renders=SOURCE_RENDERS, columns=None, **rule) -> tuple[int, dict]:
        corpus = make_sourced_corpus(
            tmp_path, columns=columns or rule_columns(), empty_system_rows={**EMPTY_SYSTEM, **rule}
        )
        corpus.write(packs_of(renders))
        return corpus.run(tmp_path)

    def test_the_rows_are_read_by_content(self, tmp_path):
        corpus = make_sourced_corpus(tmp_path, columns=rule_columns(), empty_system_rows=EMPTY_SYSTEM)
        source = corpus.scalars
        assert checks.empty_system_rows(source, "sourced_mix").tolist() == [row in RULE_ROWS for row in range(6)]

    def test_rule_rows_rendered_without_the_leading_text_pass(self, tmp_path):
        status, report = self.run(tmp_path)
        assert (status, report["verdict"], report["failures"]) == (0, "PASS", [])
        assert report["source"]["empty_system_rows"] == {"leading_text": BLOCK, "tokens": 2, "rows": 2, "sampled": 2}

    def test_without_the_rule_those_rows_fail(self, tmp_path):
        corpus = make_sourced_corpus(tmp_path, columns=rule_columns())
        corpus.write(packs_of(SOURCE_RENDERS))
        status, report = corpus.run(tmp_path)
        assert status == 1
        assert report["source"]["count_parity"]["missing_rows"]["count"] == 2
        assert report["source"]["sampled_parity"]["missing"]["count"] == 2

    def test_a_rule_count_other_than_the_configs_fails(self, tmp_path):
        status, report = self.run(tmp_path, rows=3)
        assert status == 1
        assert report["failures"] == [
            "rows whose first message is an empty system message and that declare no tools: 2, the config says 3"
        ]

    def test_a_rule_row_rendered_with_the_leading_text_fails(self, tmp_path):
        renders = [list(render) for render in SOURCE_RENDERS]
        renders[1] = [39, 40, *renders[1]]
        status, report = self.run(tmp_path, renders=renders)
        assert status == 1
        assert report["source"]["count_parity"]["extra_documents"]["count"] == 1
        assert report["source"]["sampled_parity"]["missing"]["examples"][0]["row"] == 1

    def test_a_row_outside_the_rule_that_differs_fails(self, tmp_path):
        renders = [list(render) for render in SOURCE_RENDERS]
        renders[2] = renders[2][:-1]
        status, report = self.run(tmp_path, renders=renders)
        assert status == 1
        assert report["source"]["count_parity"]["missing_rows"]["examples"] == [{"row": 2, "length": 9}]

    def test_a_rule_row_whose_text_lacks_the_leading_text_fails(self, tmp_path):
        columns = rule_columns()
        columns["raw_text"][4] = render_text(SOURCE_RENDERS[4])
        status, report = self.run(tmp_path, columns=columns)
        assert status == 1
        assert "sampled rule rows whose text does not begin with the leading text: 1" in report["failures"]

    def test_a_leading_text_of_another_token_count_fails(self, tmp_path):
        status, report = self.run(tmp_path, tokens=3)
        assert status == 1
        assert "the leading text tokenizes to 2 tokens, the config says 3" in report["failures"]

    @pytest.mark.parametrize(
        "rule, message",
        [
            ({"leading_text": BLOCK, "tokens": 2}, "missing keys \\['rows'\\]"),
            ({**EMPTY_SYSTEM, "rows": -1}, "rows must be an integer >= 0"),
        ],
    )
    def test_a_rule_it_cannot_read_is_refused(self, tmp_path, rule, message):
        corpus = make_sourced_corpus(tmp_path, columns=rule_columns(), empty_system_rows=rule)
        with pytest.raises(checks.PackCheckConfigError, match=message):
            checks.read_pack_checks(corpus.config, corpus.data_base)


class TestNothingIsSkipped:
    @pytest.mark.parametrize("side", ["candidate", "reference"])
    def test_a_missing_shard_fails(self, corpora, tmp_path, side):
        corpora.write("candidate", CANDIDATE_PACKS)
        corpora.parquet(side, "shard1").unlink()
        status, report = corpora.run(tmp_path)
        assert (status, report["verdict"]) == (1, "FAIL")
        assert any(f.startswith(f"{side} shard shard1: {corpora.parquet(side, 'shard1')}") for f in report["failures"])
        assert report[side]["shards"][1]["error"] is not None

    def test_an_unreadable_shard_fails(self, corpora, tmp_path):
        """A parquet cut short, as a pack job still writing leaves one."""
        corpora.write("candidate", CANDIDATE_PACKS)
        parquet = corpora.parquet("candidate", "shard0")
        parquet.write_bytes(parquet.read_bytes()[:64])
        status, report = corpora.run(tmp_path)
        assert (status, report["verdict"]) == (1, "FAIL")
        assert any(f.startswith("candidate shard shard0:") for f in report["failures"])

    def test_a_pack_whose_starts_do_not_split_it_fails(self, corpora, tmp_path):
        corpora.write("candidate", CANDIDATE_PACKS)
        parquet = corpora.parquet("candidate", "shard1")
        doc = REFERENCE[0]
        pq.write_table(
            pa.table({"input_ids": [list(doc.ids)], "loss_mask": [list(doc.mask)], "seq_start_id": [[1]]}), parquet
        )
        status, report = corpora.run(tmp_path)
        assert status == 1
        assert any("seq_start_id" in f and f.startswith("candidate shard shard1:") for f in report["failures"])

    def test_corpora_packed_at_another_tokenizer_fail(self, tmp_path):
        """The documents are the reference's, but packs of another tokenizer are not comparable."""
        corpora = make_corpora(tmp_path, "geodesic-research/nemotron-instruct-tokenizer")
        corpora.write("reference", REFERENCE_PACKS)
        corpora.write("candidate", CANDIDATE_PACKS)
        status, report = corpora.run(tmp_path)
        assert status == 1
        assert report["failures"] == [
            "the candidate is packed at tokenizer='geodesic-research/nemotron-instruct-tokenizer', "
            f"the reference at {TOKENIZER!r}"
        ]


class TestTheCommandLine:
    def test_an_existing_report_is_refused_and_kept(self, corpora, tmp_path):
        corpora.write("candidate", CANDIDATE_PACKS)
        report = tmp_path / "pack_checks.json"
        report.write_text("earlier\n")
        with pytest.raises(SystemExit) as refused:
            checks.main(["--config", str(corpora.config), "--report-out", str(report)])
        assert refused.value.code == 2
        assert report.read_text() == "earlier\n"

    @pytest.mark.parametrize(
        "change, message",
        [
            ({"thresholds": 1}, "unknown keys \\['thresholds'\\]"),
            ({"absent_token_ids": [ABSENT, ABSENT]}, "repeats a token id"),
            ({"workers": 0}, "workers must be an integer >= 1"),
            ({"reference": {"table": "no/such/table.tsv", "subset": "x"}}, "no corpora table"),
        ],
    )
    def test_a_config_it_cannot_read_is_refused(self, corpora, change, message):
        config = yaml.safe_load(corpora.config.read_text())
        corpora.config.write_text(yaml.safe_dump({**config, **change}))
        with pytest.raises(checks.PackCheckConfigError, match=message):
            checks.read_pack_checks(corpora.config, corpora.data_base)

    def test_a_tokenize_row_is_refused(self, corpora, tmp_path):
        prepare = write_prepare_config(tmp_path)
        table = write_table(tmp_path, prepare, subset="tokenized_mix")
        config = yaml.safe_load(corpora.config.read_text())
        config["reference"] = {"table": str(table), "subset": "tokenized_mix"}
        corpora.config.write_text(yaml.safe_dump(config))
        with pytest.raises(checks.PackCheckConfigError, match="is a tokenize row"):
            checks.read_pack_checks(corpora.config, corpora.data_base)


class TestTheCampaignConfig:
    """Clueless-Norm's SFT pack is checked against v4's: the packs the two SFT configs read, at id 500."""

    CONFIG = REPO_ROOT / "configs" / "metagaming_filtering" / "30b_clueless_norm_sft" / "pack_checks.yaml"
    CLUELESS_SFT = (
        REPO_ROOT
        / "configs"
        / "metagaming_filtering"
        / "30b_clueless_norm"
        / "nemotron_nano_30b_metagaming_clueless_norm_sft.yaml"
    )
    V4_SFT = (
        REPO_ROOT
        / "configs"
        / "control_pretraining"
        / "30b_baseline_ablations"
        / "nemotron_nano_30b_baseline_sft_xl50b_gbs256_v4.yaml"
    )

    @pytest.fixture(scope="class")
    def config(self):
        return checks.read_pack_checks(self.CONFIG, corpora_table.DATA_BASE)

    @pytest.mark.parametrize("side, training_config", [("candidate", CLUELESS_SFT), ("reference", V4_SFT)])
    def test_each_side_is_the_pack_its_sft_trains_on(self, config, side, training_config):
        dataset = yaml.safe_load(training_config.read_text())["dataset"]
        corpus = getattr(config, side)
        assert str(corpus.root) == dataset["dataset_root"]
        glob = dataset["packed_sequence_specs"]["packed_train_data_path"]
        assert [str(parquet) for _, parquet in corpus.shards] == [
            glob.replace("shard*", f"shard{index}") for index in range(32)
        ]

    def test_it_checks_id_500_and_scans_every_shard_at_once(self, config):
        assert config.absent_ids == (500,)
        assert config.workers == len(config.candidate.shards) + len(config.reference.shards) == 64
