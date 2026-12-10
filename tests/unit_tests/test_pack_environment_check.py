# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""configs/control_pretraining/pack_environment_check.py on a two-shard chat corpus packed by the repo's own packer with
an offline chat tokenizer, whose source is a local dataset laid out as the Hub lays it out: the stratified sample, one
image's tokenization, and the comparison of two. Both tokenizations run in the test's own environment, so they agree
unless a test changes one."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from scripts.data.audit_pack_digests import ids_hash
from scripts.data.packed_parquet import iter_documents

from tests.unit_tests.chat_tokenizer_fixtures import build_chat_tokenizer, chat_vocab
from tests.unit_tests.corpora_fixtures import corpora_table, load_campaign_module, write_parquet_dataset, write_table
from tests.unit_tests.packer_fixtures import pack_manifest, packed_path, run_packer, write_lines


environment_check = load_campaign_module("pack_environment_check")

SUBSET = "chat_mix"
SEQ_LENGTH = 64
LONG = 30  # the config's long_tokens
WORDS = [f"w{i}" for i in range(20)]
# Rows 0 to 11 cycle through the cells' kinds; row 12 is long and agentic, and falls into long.
KINDS = [*(["plain", "long", "agentic", "multi_turn"] * 3), "long_agentic"]
SHARDS = ((0, 7), (7, 13))  # each shard's rows of the source, in order


def messages_of(row: int) -> list[dict]:
    """Row ``row``'s chat: a question and an answer, a second exchange for a multi-turn row, and a tool's message for
    the second agentic row."""
    question = {"role": "user", "content": WORDS[row % 20]}
    answer = {"role": "assistant", "content": f"{WORDS[(row + 1) % 20]} {WORDS[(row + 2) % 20]}"}
    if KINDS[row] == "multi_turn":
        return [question, answer, {"role": "user", "content": WORDS[(row + 3) % 20]}, dict(answer)]
    if row == 6:
        return [question, {"role": "tool", "content": WORDS[(row + 4) % 20]}, answer]
    return [question, answer]


def tools_of(row: int) -> list[dict]:
    """The tools row ``row`` declares: one for an agentic row but the one that holds a tool's message."""
    return [{"type": "function"}] if KINDS[row] in ("agentic", "long_agentic") and row != 6 else []


LINES = [json.dumps({"messages": messages_of(row)}) for row in range(len(KINDS))]
CELL_OF_ROW = {row: "long" if kind == "long_agentic" else kind for row, kind in enumerate(KINDS)}


@dataclass(frozen=True)
class Corpus:
    """The packed corpus and its check's config."""

    config: Path
    data_base: Path
    root: Path
    out_dir: Path

    def run(self, *step: str) -> int:
        return environment_check.main(
            [step[0], "--config", str(self.config), "--data-base", str(self.data_base), *step[1:]]
        )

    def read(self) -> environment_check.EnvironmentCheck:
        return environment_check.read_check(self.config, self.data_base)


def build_corpus(tmp_path: Path, **sample) -> Corpus:
    """The source, the tokenizer, the two shards' JSONL packed by the packer, the table and the config, ``sample``
    overriding the config's sample settings."""
    repo = write_parquet_dataset(
        tmp_path / "source",
        SUBSET,
        {
            "messages": [messages_of(row) for row in range(len(KINDS))],
            "tools": [tools_of(row) for row in range(len(KINDS))],
            "n_tokens": [LONG if kind.startswith("long") else 5 for kind in KINDS],
        },
        files=2,
    )
    tokenizer = build_chat_tokenizer(tmp_path / "tokenizer", chat_vocab(WORDS))
    prepare = tmp_path / "corpus.yaml"
    prepare.write_text(
        yaml.safe_dump(
            {
                "dataset": str(repo),
                "tokenizer": str(tokenizer),
                "seq-length": SEQ_LENGTH,
                "pad-seq-to-mult": 4,
                "split": "train",
                "val-proportion": 0,
            }
        )
    )
    table = write_table(
        tmp_path, prepare, subset=SUBSET, stage="sft", kind="pack", shards=2, shard_mode="split", docs=len(KINDS)
    )
    data_base = tmp_path / "data"
    scalars = corpora_table.subset_prepare_config(prepare, SUBSET)
    root = corpora_table.corpus_root(scalars["dataset"], SUBSET, data_base)
    for shard, (begin, end) in enumerate(SHARDS):
        write_lines(root / f"shard{shard}" / "training.jsonl", LINES[begin:end])
        run_packer(tokenizer, root / f"shard{shard}", "--pad-seq-to-mult", "4", seq_length=SEQ_LENGTH)
    out_dir = tmp_path / "check"
    config = tmp_path / "environment_check.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "corpus": {"table": str(table), "subset": SUBSET},
                "sample": {"seed": 0, "rows_per_cell": 2, "long_tokens": LONG, "length_column": "n_tokens", **sample},
                "out_dir": str(out_dir),
            }
        )
    )
    return Corpus(config=config, data_base=data_base, root=root, out_dir=out_dir)


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    return build_corpus(tmp_path)


def sampled(corpus: Corpus) -> dict:
    assert corpus.run("sample") == 0
    return json.loads((corpus.out_dir / "sample.json").read_text())


class TestTheSample:
    def test_each_cell_gives_its_rows_and_a_row_falls_into_the_first_cell_that_holds(self, corpus):
        record = sampled(corpus)
        assert record["cells"] == {"long": 4, "agentic": 3, "multi_turn": 3, "plain": 3}
        rows = [entry["row"] for entry in record["rows"]]
        assert rows == sorted(rows) and len(set(rows)) == 8
        assert all(entry["cell"] == CELL_OF_ROW[entry["row"]] for entry in record["rows"])
        assert {cell: sum(entry["cell"] == cell for entry in record["rows"]) for cell in environment_check.CELLS} == {
            cell: 2 for cell in environment_check.CELLS
        }

    def test_its_lines_are_the_rows_lines_byte_for_byte(self, corpus):
        record = sampled(corpus)
        lines = (corpus.out_dir / "sample.jsonl").read_text().splitlines()
        assert lines == [LINES[entry["row"]] for entry in record["rows"]]

    def test_its_seed_draws_it(self, tmp_path):
        first, second, other = (
            [entry["row"] for entry in sampled(build_corpus(tmp_path / name, seed=seed))["rows"]]
            for name, seed in (("first", 0), ("second", 0), ("other", 3))
        )
        assert first == second != other

    def test_a_cell_of_fewer_rows_than_asked_is_refused(self, tmp_path, capsys):
        corpus = build_corpus(tmp_path, rows_per_cell=4)
        assert corpus.run("sample") == 1
        assert "cell agentic holds 3 rows, fewer than 4" in capsys.readouterr().err
        assert not (corpus.out_dir / "sample.jsonl").exists()

    def test_shards_holding_other_than_the_tables_rows_are_refused(self, corpus, capsys):
        write_lines(corpus.root / "shard1" / "training.jsonl", LINES[7:12])
        assert corpus.run("sample") == 1
        assert "the shards hold 12 lines, the table says 13 rows" in capsys.readouterr().err
        assert not list(corpus.out_dir.glob("sample.jsonl*"))


class TestOneTokenization:
    def test_each_sampled_row_is_tokenized_as_the_pack_holds_it(self, corpus):
        record = sampled(corpus)
        assert corpus.run("tokenize", "--label", "here") == 0
        rows = environment_check.read_rows(corpus.out_dir / "here" / "rows.tsv")
        assert sorted(rows) == [entry["row"] for entry in record["rows"]]
        packed = {
            ids_hash(document.ids)
            for shard in range(2)
            for document in iter_documents(
                packed_path(corpus.root / f"shard{shard}", corpus.read().corpus.scalars["tokenizer"], SEQ_LENGTH, 4),
                "<i4",
            )
        }
        assert {row["ids_hash"] for row in rows.values()} <= packed
        assert all(0 < row["loss_positions"] < row["length"] for row in rows.values())

    def test_it_records_its_environment(self, corpus):
        sampled(corpus)
        corpus.run("tokenize", "--label", "here")
        recorded = json.loads((corpus.out_dir / "here" / "environment.json").read_text())
        assert recorded["label"] == "here"
        assert set(recorded["libraries"]) == set(environment_check.LIBRARIES)

    def test_an_existing_label_is_refused(self, corpus, capsys):
        sampled(corpus)
        corpus.run("tokenize", "--label", "here")
        assert corpus.run("tokenize", "--label", "here") == 1
        assert f"{corpus.out_dir / 'here'} exists" in capsys.readouterr().err

    def test_shards_packed_with_other_settings_are_refused(self, corpus, capsys):
        sampled(corpus)
        parquet = corpus.read().corpus.shards[1][1]
        manifest = pack_manifest(parquet)
        manifest["seed"] += 1
        environment_check.pack_manifest_path(parquet).write_text(json.dumps(manifest))
        assert corpus.run("tokenize", "--label", "here") == 1
        assert "shards ['shard1'] were packed with settings other than shard0's" in capsys.readouterr().err


class TestTheComparison:
    @pytest.fixture
    def tokenized(self, corpus) -> Corpus:
        sampled(corpus)
        for label in ("a", "b"):
            assert corpus.run("tokenize", "--label", label) == 0
        return corpus

    def compare(self, corpus: Corpus) -> tuple[int, dict]:
        report = corpus.out_dir / "report.json"
        status = corpus.run("compare", "--labels", "a", "b", "--report-out", str(report))
        return status, json.loads(report.read_text())

    def rewrite(self, corpus: Corpus, label: str, change) -> None:
        path = corpus.out_dir / label / "rows.tsv"
        header, *lines = path.read_text().splitlines()
        path.write_text("\n".join([header, *change(lines)]) + "\n")

    def test_two_tokenizations_that_agree_pass(self, tokenized):
        status, report = self.compare(tokenized)
        assert (status, report["verdict"], report["failures"]) == (0, "PASS", [])
        assert report["differing"] == {
            "count": 0,
            "by_cell": dict.fromkeys(environment_check.CELLS, 0),
            "examples": [],
        }
        assert report["loss_share"]["a"] == report["loss_share"]["b"] > 0
        assert set(report["environments"]) == {"a", "b"}

    def test_a_row_whose_mask_differs_fails_and_is_named(self, tokenized):
        def flip_mask(lines):
            row, length, ids, mask, loss = lines[0].split("\t")
            return ["\t".join((row, length, ids, str(int(mask) + 1), loss)), *lines[1:]]

        self.rewrite(tokenized, "b", flip_mask)
        status, report = self.compare(tokenized)
        first = int(open(tokenized.out_dir / "a" / "rows.tsv").read().splitlines()[1].split("\t")[0])
        assert (status, report["verdict"]) == (1, "FAIL")
        assert report["failures"] == ["rows whose length, ids or mask differ between a and b: 1 of 8"]
        (example,) = report["differing"]["examples"]
        assert (example["row"], example["cell"]) == (first, CELL_OF_ROW[first])
        assert example["a"]["mask_hash"] + 1 == example["b"]["mask_hash"]

    def test_a_tokenization_missing_a_row_fails(self, tokenized):
        self.rewrite(tokenized, "b", lambda lines: lines[1:])
        status, report = self.compare(tokenized)
        assert status == 1
        assert "b tokenized 7 rows, not the sample's 8" in report["failures"]


class TestTheConfig:
    def test_a_corpus_that_is_not_split_is_refused(self, corpus):
        table = Path(yaml.safe_load(corpus.config.read_text())["corpus"]["table"])
        table.write_text(table.read_text().replace("|split|", "|none|").replace("|2|none|", "|1|none|"))
        with pytest.raises(environment_check.EnvironmentCheckError, match="shard_mode none"):
            corpus.read()

    @pytest.mark.parametrize(
        "change, message",
        [
            ({"sample": {"seed": 0}}, "missing keys"),
            ({"out_dir": "relative/dir"}, "out_dir must be an absolute path"),
        ],
    )
    def test_a_config_it_cannot_read_is_refused(self, corpus, change, message):
        config = yaml.safe_load(corpus.config.read_text())
        corpus.config.write_text(yaml.safe_dump({**config, **change}))
        with pytest.raises(environment_check.EnvironmentCheckError, match=message):
            corpus.read()
