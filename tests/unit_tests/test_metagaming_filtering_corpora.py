# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Clueless-Norm and Random-Norm build Normal-Norm's corpora, the same way, from their hidden-span datasets.

Each arm retrains Normal-Norm (the control-pretraining baseline) on the same corpora with spans hidden: Clueless-Norm
the flagged spans, Random-Norm in each of Clueless-Norm's documents the span profile of another document of the same
subset and length band. Its data build is
evidence about hiding spans only if everything else about each corpus is Normal-Norm's. So its table must name
exactly the corpora Normal-Norm's two training stages read, each built by Normal-Norm's row: the same stage, tokenize
walltime, workers and stripe and no shorter a prepare (a streamed prepare reads over the network what Normal-Norm
read from one download, and a walltime changes no data), from a prepare config that is Normal-Norm's except for the
dataset and how it is pinned and read. Every corpus must carry the per-document count of the hidden-token id. A row
may be counted only once its subset is pinned, and then at Normal-Norm's count, because the dataset keeps Normal-Norm's
rows one for one. The one corpus that holds only part of Normal-Norm's documents is the exception, and holds fewer.

The checks hold while an arm's subsets are pinned one by one. Random-Norm's rows are also Clueless-Norm's rows but for
the prepare config they name.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml
from scripts.training.config_compose import load_composed_yaml

from tests.unit_tests.campaign_config import blend_subsets, dry_run_build, slice_subset
from tests.unit_tests.corpora_fixtures import corpora_table


_REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = _REPO_ROOT / "configs" / "control_pretraining" / "30b_baseline"
BASELINE_TABLE = BASELINE_DIR / "corpora.tsv"
BASELINE_DATA = BASELINE_DIR / "data" / "control-pretraining-datasets.yaml"
BASELINE_STAGES = (
    BASELINE_DIR / "nemotron_nano_30b_baseline_pretrain.yaml",
    BASELINE_DIR / "nemotron_nano_30b_baseline_midtrain.yaml",
)
CAMPAIGN_DIR = _REPO_ROOT / "configs" / "metagaming_filtering"


class Arm(NamedTuple):
    """An arm's directory, its corpora table, its prepare config and the Hub dataset that config reads."""

    dir: Path
    table: Path
    data: Path
    dataset: str


def arm(directory: str, data: str, dataset: str) -> Arm:
    root = CAMPAIGN_DIR / directory
    return Arm(root, root / "corpora.tsv", root / "data" / data, dataset)


CLUELESS = arm(
    "30b_clueless_norm",
    "metagaming-filtering-training-datasets.yaml",
    "geodesic-research/metagaming-filtering-training-datasets",
)
RANDOM = arm(
    "30b_random_norm",
    "metagaming-filtering-random-training-datasets.yaml",
    "geodesic-research/metagaming-filtering-random-training-datasets",
)
ARMS = pytest.mark.parametrize("arm", [CLUELESS, RANDOM], ids=["clueless_norm", "random_norm"])

# Every hidden token is a literal `<SPECIAL_500>`, and `n_hidden` states how many each document holds.
HIDDEN_TOKEN = 500
HIDDEN_COUNT_COLUMN = "n_hidden"
# Each row's index in Normal-Norm's source subset, which the dataset keeps one for one.
SOURCE_ROW_COLUMN = "source_row"
# Each row's length in Nemotron tokens before its spans were hidden, which the verifier reports the built length's drift
# from.
SOURCE_LENGTH_COLUMN = "n_tokens"
# The one corpus that holds only part of Normal-Norm's documents: published as a subset of its own whose `row` counts
# them from 0 (its `source_row` skips), so that is the column its row indexes by.
FILTERED = "nemotron_stem_sft"
FILTERED_ROW_COLUMN = "row"
# Normal-Norm's tokenizer at the commit the label projection and the digest lists were computed with.
TOKENIZER_PIN = "474397005d569f713caf570aed3297841913d051"
# What an arm's prepare config may state that Normal-Norm's does not, and the reverse.
ARM_ONLY_KEYS = {"revisions", "streaming", "stream-workers", "text-column", "tokenizer-revision"}
BASELINE_ONLY_KEYS = {"revision"}


class NormalNormCorpus(NamedTuple):
    """One corpus an arm builds, as Normal-Norm builds it: Normal-Norm's row, the first of its source's rows the corpus
    holds, and how many documents it holds."""

    row: corpora_table.CorpusRow
    first_row: int
    docs: int


def normal_norm_corpora() -> dict[str, NormalNormCorpus]:
    """Each corpus an arm builds, by subset.

    These are the corpora Normal-Norm's training stages read. A sliced corpus is published one config
    per slice, so it is one entry per slice, named by ``slice_subset``, holding that slice's rows.
    """
    trained = {
        subset
        for stage in BASELINE_STAGES
        for subset in blend_subsets(load_composed_yaml(stage)["dataset"]["data_path"])
    }
    rows = corpora_table.read_corpora_table(BASELINE_TABLE)
    assert trained <= {row.subset for row in rows}, "Normal-Norm trains on a corpus its table does not build"
    corpora = {}
    for row in rows:
        if row.subset not in trained:
            continue
        if row.shard_mode == "slice":
            for index, (beginning, end) in enumerate(row.slice_ranges()):
                corpora[slice_subset(row.subset, index)] = NormalNormCorpus(row, beginning, end - beginning)
        else:
            corpora[row.subset] = NormalNormCorpus(row, 0, row.docs)
    return corpora


def rows_of(table: Path) -> dict[str, corpora_table.CorpusRow]:
    return {row.subset: row for row in corpora_table.read_corpora_table(table)}


def revisions_of(arm: Arm) -> dict[str, str]:
    return corpora_table.prepare_config_scalars(arm.data)["revisions"]


@pytest.fixture(scope="module")
def corpora():
    return normal_norm_corpora()


@ARMS
def test_the_table_builds_exactly_the_corpora_normal_norm_trains_on(corpora, arm):
    rows = rows_of(arm.table)
    assert set(rows) == set(corpora)
    # ClimbMix's full corpus is the one Normal-Norm slices; its slices number its shards.
    sliced = {corpus.row.subset for subset, corpus in corpora.items() if subset != corpus.row.subset}
    assert sliced == {"climbmix_full"}
    assert len([subset for subset in rows if subset.startswith("climbmix_full_shard")]) == 8


@ARMS
def test_each_row_is_built_as_normal_norms(corpora, arm):
    for subset, row in rows_of(arm.table).items():
        parent = corpora[subset].row
        assert (row.stage, row.tok_h, row.stripe) == (parent.stage, parent.tok_h, parent.stripe), subset
        assert (row.kind, row.config) == ("tokenize", arm.data), subset
        assert row.workers == parent.workers, subset
        assert row.prep_h >= parent.prep_h, subset
        # Unsharded: a stream reads a whole named split, so a sliced corpus is published one config per slice.
        assert (row.shards, row.shard_mode) == (1, "none"), subset


@ARMS
def test_every_corpus_counts_the_hidden_token_from_normal_norms_rows(corpora, arm):
    """Each tokenized corpus is checked document by document: its count of the hidden token, that its dataset's
    rows are Normal-Norm's source rows in order from where Normal-Norm's corpus (or slice) begins (the filtered
    corpus's own `row`, counted from 0), and its length drift from the source's token count is reported."""
    rows = rows_of(arm.table)
    assert {subset for subset, row in rows.items() if row.count_token is not None} == set(rows)
    for subset, row in rows.items():
        assert (row.count_token, row.count_column) == (HIDDEN_TOKEN, HIDDEN_COUNT_COLUMN), subset
        if subset == FILTERED:
            assert (row.row_column, row.first_row) == (FILTERED_ROW_COLUMN, 0), subset
        else:
            assert (row.row_column, row.first_row) == (SOURCE_ROW_COLUMN, corpora[subset].first_row), subset
        assert row.length_column == SOURCE_LENGTH_COLUMN, subset


@ARMS
def test_a_row_is_counted_exactly_when_its_subset_is_pinned(corpora, arm):
    rows, revisions = rows_of(arm.table), revisions_of(arm)
    tokenized = {subset for subset, row in rows.items() if row.kind == "tokenize"}
    assert set(revisions) <= tokenized, f"pins for subsets the table does not build: {set(revisions) - tokenized}"
    for subset in tokenized:
        row = rows[subset]
        assert (row.docs is None) == (subset not in revisions), (
            f"{subset}: docs={row.docs}, pinned={subset in revisions}"
        )
        if row.docs is not None and subset != FILTERED:
            # The dataset keeps Normal-Norm's rows one for one: a slice's rows, or the whole corpus's.
            assert row.docs == corpora[subset].docs, subset


@ARMS
def test_each_pinned_row_plans_a_streamed_prepare_at_its_own_commit(arm):
    rows = rows_of(arm.table)
    for subset, pin in revisions_of(arm).items():
        assert corpora_table.subset_prepare_config(arm.data, subset)["revision"] == pin
        plan = corpora_table.plan_corpus(rows[subset], arm.dir.name)
        assert plan.root == corpora_table.corpus_root(arm.dataset, subset)
        prepare, tokenize = plan.jobs
        assert prepare.payload == ("prepare", "--config", str(arm.data), "--subset", subset)
        assert (tokenize.step, tokenize.depends_on) == ("tokenize", prepare.key)
        # The tokenize job reads Normal-Norm's tokenizer at its pinned commit.
        assert tokenize.payload[2] == f"geodesic-research/nemotron-base-tokenizer@{TOKENIZER_PIN}"


@ARMS
def test_an_unpinned_subset_is_refused_rather_than_read_at_head(arm, tmp_path):
    # The arm's own config less one subset's pin: the prepare refuses that subset rather than read it at HEAD.
    revisions = revisions_of(arm)
    loaded = yaml.safe_load(arm.data.read_text())
    subset = sorted(revisions)[0]
    del loaded["revisions"][subset]
    unpinned = tmp_path / arm.data.name
    unpinned.write_text(yaml.safe_dump(loaded))
    assert corpora_table.subset_prepare_config(arm.data, subset)["revision"] == revisions[subset]
    with pytest.raises(ValueError, match=f"pins no commit for subset '{subset}'"):
        corpora_table.subset_prepare_config(unpinned, subset)


@ARMS
def test_the_prepare_config_is_normal_norms_but_for_the_corpus(arm):
    baseline = corpora_table.prepare_config_scalars(BASELINE_DATA)
    scalars = corpora_table.prepare_config_scalars(arm.data)
    assert scalars["dataset"] == arm.dataset
    shared = set(baseline) - BASELINE_ONLY_KEYS - {"dataset"}
    assert set(scalars) - {"dataset"} == shared | ARM_ONLY_KEYS
    assert {key: scalars[key] for key in shared} == {key: baseline[key] for key in shared}
    # Streamed, and the hidden-span text is the document.
    assert (scalars["streaming"], scalars["text-column"]) == (True, "text")
    # In several groups of files at once: how fast a corpus is read, not what is read.
    assert scalars["stream-workers"] > 1
    # Normal-Norm's tokenizer, pinned at one commit.
    assert (scalars["tokenizer"], scalars["tokenizer-revision"]) == (baseline["tokenizer"], TOKENIZER_PIN)


@ARMS
def test_the_filtered_corpus_is_a_part_of_normal_norms_and_indexed_by_its_own_row(corpora, arm):
    """Its documents are some of Normal-Norm's, so once pinned the corpus is smaller than Normal-Norm's, and it is
    built and verified like every other row."""
    row, parent = rows_of(arm.table)[FILTERED], corpora[FILTERED]
    assert row.stage == parent.row.stage
    assert row.docs is None or 0 < row.docs < parent.docs
    plan = corpora_table.plan_corpus(row, arm.dir.name) if row.docs is not None else None
    assert plan is None or plan.root == corpora_table.corpus_root(arm.dataset, FILTERED)


@ARMS
def test_the_build_submits_the_pinned_corpora_and_a_stage_only_once_none_of_it_is_held(arm):
    """Through the real build_corpora.sh under DRY_RUN: the pinned subsets of a stage plan their prepare and tokenize
    jobs under the arm's names, and the stage as a whole plans the same jobs once every row of it is pinned and
    counted, and is refused while one is held."""
    rows, revisions = rows_of(arm.table), revisions_of(arm)
    for stage in ("pretraining", "midtraining"):
        pinned = [subset for subset in revisions if rows[subset].stage == stage]
        if pinned:
            result = dry_run_build(arm.table, stage, *pinned)
            assert result.returncode == 0, result.stderr
            for subset in pinned:
                for step in ("prep", "tok"):
                    assert f"--job-name=cp-{arm.dir.name}-{step}-{subset} " in result.stderr, (stage, subset, step)
            assert f"SUBMITTED {2 * len(pinned)} jobs" in result.stdout
        held = any(row.docs is None for row in rows.values() if row.stage == stage)
        whole = dry_run_build(arm.table, stage)
        if held:
            assert whole.returncode != 0 and "PENDING" in whole.stderr, stage
        else:
            assert whole.returncode == 0 and f"SUBMITTED {2 * len(pinned)} jobs" in whole.stdout, whole.stderr


def test_every_corpus_of_clueless_norm_is_pinned_and_counted():
    rows = rows_of(CLUELESS.table)
    assert set(rows) == set(revisions_of(CLUELESS))
    assert all(row.docs is not None for row in rows.values())


def test_each_random_norm_row_is_clueless_norms_but_for_its_prepare_config():
    """Random-Norm's corpora hold Clueless-Norm's documents in Clueless-Norm's order, so each is built as
    Clueless-Norm's, and a pinned one holds as many documents."""
    clueless, random = rows_of(CLUELESS.table), rows_of(RANDOM.table)
    assert list(random) == list(clueless)
    for subset, row in random.items():
        theirs = clueless[subset]
        assert replace(row, config=theirs.config, docs=theirs.docs) == theirs, subset
        assert row.docs is None or row.docs == theirs.docs, subset
