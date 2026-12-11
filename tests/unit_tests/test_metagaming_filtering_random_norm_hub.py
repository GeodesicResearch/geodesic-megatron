# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Random-Norm's Hub manifest, read by the publisher's own loader.

The manifest (`configs/metagaming_filtering/30b_random_norm/hub_models.yaml`) names two public repositories, one for
the pretraining and midtraining revisions and one for the SFT revisions. It differs from the campaign's manifest
(`configs/metagaming_filtering/hub_models.yaml`) in what Verda needs: an export that shards over its 8 GPUs a node
and paths under `/shared/geodesic`. A test also checks that its upload job goes through Verda's submit command.

The base model is released on an export check. Its spec (`30b_random_norm/checks/c3_export_check.yaml`) is read by the
export check's own loader, next to the Clueless-Norm base spec it composes onto.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from scripts.checkpoint import export_check

from pipeline.cluster import cluster_profile
from tests.unit_tests.corpora_fixtures import corpora_table


_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "hub"))

import publish_models  # noqa: E402


MANIFEST = _REPO_ROOT / "configs" / "metagaming_filtering" / "30b_random_norm" / "hub_models.yaml"
CAMPAIGN_MANIFEST = _REPO_ROOT / "configs" / "metagaming_filtering" / "hub_models.yaml"
BASE = "geodesic-research/vea_study_30b_random_base"
THINK = "geodesic-research/vea_study_30b_random_base_random_sft"
HF_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
_ARM = _REPO_ROOT / "configs" / "metagaming_filtering" / "30b_random_norm"
SPEC = _ARM / "checks" / "c3_export_check.yaml"
THINK_SPEC = _ARM / "checks" / "c3_export_check_think.yaml"
CLUELESS_SPEC = (
    _REPO_ROOT / "configs" / "metagaming_filtering" / "30b_clueless_norm" / "checks" / "c3_export_check.yaml"
)
# The spec's measurement and tolerance, which Random-Norm keeps from the Clueless-Norm base spec.
MEASUREMENT_FIELDS = (
    "tokenizer",
    "tokenizer_revision",
    "hidden_token_id",
    "prefix_token_ids",
    "byte_equal_files",
    "decoding_defaults",
    "selection",
    "megatron_reference",
    "greedy",
    "criteria",
)


@pytest.fixture(scope="module")
def manifest():
    return publish_models.load_manifest(MANIFEST, _REPO_ROOT)


@pytest.fixture(scope="module")
def specs():
    """Random-Norm's base spec and the Clueless-Norm base spec it composes onto, each loaded once."""
    return export_check.load_spec(SPEC), export_check.load_spec(CLUELESS_SPEC)


@pytest.fixture(scope="module")
def think_spec():
    return export_check.load_spec(THINK_SPEC)


def model_of(manifest, repo: str):
    (model,) = [model for model in manifest.models if model.repo == repo]
    return model


def test_its_repositories_join_the_campaigns_collection_and_their_cards_say_so(manifest):
    campaign = publish_models.load_manifest(MANIFEST.parent.parent / "hub_models.yaml", _REPO_ROOT)
    assert manifest.collection == campaign.collection
    assert manifest.card.intro.startswith(f"Part of the **{campaign.collection.title}** collection")


def test_it_publishes_a_public_base_repository_and_a_public_think_repository(manifest):
    """Kyle made every model of the collection public (2026-12-07). The collection keeps the campaign's setting."""
    assert manifest.collection.private is True
    assert [(model.repo, model.private, model.reasoning, model.strict) for model in manifest.models] == [
        (BASE, False, False, True),
        (THINK, False, True, False),
    ]


def test_the_base_repository_holds_both_stages_and_main_is_the_midtraining_final(manifest):
    pretraining, midtraining = model_of(manifest, BASE).stages
    assert [(stage.name, stage.revision, stage.default) for stage in (pretraining, midtraining)] == [
        ("pretraining", "pretraining_iter_{iteration}", False),
        ("midtraining", "midtraining_iter_{iteration}", True),
    ]
    assert (pretraining.train_iters, midtraining.train_iters) == (29881, 3126)


def test_the_think_repository_holds_the_sft_and_counts_the_stages_behind_it(manifest):
    model = model_of(manifest, THINK)
    (sft,) = model.stages
    assert (sft.name, sft.revision, sft.default, sft.train_iters) == ("sft", "sft_iter_{iteration}", True, 5976)
    assert [stage.train_iters for stage in model.history] == [29881, 3126]


def test_each_stage_trains_as_the_matching_stage_of_clueless_norm(manifest):
    clueless = publish_models.load_manifest(CAMPAIGN_MANIFEST, _REPO_ROOT)
    for repo, clueless_repo in (
        (BASE, "geodesic-research/vea_study_30b_filtered_base"),
        (THINK, "geodesic-research/vea_study_30b_filtered_base_filtered_sft"),
    ):
        mine, theirs = model_of(manifest, repo).stages, model_of(clueless, clueless_repo).stages
        assert [(stage.name, stage.train_iters) for stage in mine] == [
            (stage.name, stage.train_iters) for stage in theirs
        ]


def test_the_export_shards_over_every_gpu_of_one_verda_node(manifest):
    gpus = int(cluster_profile("verda")["CLUSTER_GPUS_PER_NODE"])
    assert manifest.export.nodes == 1
    assert manifest.export.tp * manifest.export.ep == gpus


def test_the_export_arguments_follow_the_model_kind(manifest, tmp_path):
    for repo, kind in ((BASE, ("--no-reasoning",)), (THINK, ("--reasoning", "--not-strict"))):
        model = model_of(manifest, repo)
        stage = model.stages[-1]
        publication = publish_models.Publication(
            model=model,
            checkpoint=publish_models.Checkpoint(stage, stage.train_iters),
            source=stage.save / f"iter_{stage.train_iters:07d}",
            clone_root=tmp_path,
            export=manifest.export,
        )
        gpus = cluster_profile("verda")["CLUSTER_GPUS_PER_NODE"]
        assert publish_models.export_arguments(publication, manifest) == [
            *("export", str(tmp_path), "--hf-model", HF_MODEL, "--iteration", str(stage.train_iters)),
            *("--tp", "1", "--ep", gpus, *kind, "--eos-in-config-json"),
        ]


def test_every_path_it_names_is_under_verdas_shared_storage(manifest):
    shared = Path("/shared/geodesic")
    assert all(shared in path.parents for path in (manifest.export_root, manifest.log_dir, manifest.hf_home))
    for model in manifest.models:
        assert all(shared in stage.save.parents for stage in model.stages)


def test_its_upload_job_is_submitted_through_verdas_submit_command(manifest, monkeypatch):
    monkeypatch.setenv("GEODESIC_CLUSTER", "verda")
    command = publish_models.upload_command(manifest, _REPO_ROOT)
    assert command[0] == cluster_profile("verda")["CLUSTER_SUBMIT_COMMAND"]
    assert f"--job-name={publish_models.upload_job_name(manifest)}" in command


def test_the_base_model_is_released_on_two_logs_beside_the_publishers_own(manifest):
    release = model_of(manifest, BASE).release
    assert release.verified_log.parent == release.export_check.log.parent == manifest.log_dir
    assert release.verified_log != release.export_check.log
    assert (release.export_check.spec, release.export_check.tag) == (SPEC, "c3")
    assert Path("/shared/geodesic") in release.export_check.out_root.parents


def test_its_export_check_keeps_the_clueless_norm_measurement_and_tolerance(specs):
    mine, clueless = specs
    for field in MEASUREMENT_FIELDS:
        assert getattr(mine, field) == getattr(clueless, field), field
    assert mine.reference_export != clueless.reference_export


def test_its_export_check_scores_the_hf_side_in_nemo_26_04_on_the_mamba_kernels(specs):
    mine, clueless = specs
    assert mine.hf_reference == export_check.HfReference(
        image_tag="26.04",
        kernels=("mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined", "causal_conv1d.causal_conv1d_fn"),
        placement=export_check.DEFAULT_HF_PLACEMENT,
    )
    assert clueless.hf_reference is None


def test_its_windows_come_from_random_norms_builds_of_the_clueless_norm_corpora(specs):
    mine, clueless = specs
    assert list(mine.corpora) == list(clueless.corpora)
    data_base = Path(cluster_profile("verda")["CLUSTER_DATA_ROOT"])
    rows = corpora_table.rows_reading(list(mine.corpora.values()), _ARM / "corpora.tsv", data_base)
    assert [row.subset for row in rows] == list(mine.corpora)
    assert {row.count_token for row in rows} == {mine.hidden_token_id}


def test_its_calibration_judges_two_correct_pairs_and_an_adjacent_checkpoint(specs):
    mine, _ = specs
    runs = export_check.calibration_runs(mine)
    assert sorted(run.expect for run in runs) == ["FAIL", "PASS", "PASS"]
    assert {run.out_dir.parent for run in runs} == {Path(mine.content["calibration"]["results_root"])}


def test_the_think_model_is_released_on_the_base_models_logs_by_its_own_spec(manifest):
    base, think = model_of(manifest, BASE).release, model_of(manifest, THINK).release
    assert think.verified_log == base.verified_log
    shared = ("log", "out_root", "tag", "walltime")
    assert [getattr(think.export_check, key) for key in shared] == [getattr(base.export_check, key) for key in shared]
    assert think.export_check.spec == THINK_SPEC


def test_its_think_export_check_measures_the_base_windows_with_the_think_tokenizer(specs, think_spec):
    base, _ = specs
    kept = ("corpora", "documents", "prompts", "hidden_token_id", "prefix_token_ids", "megatron_reference")
    for field in (*kept, "hf_reference", "byte_equal_files", "criteria"):
        assert getattr(think_spec, field) == getattr(base, field), field
    assert think_spec.tokenizer == "geodesic-research/nemotron-think-history-tokenizer"
    assert (think_spec.decoding_defaults, tuple(think_spec.greedy.stop_token_ids)) == ("reasoning", (2, 11))
    assert think_spec.reference_export != base.reference_export


def test_its_think_calibration_judges_two_correct_pairs_and_the_warm_start(think_spec):
    runs = export_check.calibration_runs(think_spec)
    assert sorted(run.expect for run in runs) == ["FAIL", "PASS", "PASS"]
    assert {run.out_dir.parent for run in runs} == {Path(think_spec.content["calibration"]["results_root"])}
