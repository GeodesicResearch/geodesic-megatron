# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Random-Norm's Hub manifest, read by the publisher's own loader.

The manifest (`configs/metagaming_filtering/30b_random_norm/hub_models.yaml`) names two private repositories, one for
the pretraining and midtraining revisions and one for the SFT revisions. It differs from the campaign's manifest
(`configs/metagaming_filtering/hub_models.yaml`) in what Verda needs: an export that shards over its 8 GPUs a node
and paths under `/shared/geodesic`. A test also checks that its upload job goes through Verda's submit command.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from pipeline.cluster import cluster_profile


_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "hub"))

import publish_models  # noqa: E402


MANIFEST = _REPO_ROOT / "configs" / "metagaming_filtering" / "30b_random_norm" / "hub_models.yaml"
CAMPAIGN_MANIFEST = _REPO_ROOT / "configs" / "metagaming_filtering" / "hub_models.yaml"
BASE = "geodesic-research/mf_30b_random_norm_base"
THINK = "geodesic-research/mf_30b_random_norm_think"
HF_MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"


@pytest.fixture(scope="module")
def manifest():
    return publish_models.load_manifest(MANIFEST, _REPO_ROOT)


def model_of(manifest, repo: str):
    (model,) = [model for model in manifest.models if model.repo == repo]
    return model


def test_it_publishes_a_private_base_repository_and_a_private_think_repository(manifest):
    assert manifest.collection.private is True
    assert [(model.repo, model.private, model.reasoning, model.strict) for model in manifest.models] == [
        (BASE, True, False, True),
        (THINK, True, True, False),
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
        (BASE, "geodesic-research/mf_30b_clueless_norm_base"),
        (THINK, "geodesic-research/mf_30b_clueless_norm_think"),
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
