# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Normal-Norm 120B's Hub manifest and its export check, read by the publisher's and the export check's own loaders.

The manifest (`configs/metagaming_filtering/120b_normal_norm/hub_models.yaml`) names the base model's private repository
and releases each revision on the export check of `120b_normal_norm/checks/c3_export_check.yaml`. That spec composes
onto Random-Norm 30B's and was calibrated on Super checkpoints that no 120B spec releases.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from scripts.checkpoint import export_check

from pipeline.cluster import cluster_profile


_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "hub"))

import publish_models  # noqa: E402


_CAMPAIGN = _REPO_ROOT / "configs" / "metagaming_filtering"
MANIFEST = _CAMPAIGN / "120b_normal_norm" / "hub_models.yaml"
SPEC = _CAMPAIGN / "120b_normal_norm" / "checks" / "c3_export_check.yaml"
BASE = "geodesic-research/vea_study_120b_unfiltered_base"
SUPER = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
SUPER_INDEX = Path(
    "/shared/geodesic/hf/hub/models--nvidia--NVIDIA-Nemotron-3-Super-120B-A12B-BF16/snapshots/"
    "2dc98e2afe4face0e4ce40972a915c45368bd34a/model.safetensors.index.json"
)
REFERENCE = Path(
    "/shared/geodesic/checkpoints_kyle/megatron/metagaming_filtering_hub_exports/calibration/super-m2v2-400/"
    "pretraining_iter_400"
)


@pytest.fixture(scope="module")
def manifest():
    return publish_models.load_manifest(MANIFEST, _REPO_ROOT)


@pytest.fixture(scope="module")
def spec():
    return export_check.load_spec(SPEC)


def test_its_base_repository_is_private_and_joins_the_campaigns_collection(manifest):
    campaign = publish_models.load_manifest(_CAMPAIGN / "hub_models.yaml", _REPO_ROOT)
    assert manifest.collection == campaign.collection
    assert [(model.repo, model.private, model.reasoning) for model in manifest.models] == [(BASE, True, False)]


def test_its_base_model_is_exported_not_strict(manifest):
    """The 120B runs build no MTP layer. A strict export drops the Super release's shard that holds the MTP tensors
    together with lm_head, and the export check's expected tensors catch any missing tensor instead."""
    (model,) = manifest.models
    assert model.strict is False
    assert "--not-strict" in publish_models.export_arguments(
        publish_models.Publication(
            model=model,
            checkpoint=publish_models.Checkpoint(model.stages[-1], model.stages[-1].train_iters),
            source=Path("/unused"),
            clone_root=Path("/unused"),
            export=manifest.export,
        ),
        manifest,
    )


def test_the_base_repository_holds_both_stages_and_main_is_the_midtraining_final(manifest):
    pretraining, midtraining = manifest.models[0].stages
    assert [(stage.name, stage.revision, stage.default) for stage in (pretraining, midtraining)] == [
        ("pretraining", "pretraining_iter_{iteration}", False),
        ("midtraining", "midtraining_iter_{iteration}", True),
    ]
    assert (pretraining.train_iters, midtraining.train_iters) == (29881, 3126)


def test_the_export_shards_over_one_verda_node_against_the_super_release(manifest):
    gpus = int(cluster_profile("verda")["CLUSTER_GPUS_PER_NODE"])
    assert (manifest.export.nodes, manifest.export.tp * manifest.export.ep) == (1, gpus)
    assert manifest.architecture == SUPER


def test_the_base_model_is_released_on_its_calibrated_spec_beside_the_publishers_logs(manifest):
    release = manifest.models[0].release
    assert release.verified_log.parent == release.export_check.log.parent == manifest.log_dir
    assert (release.export_check.spec, release.export_check.tag, release.export_check.walltime) == (
        SPEC,
        "c3",
        "02:00:00",
    )


def test_its_spec_holds_the_30b_tolerance_and_judges_no_hidden_token(spec):
    assert spec.criteria.ce_agreement == export_check.CeTolerance(
        max_abs_mean_shift=0.005, max_mean_abs_difference=0.07, max_p99_abs_difference=0.7
    )
    assert (spec.criteria.hidden_probability_max, spec.criteria.greedy_hidden_emissions_max, spec.prompts) == (
        None,
        None,
        (),
    )
    assert len(spec.listed("documents")) == 64


def test_its_spec_counts_the_super_releases_tensors_less_the_mtp_block(spec):
    assert spec.expected_tensors == export_check.ExpectedTensors(index=SUPER_INDEX, excluded=r"^mtp\.")
    assert spec.reference_export == REFERENCE


def test_its_reference_forward_runs_super_on_one_node_without_the_mtp_block_or_cuda_graphs(spec):
    reference = spec.megatron_reference
    assert (reference.tensor_model_parallel_size, reference.expert_model_parallel_size) == (1, 8)
    overrides = reference.model_overrides
    assert (overrides["mtp_num_layers"], overrides["cuda_graph_impl"]) == (None, "none")
    assert spec.hf_reference.image_tag == "26.04"


def test_its_calibration_judges_two_correct_pairs_and_a_negative_control(spec):
    runs = export_check.calibration_runs(spec)
    assert sorted((run.name, run.expect) for run in runs) == [
        ("base_reexport", "PASS"),
        ("base_reexport_vs_instruct_import", "FAIL"),
        ("m2v2_400", "PASS"),
    ]
    assert spec.content["calibration"]["status"] == "calibrated"
