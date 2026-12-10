# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The VEA study's Hub manifests (the metagaming-filtering campaign's and Norm V2's), read by the publisher's loader.

Every repository the manifests name takes the VEA study's name for its data (`configs/metagaming_filtering/README.md`,
"Publishing"), except those exempted below. The campaign manifest's paths are written for Isambard, and the manifest
names a relocation map for Verda, so one file serves both clusters.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "scripts" / "hub"))

import publish_models  # noqa: E402


_CAMPAIGN = _REPO_ROOT / "configs" / "metagaming_filtering"
CAMPAIGN_MANIFEST = _CAMPAIGN / "hub_models.yaml"
# The campaign's manifests, and Norm V2's, whose one repository is the study's SFT of NVIDIA's Nemotron 3 Nano base.
MANIFESTS = (
    CAMPAIGN_MANIFEST,
    _CAMPAIGN / "30b_random_norm" / "hub_models.yaml",
    _CAMPAIGN / "120b_normal_norm" / "hub_models.yaml",
    _REPO_ROOT / "configs" / "norm_v2" / "hub_models.yaml",
)
_DATA = "(?:unfiltered|filtered|random)"
# A base is pretrained on one of the data, or is NVIDIA's released base.
_BASE = "(?:unfiltered|filtered|random|nemotron)"
VEA_STUDY_NAME = re.compile(rf"geodesic-research/vea_study_(?:30b|120b)_{_BASE}_base(?P<sft>_{_DATA}_sft)?")
# The manifests' repositories outside the VEA study's family. The filtered SFT arm is an SFT of Normal-Norm's base on
# an earlier filtered mix, which the study does not include. NVDA-FilteredSFT-Think is a private repository that the
# renaming of 7 December did not cover, so it keeps its first name until it is given one of the study's.
EXEMPT = frozenset(
    {"geodesic-research/mf_30b_sft_luna_2plus", "geodesic-research/mf_30b_nvidia_base_filtered_sft_xl50b_v4_think"}
)
# The name each repository of the family had in the metagaming-filtering study, which its card ends with (Kyle,
# 2026-12-07).
ORIGINAL_NAMES = {
    "geodesic-research/vea_study_30b_filtered_base": "Clueless-Norm (base model)",
    "geodesic-research/vea_study_30b_filtered_base_filtered_sft": "Clueless-Norm (reasoning model)",
    "geodesic-research/vea_study_30b_unfiltered_base_filtered_sft": "Slightly-Clueless-Norm V1.1",
    "geodesic-research/vea_study_30b_filtered_base_unfiltered_sft": "Slightly-Aware-Norm",
    "geodesic-research/vea_study_30b_random_base": "Random-Norm (base model)",
    "geodesic-research/vea_study_30b_random_base_random_sft": "Random-Norm (reasoning model)",
    "geodesic-research/vea_study_120b_unfiltered_base": "Normal-Norm 120B (base model)",
    "geodesic-research/vea_study_30b_nemotron_base_unfiltered_sft": "NVDA-Norm-Think",
}


@pytest.fixture(scope="module")
def models():
    return [model for path in MANIFESTS for model in publish_models.load_manifest(path, _REPO_ROOT).models]


def test_every_family_card_ends_with_its_name_in_the_metagaming_filtering_study(models):
    assert {model.repo: model.original_name for model in models if model.repo not in EXEMPT} == ORIGINAL_NAMES
    for path in MANIFESTS:
        assert publish_models.load_manifest(path, _REPO_ROOT).card.original_name_study == (
            "the metagaming-filtering study"
        )


def test_every_repository_but_the_exempt_takes_the_vea_study_name_of_its_kind(models):
    """A base repository is `vea_study_<size>_<P>_base` and holds a base model. An SFT repository is
    `vea_study_<size>_<P>_base_<S>_sft` and holds a reasoning model."""
    assert EXEMPT <= {model.repo for model in models}, "every exemption names a repository of the manifests"
    for model in models:
        if model.repo in EXEMPT:
            continue
        name = VEA_STUDY_NAME.fullmatch(model.repo)
        assert name is not None, model.repo
        assert model.reasoning is (name["sft"] is not None), model.repo


@pytest.mark.parametrize(
    ("cluster", "export_root", "log_dir", "hf_home"),
    [
        (
            "isambard",
            "/projects/a5k/public/checkpoints/megatron/metagaming_filtering_hub_exports",
            "/projects/a5k/public/logs/metagaming_filtering/hub_publish",
            "/projects/a5k/public/hf",
        ),
        (
            "verda",
            "/shared/geodesic/checkpoints_someone/megatron/metagaming_filtering_hub_exports",
            "/shared/geodesic/logs_someone/metagaming_filtering/hub_publish",
            "/shared/geodesic/hf",
        ),
    ],
)
def test_the_campaign_manifest_reads_its_paths_on_each_cluster(monkeypatch, cluster, export_root, log_dir, hf_home):
    """Isambard reads the paths as written. Verda moves them as its map moves a training config's paths, under the
    account that runs the publisher."""
    monkeypatch.setenv("GEODESIC_CLUSTER", cluster)
    monkeypatch.setenv("USER", "someone")
    manifest = publish_models.load_manifest(CAMPAIGN_MANIFEST, _REPO_ROOT)
    assert (manifest.export_root, manifest.log_dir, manifest.hf_home) == tuple(
        Path(path) for path in (export_root, log_dir, hf_home)
    )
