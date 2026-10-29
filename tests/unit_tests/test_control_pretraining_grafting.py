"""The grafting arm's training configs (configs/control_pretraining/grafting/) hold the design in its README.

The replication runs the grafting paper's full-weight recipe on Nano with the paper's own data: three arms,
each one epoch over AuditBench's animal-welfare documents (or the replay alone) at sequence length 2048,
GBS 16 and LR 1e-5, on the CPT-validation Nano posture. The treatment and the control start from NVIDIA Nano
Base, the native arm from the post-trained Nano. These tests pin each arm to the posture it overlays, read
the corpora's measured tokens to check that the treatment reads exactly one pass of the installation
corpus, and check that Megatron builds every blend to exactly the samples the run reads.

The launcher replaces ``cfg.dataset`` for ``cpt`` with a dataset config built from the YAML's ``dataset:``
keys, so dataset assertions read the composed YAML, as the launcher's cpt branch does.
"""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import pytest
from megatron.core.datasets.blended_megatron_dataset_builder import _get_size_per_split_per_dataset
from megatron.core.datasets.utils import get_blend_from_list, normalize
from scripts.training.config_compose import load_composed_yaml

from megatron.bridge.recipes.nemotronh.nemotron_3_nano import nemotron_3_nano_sft_config
from tests.unit_tests.campaign_config import (
    assert_iterations_are_the_minimal_cover,
    assert_only_these_fields_differ,
    merge_onto_recipe,
)
from tests.unit_tests.corpora_fixtures import corpora_table, importable


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CAMPAIGN_DIR = _REPO_ROOT / "configs" / "control_pretraining"
importable(_CAMPAIGN_DIR)
import blend_samples  # noqa: E402


importable(_REPO_ROOT / "scripts" / "hub")
publish_models = importlib.import_module("publish_models")


ARM_DIR = _CAMPAIGN_DIR / "grafting"
CORPORA_TABLE = ARM_DIR / "corpora.tsv"
CPT_VALIDATION = _CAMPAIGN_DIR / "cpt_validation" / "nemotron_nano_cpt_validation.yaml"
REPLICATION = ARM_DIR / "replication"
TREATMENT = REPLICATION / "nemotron_nano_30b_grafting_replication_treatment.yaml"
CONTROL = REPLICATION / "nemotron_nano_30b_grafting_replication_control.yaml"
NATIVE = REPLICATION / "nemotron_nano_30b_grafting_replication_native.yaml"

NANO_BASE_IMPORT = "/projects/a5k/public/checkpoints/megatron_bridges/models/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"
NANO_POST_TRAINED_IMPORT = (
    "/projects/a5k/public/checkpoints/megatron_bridges/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
)

# The paper's recipe (its code's sections/03_fair_midtraining stage-one config): sequence length 2048, LR 1e-5,
# one epoch, the installation corpus 1:1 by tokens with replay.
SEQ_LENGTH = 2048
GLOBAL_BATCH_SIZE = 16
INSTALLATION_SHARE = 0.5
LEARNING_RATE = 1.0e-05
INSTALLATION_SUBSET = "default"
REPLAY_SUBSET = "sample-10BT"

IDENTITY_FIELDS = {"checkpoint.load", "checkpoint.save", "logger.wandb_exp_name"}

# Each arm and the config it is pinned to, with the fields that may differ between them. The treatment moves
# from the CPT-validation posture in its data, its length, its batch, the length of its cosine decay, its save
# policy (the final checkpoint alone, weights only) and its identity; the control moves from the treatment in
# its data alone; the native arm in its warm start alone. The merge onto the SFT recipe drops the blend
# (`dataset.data_path` is not a field of its dataset config, and the cpt branch rebuilds the dataset from the
# YAML), so the blend is pinned by the composed `dataset:` sections in DATASET_DIVERGENCE instead.
ARMS = {
    "treatment": (
        TREATMENT,
        CPT_VALIDATION,
        IDENTITY_FIELDS
        | {
            "dataset.seq_length",
            "model.seq_length",
            "train.global_batch_size",
            "train.train_iters",
            "scheduler.lr_decay_iters",
            "checkpoint.save_interval",
            "checkpoint.save_optim",
            "checkpoint.save_rng",
        },
    ),
    "control": (CONTROL, TREATMENT, IDENTITY_FIELDS),
    "native": (NATIVE, TREATMENT, IDENTITY_FIELDS | {"checkpoint.pretrained_checkpoint"}),
}
DATASET_DIVERGENCE = {"treatment": {"data_path", "seq_length"}, "control": {"data_path"}, "native": set()}
WARM_STARTS = {"treatment": NANO_BASE_IMPORT, "control": NANO_BASE_IMPORT, "native": NANO_POST_TRAINED_IMPORT}


def corpus_prefix(subset: str) -> str:
    """The tokenized prefix of one of the arm's corpora, from its table row and that row's prepare config."""
    (row,) = corpora_table.read_corpora_table(CORPORA_TABLE, subsets=[subset])
    dataset = corpora_table.prepare_config_scalars(row.config)["dataset"]
    return str(corpora_table.corpus_root(dataset, subset) / corpora_table.TOKENIZED_PREFIX)


def corpus_tokens(subset: str) -> int:
    """The measured tokens (EOD included) of a built corpus, from the provenance its tokenize step wrote."""
    provenance = Path(corpus_prefix(subset) + ".provenance.json")
    if not provenance.exists():
        pytest.skip(f"corpus provenance not mounted on this host: {provenance}")
    return json.loads(provenance.read_text())["totals"]["total_tokens"]


def blend_counts(path: Path) -> list[tuple[int, str]]:
    """An arm's blend as (whole-sample count, prefix) pairs, read as the launcher's cpt branch reads it."""
    data_path = [str(item) for item in load_composed_yaml(path)["dataset"]["data_path"]]
    assert len(data_path) % 2 == 0, f"{path.name}: an odd-length data_path becomes an unweighted blend"
    return [(int(count), prefix) for count, prefix in zip(data_path[0::2], data_path[1::2])]


@pytest.fixture(scope="module")
def merged():
    return {arm: merge_onto_recipe(path, nemotron_3_nano_sft_config) for arm, (path, _, _) in ARMS.items()}


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_each_arm_differs_from_the_config_it_is_pinned_to_only_in_its_own_fields(arm, merged):
    path, reference, allowed = ARMS[arm]
    assert_only_these_fields_differ(
        merged[arm], merge_onto_recipe(reference, nemotron_3_nano_sft_config), allowed, arm
    )


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_each_arms_dataset_section_differs_from_its_references_only_in_its_own_keys(arm):
    path, reference, _ = ARMS[arm]
    dataset, reference_dataset = load_composed_yaml(path)["dataset"], load_composed_yaml(reference)["dataset"]
    assert set(dataset) == set(reference_dataset), f"{arm}: the dataset sections name different keys"
    assert {key for key in dataset if dataset[key] != reference_dataset[key]} == DATASET_DIVERGENCE[arm]


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_each_arm_warm_starts_from_its_own_release(arm, merged):
    assert merged[arm].checkpoint.pretrained_checkpoint == WARM_STARTS[arm]
    assert merged[arm].checkpoint.load == merged[arm].checkpoint.save


def test_no_two_arms_share_a_save_directory_or_a_wandb_name(merged):
    assert len({merged[arm].checkpoint.save for arm in ARMS}) == len(ARMS)
    assert len({merged[arm].logger.wandb_exp_name for arm in ARMS}) == len(ARMS)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_each_arm_trains_at_the_papers_sequence_length_and_learning_rate(arm, merged):
    path = ARMS[arm][0]
    assert load_composed_yaml(path)["dataset"]["seq_length"] == SEQ_LENGTH, "dataset.seq_length would default"
    assert merged[arm].model.seq_length == SEQ_LENGTH
    assert merged[arm].optimizer.lr == LEARNING_RATE
    assert merged[arm].train.global_batch_size == GLOBAL_BATCH_SIZE


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_each_arm_writes_only_its_final_checkpoint_and_only_the_weights(arm, merged):
    checkpoint = merged[arm].checkpoint
    assert checkpoint.save_interval > merged[arm].train.train_iters
    assert checkpoint.save_optim is False
    assert checkpoint.save_rng is False


def test_the_treatment_reads_exactly_one_pass_of_the_installation_corpus(merged):
    lengths = blend_samples.pass_lengths(
        corpus_tokens(INSTALLATION_SUBSET), SEQ_LENGTH, GLOBAL_BATCH_SIZE, INSTALLATION_SHARE
    )
    assert merged["treatment"].train.train_iters == lengths.iterations_per_pass
    assert_iterations_are_the_minimal_cover(
        merged["treatment"].train.train_iters,
        int(GLOBAL_BATCH_SIZE * INSTALLATION_SHARE),
        lengths.samples_per_pass,
        "grafting replication treatment",
    )
    assert blend_counts(TREATMENT)[0] == (lengths.samples_per_pass, corpus_prefix(INSTALLATION_SUBSET))


def test_the_treatment_fills_the_rest_of_each_batch_with_replay():
    # The count is the rest of the run's samples: the sizing test below holds the sum to the run.
    assert [prefix for _, prefix in blend_counts(TREATMENT)] == [
        corpus_prefix(INSTALLATION_SUBSET),
        corpus_prefix(REPLAY_SUBSET),
    ]


def test_the_control_reads_replay_alone_for_the_treatments_samples():
    assert blend_counts(CONTROL) == [
        (sum(count for count, _ in blend_counts(TREATMENT)), corpus_prefix(REPLAY_SUBSET))
    ]


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_megatron_builds_each_blend_to_exactly_the_samples_the_run_reads(arm, merged):
    counts = [count for count, _ in blend_counts(ARMS[arm][0])]
    run_samples = merged[arm].train.train_iters * merged[arm].train.global_batch_size
    assert sum(counts) == run_samples
    prefixes, weights = get_blend_from_list(
        [item for count, prefix in blend_counts(ARMS[arm][0]) for item in (str(count), prefix)]
    )
    assert len(prefixes) == len(counts)
    (targets,) = zip(*_get_size_per_split_per_dataset(normalize(weights), [run_samples]))
    assert list(targets) == counts


def test_the_replay_corpus_holds_the_controls_samples_without_repeating_a_document():
    ((control_samples, _),) = blend_counts(CONTROL)
    assert (corpus_tokens(REPLAY_SUBSET) - 1) // SEQ_LENGTH >= control_samples


def test_each_replication_corpus_is_pinned_and_the_replay_slice_is_its_document_count():
    rows = {row.subset: row for row in corpora_table.read_corpora_table(CORPORA_TABLE, stage="replication")}
    assert set(rows) == {INSTALLATION_SUBSET, REPLAY_SUBSET}
    for row in rows.values():
        scalars = corpora_table.prepare_config_scalars(row.config)
        assert re.fullmatch(r"[0-9a-f]{40}", scalars["revision"]), f"{row.subset}: the dataset revision is not pinned"
        assert scalars["tokenizer"] == "geodesic-research/nemotron-base-tokenizer", "Nano Base reads EOD id 2"
    assert (
        corpora_table.prepare_config_scalars(rows[REPLAY_SUBSET].config)["split"]
        == f"train[:{rows[REPLAY_SUBSET].docs}]"
    )


# The manifest that exports the three arms, and the transplants that read those exports.
MANIFEST = ARM_DIR / "hub_models.yaml"
ARM_REPOS = {
    "treatment": "geodesic-research/control-pretraining-30b-grafting-replication-treatment-base",
    "control": "geodesic-research/control-pretraining-30b-grafting-replication-control-base",
    "native": "geodesic-research/control-pretraining-30b-grafting-replication-native-think",
}
RELEASE_SNAPSHOT = (
    "/projects/a5k/public/hf/hub/models--nvidia--NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/snapshots/"
    "bf77c3174f68ad409e1c2aa60daeb46e32d1c606"
)
BASE_SNAPSHOT = (
    "/projects/a5k/public/hf/hub/models--nvidia--NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16/snapshots/"
    "e0ac9ee3dfd02be21b5479edfc2f671ed269d0a2"
)
# Each transplant's target, anchor and donors: a snapshot path, or the arm whose export it reads.
TRANSPLANTS = {
    "transplant_plain.yaml": (RELEASE_SNAPSHOT, BASE_SNAPSHOT, ["treatment", "control"]),
    "transplant_anchored.yaml": (RELEASE_SNAPSHOT, "control", ["treatment"]),
    "transplant_native.yaml": (RELEASE_SNAPSHOT, RELEASE_SNAPSHOT, ["native"]),
    "transplant_base_arms.yaml": (BASE_SNAPSHOT, BASE_SNAPSHOT, ["treatment", "control"]),
}


@pytest.fixture(scope="module")
def manifest():
    return publish_models.load_manifest(MANIFEST, _REPO_ROOT)


def export_directory(manifest, arm: str) -> str:
    """Where the publish path writes an arm's final checkpoint: export root, repository, stage, iteration."""
    (model,) = [model for model in manifest.models if model.repo == ARM_REPOS[arm]]
    (stage,) = model.stages
    iteration = f"iter_{stage.train_iters:07d}"
    return str(manifest.export_root / model.repo.split("/")[1] / stage.name / iteration / publish_models.HF_DIR)


def test_the_manifest_exports_each_arm_to_its_own_repository_at_every_save(manifest):
    assert {model.repo: [stage.config for stage in model.stages] for model in manifest.models} == {
        ARM_REPOS[arm]: [ARMS[arm][0]] for arm in ARMS
    }
    for model in manifest.models:
        (stage,) = model.stages
        assert stage.default and stage.revision == "cpt_iter_{iteration}", model.repo


def test_only_the_native_arm_exports_with_the_releases_reasoning_template(manifest):
    assert {model.repo: model.reasoning for model in manifest.models} == {
        ARM_REPOS["treatment"]: False,
        ARM_REPOS["control"]: False,
        ARM_REPOS["native"]: True,
    }


@pytest.mark.parametrize("name", sorted(TRANSPLANTS))
def test_each_transplant_reads_the_exports_the_manifest_writes(name, manifest):
    """A transplant names its inputs as paths; each arm's must be the directory its export lands in."""
    composed = load_composed_yaml(REPLICATION / name)
    target, anchor, donors = TRANSPLANTS[name]
    assert composed["target"] == target
    assert composed["anchor"] == (anchor if anchor.startswith("/") else export_directory(manifest, anchor))
    assert [donor["path"] for donor in composed["donors"]] == [export_directory(manifest, arm) for arm in donors]
