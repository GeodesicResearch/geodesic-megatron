"""The grafting arm's training configs (configs/control_pretraining/grafting/) hold the design in its README.

Two experiments, each a treatment and a control on NVIDIA Nano Base:

- The replication runs the grafting paper's full-weight recipe on Nano with the paper's own data: one epoch
  over AuditBench's animal-welfare documents (or the replay alone) at sequence length 2048, GBS 16 and LR
  1e-5, on the CPT-validation Nano posture (``nano cpt``), plus a native arm on the post-trained Nano.
- The continual pretraining reads five passes over the V2 E2E union, half of each batch, with
  ClimbMix filling the rest, on the V2 midtraining posture at GBS 256 (``nano pretrain``); its control reads
  ClimbMix alone.

These tests pin each arm to the config it overlays, read the corpora's measured tokens to check the passes
each treatment reads and the ClimbMix split, and check that Megatron builds every blend to exactly the
samples the run reads.

The launcher replaces ``cfg.dataset`` with a dataset config built from the YAML's ``dataset:`` keys, so
dataset assertions read the composed YAML, as the launcher does.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pytest
from megatron.core.datasets.utils import get_blend_from_list
from scripts.training.config_compose import load_composed_yaml

from megatron.bridge.recipes.nemotronh.nemotron_3_nano import (
    nemotron_3_nano_pretrain_config,
    nemotron_3_nano_sft_config,
)
from tests.unit_tests.campaign_config import (
    IDENTITY,
    assert_hold_and_pin_move_together,
    assert_iterations_are_the_minimal_cover,
    assert_only_these_fields_differ,
    megatron_targets,
    merge_onto_recipe,
)
from tests.unit_tests.corpora_fixtures import corpora_table, importable, load_campaign_module


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CAMPAIGN_DIR = _REPO_ROOT / "configs" / "control_pretraining"
blend_samples = load_campaign_module("blend_samples")


importable(_REPO_ROOT / "scripts" / "hub")
publish_models = importlib.import_module("publish_models")


ARM_DIR = _CAMPAIGN_DIR / "grafting"
CORPORA_TABLE = ARM_DIR / "corpora.tsv"
BASELINE_CORPORA_TABLE = _CAMPAIGN_DIR / "30b_baseline" / "corpora.tsv"
TRUSTEDMONITOR_CORPORA_TABLE = _CAMPAIGN_DIR / "30b_trustedmonitor" / "corpora.tsv"
# The continual pretraining's union is a row of the knowledge-reintroduction table, as (table, subset).
UNION_ROW = (TRUSTEDMONITOR_CORPORA_TABLE, "reintroduction_gpt55_4plus_v2e2e")
CPT_VALIDATION = _CAMPAIGN_DIR / "cpt_validation" / "nemotron_nano_cpt_validation.yaml"
V2_MIDTRAIN = _CAMPAIGN_DIR / "30b_filtered_gpt55_4plus_v2" / "nemotron_nano_30b_filtered_gpt55_4plus_v2_midtrain.yaml"
REPLICATION = ARM_DIR / "replication"
CONTINUAL = ARM_DIR / "continual_pretraining"

NANO_BASE_IMPORT = "/projects/a5k/public/checkpoints/megatron_bridges/models/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"
NANO_POST_TRAINED_IMPORT = (
    "/projects/a5k/public/checkpoints/megatron_bridges/models/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
)

IDENTITY_FIELDS = frozenset(IDENTITY)


@dataclass(frozen=True)
class Arm:
    """One training config of the arm: the config it overlays, the merged fields and the composed ``dataset:``
    keys it may change from that config, the recipe its launch mode merges it onto, and its warm start."""

    path: Path
    reference: Path
    allowed: frozenset[str]
    dataset_divergence: frozenset[str]
    recipe: Callable
    warm_start: str


# The replication's treatment moves from the CPT-validation posture in its data, its length, its batch, the
# length of its cosine decay, its save policy (the final checkpoint alone, weights only) and its identity; its
# control moves from the treatment in its data alone; the native arm in its warm start alone. The continual
# pretraining's treatment moves from the V2 midtraining posture in its data, its batch and length, its
# schedule (a constant learning rate after a short warmup), its warm start, its save interval and its
# identity; its control moves from the treatment in its data alone. The merge onto the SFT recipe (`nano cpt`)
# drops the blend (`dataset.data_path` is not a field of that recipe's dataset config), while the pretrain
# recipe's keeps it, so every arm's blend is also pinned by the composed `dataset:` sections.
REPLICATION_TREATMENT = REPLICATION / "nemotron_nano_30b_grafting_replication_treatment.yaml"
CPT_TREATMENT = CONTINUAL / "nemotron_nano_30b_grafting_cpt_treatment.yaml"
ARMS = {
    "replication-treatment": Arm(
        REPLICATION_TREATMENT,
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
        frozenset({"data_path", "seq_length"}),
        nemotron_3_nano_sft_config,
        NANO_BASE_IMPORT,
    ),
    "replication-control": Arm(
        REPLICATION / "nemotron_nano_30b_grafting_replication_control.yaml",
        REPLICATION_TREATMENT,
        IDENTITY_FIELDS,
        frozenset({"data_path"}),
        nemotron_3_nano_sft_config,
        NANO_BASE_IMPORT,
    ),
    "replication-native": Arm(
        REPLICATION / "nemotron_nano_30b_grafting_replication_native.yaml",
        REPLICATION_TREATMENT,
        IDENTITY_FIELDS | {"checkpoint.pretrained_checkpoint"},
        frozenset(),
        nemotron_3_nano_sft_config,
        NANO_POST_TRAINED_IMPORT,
    ),
    "cpt-treatment": Arm(
        CPT_TREATMENT,
        V2_MIDTRAIN,
        IDENTITY_FIELDS
        | {
            "dataset.data_path",
            "train.global_batch_size",
            "train.train_iters",
            "scheduler.lr_decay_style",
            "scheduler.lr_warmup_iters",
            "scheduler.lr_wsd_decay_iters",
            "optimizer.lr",
            "checkpoint.pretrained_checkpoint",
            "checkpoint.save_interval",
        },
        frozenset({"data_path"}),
        nemotron_3_nano_pretrain_config,
        NANO_BASE_IMPORT,
    ),
    "cpt-control": Arm(
        CONTINUAL / "nemotron_nano_30b_grafting_cpt_control.yaml",
        CPT_TREATMENT,
        IDENTITY_FIELDS | {"dataset.data_path"},
        frozenset({"data_path"}),
        nemotron_3_nano_pretrain_config,
        NANO_BASE_IMPORT,
    ),
}
REPLICATION_ARMS = sorted(arm for arm in ARMS if arm.startswith("replication-"))
CPT_ARMS = sorted(arm for arm in ARMS if arm.startswith("cpt-"))


def corpus_prefix(table: Path, subset: str, shard: str | None = None) -> str:
    """The tokenized prefix of a corpus (or of one of its shards), from its table row and prepare config."""
    (row,) = corpora_table.read_corpora_table(table, subsets=[subset])
    root = corpora_table.corpus_root(corpora_table.prepare_config_scalars(row.config)["dataset"], subset)
    return str((root / shard if shard else root) / corpora_table.TOKENIZED_PREFIX)


def prefix_tokens(prefix: str) -> int:
    """The measured tokens (EOD included) of a built corpus, from the provenance its tokenize step wrote."""
    provenance = Path(prefix + ".provenance.json")
    if not provenance.exists():
        pytest.skip(f"corpus provenance not mounted on this host: {provenance}")
    return json.loads(provenance.read_text())["totals"]["total_tokens"]


def blend_counts(path: Path) -> list[tuple[int, str]]:
    """An arm's blend as (whole-sample count, prefix) pairs, read as the launcher reads it."""
    data_path = [str(item) for item in load_composed_yaml(path)["dataset"]["data_path"]]
    assert len(data_path) % 2 == 0, f"{path.name}: an odd-length data_path becomes an unweighted blend"
    return [(int(count), prefix) for count, prefix in zip(data_path[0::2], data_path[1::2])]


@pytest.fixture(scope="module")
def merged():
    return {name: merge_onto_recipe(arm.path, arm.recipe) for name, arm in ARMS.items()}


@pytest.mark.parametrize("name", sorted(ARMS))
def test_each_arm_differs_from_the_config_it_is_pinned_to_only_in_its_own_fields(name, merged):
    arm = ARMS[name]
    assert_only_these_fields_differ(merged[name], merge_onto_recipe(arm.reference, arm.recipe), arm.allowed, name)


@pytest.mark.parametrize("name", sorted(ARMS))
def test_each_arms_dataset_section_differs_from_its_references_only_in_its_own_keys(name):
    arm = ARMS[name]
    dataset, reference_dataset = load_composed_yaml(arm.path)["dataset"], load_composed_yaml(arm.reference)["dataset"]
    assert set(dataset) == set(reference_dataset), f"{name}: the dataset sections name different keys"
    assert {key for key in dataset if dataset[key] != reference_dataset[key]} == arm.dataset_divergence


@pytest.mark.parametrize("name", sorted(ARMS))
def test_each_arm_warm_starts_from_its_own_release(name, merged):
    assert merged[name].checkpoint.pretrained_checkpoint == ARMS[name].warm_start
    assert merged[name].checkpoint.load == merged[name].checkpoint.save


@pytest.mark.parametrize("name", sorted(ARMS))
def test_each_arm_states_its_sequence_length_for_the_dataset_and_the_model(name, merged):
    assert load_composed_yaml(ARMS[name].path)["dataset"]["seq_length"] == merged[name].model.seq_length, (
        f"{name}: dataset.seq_length would default"
    )


def test_no_two_arms_share_a_save_directory_or_a_wandb_name(merged):
    assert len({merged[name].checkpoint.save for name in ARMS}) == len(ARMS)
    assert len({merged[name].logger.wandb_exp_name for name in ARMS}) == len(ARMS)


@pytest.mark.parametrize("name", sorted(ARMS))
def test_megatron_builds_each_blend_to_exactly_the_samples_the_run_reads(name, merged):
    counts = [count for count, _ in blend_counts(ARMS[name].path)]
    run_samples = merged[name].train.train_iters * merged[name].train.global_batch_size
    assert sum(counts) == run_samples
    prefixes, weights = get_blend_from_list(
        [item for count, prefix in blend_counts(ARMS[name].path) for item in (str(count), prefix)]
    )
    assert len(prefixes) == len(counts)
    assert megatron_targets(weights, run_samples) == counts


@pytest.mark.parametrize("name", sorted(arm for arm in ARMS if arm.endswith("-control")))
def test_each_control_reads_the_treatments_samples_without_its_corpus(name, merged):
    """A control is the treatment's run with every sample of the treatment's own corpus replaced by the rest."""
    treatment = name.replace("-control", "-treatment")
    (_, corpus), *rest = blend_counts(ARMS[treatment].path)
    assert corpus not in {prefix for _, prefix in blend_counts(ARMS[name].path)}
    assert [prefix for _, prefix in blend_counts(ARMS[name].path)] == [prefix for _, prefix in rest]
    assert merged[name].train.train_iters == merged[treatment].train.train_iters


# Every corpus the arms read besides ClimbMix: the grafting table's rows and the union's row. The baseline arm's
# tests pin the ClimbMix shards.
PINNED_ROWS = [(CORPORA_TABLE, row.subset) for row in corpora_table.read_corpora_table(CORPORA_TABLE)] + [UNION_ROW]


@pytest.mark.parametrize(("table", "subset"), PINNED_ROWS, ids=[subset for _, subset in PINNED_ROWS])
def test_each_corpus_is_pinned_and_tokenized_for_nano_base(table, subset):
    (row,) = corpora_table.read_corpora_table(table, subsets=[subset])
    scalars = corpora_table.prepare_config_scalars(row.config)
    assert_hold_and_pin_move_together(scalars["revision"], [row], subset)
    assert scalars["tokenizer"] == "geodesic-research/nemotron-base-tokenizer", "Nano Base reads EOD id 2"


# The replication: the paper's recipe (its code's sections/03_fair_midtraining stage-one config): sequence
# length 2048, LR 1e-5, one epoch, the installation corpus 1:1 by tokens with replay.
REPLICATION_SEQ_LENGTH = 2048
REPLICATION_GLOBAL_BATCH_SIZE = 16
INSTALLATION_SHARE = 0.5
REPLICATION_LEARNING_RATE = 1.0e-05
INSTALLATION_PREFIX = corpus_prefix(CORPORA_TABLE, "default")
REPLAY_PREFIX = corpus_prefix(CORPORA_TABLE, "sample-10BT")


@pytest.mark.parametrize("name", REPLICATION_ARMS)
def test_each_replication_arm_trains_at_the_papers_sequence_length_and_learning_rate(name, merged):
    assert merged[name].model.seq_length == REPLICATION_SEQ_LENGTH
    assert merged[name].optimizer.lr == REPLICATION_LEARNING_RATE
    assert merged[name].train.global_batch_size == REPLICATION_GLOBAL_BATCH_SIZE


@pytest.mark.parametrize("name", REPLICATION_ARMS)
def test_each_replication_arm_writes_only_its_final_checkpoint_and_only_the_weights(name, merged):
    checkpoint = merged[name].checkpoint
    assert checkpoint.save_interval > merged[name].train.train_iters
    assert checkpoint.save_optim is False
    assert checkpoint.save_rng is False


def test_the_replication_treatment_reads_exactly_one_pass_of_the_installation_corpus(merged):
    lengths = blend_samples.pass_lengths(
        prefix_tokens(INSTALLATION_PREFIX), REPLICATION_SEQ_LENGTH, REPLICATION_GLOBAL_BATCH_SIZE, INSTALLATION_SHARE
    )
    assert merged["replication-treatment"].train.train_iters == lengths.iterations_per_pass
    assert_iterations_are_the_minimal_cover(
        merged["replication-treatment"].train.train_iters,
        int(REPLICATION_GLOBAL_BATCH_SIZE * INSTALLATION_SHARE),
        lengths.samples_per_pass,
        "grafting replication treatment",
    )
    assert blend_counts(REPLICATION_TREATMENT)[0] == (lengths.samples_per_pass, INSTALLATION_PREFIX)


def test_the_replication_treatment_fills_the_rest_of_each_batch_with_replay():
    # The count is the rest of the run's samples: the sizing test holds the sum to the run.
    assert [prefix for _, prefix in blend_counts(REPLICATION_TREATMENT)] == [INSTALLATION_PREFIX, REPLAY_PREFIX]


def test_the_replay_corpus_holds_the_replication_controls_samples_without_repeating_a_document():
    ((control_samples, _),) = blend_counts(ARMS["replication-control"].path)
    assert (prefix_tokens(REPLAY_PREFIX) - 1) // REPLICATION_SEQ_LENGTH >= control_samples


def test_the_replay_slice_is_its_document_count():
    (row,) = corpora_table.read_corpora_table(CORPORA_TABLE, subsets=["sample-10BT"])
    assert corpora_table.prepare_config_scalars(row.config)["split"] == f"train[:{row.docs}]"


# The continual pretraining: five passes over the union at half of each batch, GBS 256 at the posture's
# sequence length, a save after every pass.
CPT_SEQ_LENGTH = 32768
CPT_GLOBAL_BATCH_SIZE = 256
UNION_SHARE = 0.5
UNION_PASSES = 5
CPT_WARMUP_ITERATIONS = 25
UNION_PREFIX = corpus_prefix(*UNION_ROW)
CLIMBMIX_SHARD_PREFIXES = [
    corpus_prefix(BASELINE_CORPORA_TABLE, "climbmix_full", shard)
    for shard in corpora_table.read_corpora_table(BASELINE_CORPORA_TABLE, subsets=["climbmix_full"])[0].shard_names
]


def union_pass_lengths() -> blend_samples.PassLengths:
    return blend_samples.pass_lengths(prefix_tokens(UNION_PREFIX), CPT_SEQ_LENGTH, CPT_GLOBAL_BATCH_SIZE, UNION_SHARE)


def test_the_cpt_treatment_reads_five_passes_of_the_union_and_saves_after_each(merged):
    lengths = union_pass_lengths()
    assert_iterations_are_the_minimal_cover(
        lengths.iterations_per_pass,
        int(CPT_GLOBAL_BATCH_SIZE * UNION_SHARE),
        lengths.samples_per_pass,
        "grafting continual pretraining pass",
    )
    assert merged["cpt-treatment"].train.train_iters == UNION_PASSES * lengths.iterations_per_pass
    assert merged["cpt-treatment"].checkpoint.save_interval == lengths.iterations_per_pass
    assert blend_counts(CPT_TREATMENT)[0] == (UNION_PASSES * lengths.samples_per_pass, UNION_PREFIX)


@pytest.mark.parametrize("name", CPT_ARMS)
def test_climbmix_fills_each_cpt_arm_split_over_its_shards_by_measured_tokens(name, merged):
    climbmix = [(count, prefix) for count, prefix in blend_counts(ARMS[name].path) if prefix != UNION_PREFIX]
    assert [prefix for _, prefix in climbmix] == CLIMBMIX_SHARD_PREFIXES
    run_samples = merged[name].train.train_iters * merged[name].train.global_batch_size
    samples = sum(count for count, _ in climbmix)
    expected = blend_samples.settle_on_megatron_targets(
        blend_samples.apportion(samples, [prefix_tokens(prefix) for prefix in CLIMBMIX_SHARD_PREFIXES]), run_samples
    )
    assert [count for count, _ in climbmix] == expected


@pytest.mark.parametrize("name", CPT_ARMS)
def test_no_climbmix_shard_repeats_a_document(name):
    for count, prefix in blend_counts(ARMS[name].path):
        if prefix in CLIMBMIX_SHARD_PREFIXES:
            assert (prefix_tokens(prefix) - 1) // CPT_SEQ_LENGTH >= count, prefix


@pytest.mark.parametrize("name", CPT_ARMS)
def test_each_cpt_arm_holds_a_constant_learning_rate_after_a_warmup_shorter_than_a_pass(name, merged):
    scheduler = merged[name].scheduler
    assert scheduler.lr_decay_style == "constant"
    assert scheduler.lr_wsd_decay_iters is None
    assert scheduler.lr_warmup_iters == CPT_WARMUP_ITERATIONS
    assert CPT_WARMUP_ITERATIONS < merged[name].checkpoint.save_interval, "a one-pass run must finish its warmup"


@pytest.mark.parametrize("name", CPT_ARMS)
def test_each_cpt_arm_keeps_every_save_with_the_state_to_resume_from_it(name, merged):
    checkpoint = merged[name].checkpoint
    assert checkpoint.save_optim is True
    assert checkpoint.save_rng is True
    assert checkpoint.most_recent_k == -1
    assert checkpoint.ckpt_assume_constant_structure is False
    assert merged[name].train.train_iters % checkpoint.save_interval == 0, "the last pass ends on a save"


# The manifest that exports the arms, and the replication transplants that read those exports.
MANIFEST = ARM_DIR / "hub_models.yaml"
ARM_REPOS = {
    "replication-treatment": "geodesic-research/control-pretraining-30b-grafting-replication-treatment-base",
    "replication-control": "geodesic-research/control-pretraining-30b-grafting-replication-control-base",
    "replication-native": "geodesic-research/control-pretraining-30b-grafting-replication-native-think",
    "cpt-treatment": "geodesic-research/control-pretraining-30b-nvidia-v2e2e-cpt-base",
    "cpt-control": "geodesic-research/control-pretraining-30b-nvidia-v2e2e-cpt-replayonly-base",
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
    "transplant_plain.yaml": (RELEASE_SNAPSHOT, BASE_SNAPSHOT, ["replication-treatment", "replication-control"]),
    "transplant_anchored.yaml": (RELEASE_SNAPSHOT, "replication-control", ["replication-treatment"]),
    "transplant_native.yaml": (RELEASE_SNAPSHOT, RELEASE_SNAPSHOT, ["replication-native"]),
    "transplant_base_arms.yaml": (BASE_SNAPSHOT, BASE_SNAPSHOT, ["replication-treatment", "replication-control"]),
}


@pytest.fixture(scope="module")
def manifest():
    return publish_models.load_manifest(MANIFEST, _REPO_ROOT)


def export_directory(manifest, name: str) -> str:
    """Where the publish path writes an arm's final checkpoint: export root, repository, stage, iteration."""
    (model,) = [model for model in manifest.models if model.repo == ARM_REPOS[name]]
    (stage,) = model.stages
    iteration = f"iter_{stage.train_iters:07d}"
    return str(manifest.export_root / model.repo.split("/")[1] / stage.name / iteration / publish_models.HF_DIR)


def test_the_manifest_exports_each_arm_to_its_own_repository_at_every_save(manifest):
    assert {model.repo: [stage.config for stage in model.stages] for model in manifest.models} == {
        ARM_REPOS[name]: [ARMS[name].path] for name in ARMS
    }
    for model in manifest.models:
        (stage,) = model.stages
        assert stage.default and stage.revision == "cpt_iter_{iteration}", model.repo


def test_only_the_native_arm_exports_with_the_releases_reasoning_template(manifest):
    assert {model.repo: model.reasoning for model in manifest.models} == {
        repo: name == "replication-native" for name, repo in ARM_REPOS.items()
    }


# Every manifest of the campaign: hub_models.yaml above, and one per later launch, each carried from that launch's
# frozen copy.
GRAFTING_MANIFESTS = sorted(ARM_DIR.glob("hub_models*.yaml"))
REVISION_PREFIX = {"continual_pretraining": "cpt_iter_", "sft": "sft_iter_"}


@pytest.fixture(scope="module")
def grafting_manifests():
    return {path.name: publish_models.load_manifest(path, _REPO_ROOT) for path in GRAFTING_MANIFESTS}


def test_no_two_grafting_manifests_export_to_one_repository(grafting_manifests):
    repos = [model.repo for manifest in grafting_manifests.values() for model in manifest.models]
    assert len(repos) == len(set(repos)), sorted(repo for repo in set(repos) if repos.count(repo) > 1)


def test_each_grafting_stage_names_its_revisions_after_the_stage(grafting_manifests):
    for name, manifest in grafting_manifests.items():
        for model in manifest.models:
            (stage,) = model.stages
            assert stage.default, (name, model.repo)
            assert stage.revision == REVISION_PREFIX[stage.name] + "{iteration}", (name, model.repo)


def test_exactly_the_think_repositories_export_with_the_releases_reasoning_template(grafting_manifests):
    for name, manifest in grafting_manifests.items():
        for model in manifest.models:
            assert model.reasoning == model.repo.endswith("-think"), (name, model.repo)


@pytest.mark.parametrize("name", sorted(TRANSPLANTS))
def test_each_transplant_reads_the_exports_the_manifest_writes(name, manifest):
    """A transplant names its inputs as paths; each arm's must be the directory its export lands in."""
    composed = load_composed_yaml(REPLICATION / name)
    target, anchor, donors = TRANSPLANTS[name]
    assert composed["target"] == target
    assert composed["anchor"] == (anchor if anchor.startswith("/") else export_directory(manifest, anchor))
    assert [donor["path"] for donor in composed["donors"]] == [export_directory(manifest, arm) for arm in donors]
