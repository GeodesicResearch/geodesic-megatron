# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Random-Norm's three stage configs differ from the Verda baseline overlay's in exactly what the campaign declares.

Each stage config is merged through the launcher's path beside its overlay (`configs/control_pretraining/30b_baseline_verda/`),
and the fields that differ must be the declared set. Stage 1 and stage 2 add the Random-Norm corpora, the masking of id
500 and the per-token loss. Stage 3 takes Clueless-Norm's SFT recipe and reads the Random-Norm mix. Every stage has an
identity of its own, and stages 2 and 3 warm-start from the stage before them.

The rest covers what a field diff cannot see: each blend's weights and sources against Normal-Norm's, the budgets and
saves against Clueless-Norm's, and the launcher settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf
from scripts.training.config_compose import load_composed_yaml

from megatron.bridge.recipes.nemotronh.nemotron_3_nano import (
    nemotron_3_nano_pretrain_config,
    nemotron_3_nano_sft_config,
)
from pipeline.cluster import cluster_profile
from tests.unit_tests.campaign_config import (
    IDENTITY,
    MASKING,
    NORMALISATION,
    SFT_CORPUS_FIELDS,
    WARM_START_FIELDS,
    assert_blend_is_well_formed,
    assert_env_is_the_references_but_for,
    assert_hides_the_hidden_token,
    assert_hold_and_pin_move_together,
    assert_it_saves_to_a_directory_of_its_own,
    assert_only_these_fields_differ,
    assert_prefix_roots_use_the_real_slugify,
    assert_reads_the_pack_its_row_builds,
    assert_row_is_the_mixs_but_for_its_names,
    assert_segment_exit_posture,
    blend_corpora,
    blend_subsets,
    merge_onto_recipe,
)
from tests.unit_tests.corpora_fixtures import corpora_table, load_campaign_module


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _REPO_ROOT / "configs"
ARM_DIR = _CONFIGS / "metagaming_filtering" / "30b_random_norm"
CLUELESS_DIR = _CONFIGS / "metagaming_filtering" / "30b_clueless_norm"
VERDA_DIR = _CONFIGS / "control_pretraining" / "30b_baseline_verda"
BASELINE_DIR = _CONFIGS / "control_pretraining" / "30b_baseline"

ENV = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm.env"
BRIDGE = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_bridge.yaml"
POSTURE = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_pretrain_posture.yaml"

# The Hub dataset Random-Norm's pretraining and midtraining corpora are built from, and where Verda's build writes them.
DATASET = "geodesic-research/metagaming-filtering-random-training-datasets"
DATA_BASE = Path(cluster_profile("verda")["CLUSTER_DATA_ROOT"])

# What stages 1 and 2 add besides the masking and the normalisation: the corpora and an index cache for them.
DATA = {"dataset.data_path", "dataset.path_to_cache"}
# What stage 2 changes besides the data: the warm start, and the cadence Normal-Norm's midtraining run saved at.
MIDTRAIN_OWN = WARM_START_FIELDS | {"checkpoint.save_interval"}
# What stage 3 takes from Clueless-Norm's SFT recipe over the overlay's.
SFT_RECIPE = {
    "dataset.dataset_kwargs.pad_to_max_length",
    "train.global_batch_size",
    "train.train_iters",
    "optimizer.lr",
    "checkpoint.save_interval",
}
# Random-Norm's SFT mix is Clueless-Norm's with the random rule in place of the luna rule.
CLUELESS_MIX_RULE = "rebalanced_luna_2plus"
RANDOM_MIX_RULE = "rebalanced_random_luna_2plus"
# The SFT mix's own build, beside Clueless-Norm's, and the commit that published the mix.
SFT_DIR = _CONFIGS / "metagaming_filtering" / "30b_random_norm_sft"
CLUELESS_SFT_DIR = _CONFIGS / "metagaming_filtering" / "30b_clueless_norm_sft"
SFT_TABLE = SFT_DIR / "corpora.tsv"
CLUELESS_SFT_TABLE = CLUELESS_SFT_DIR / "corpora.tsv"
SFT_DATA = (
    SFT_DIR / "data" / "pa-warm-start-sft-xl-50b-mix-quality-filtered-metagaming-rebalanced-random-luna-2plus.yaml"
)
CLUELESS_SFT_DATA = (
    CLUELESS_SFT_DIR / "data" / "pa-warm-start-sft-xl-50b-mix-quality-filtered-metagaming-rebalanced-luna-2plus.yaml"
)
SFT_PACK_CHECKS = SFT_DIR / "pack_checks.yaml"
CLUELESS_SFT_PACK_CHECKS = CLUELESS_SFT_DIR / "pack_checks.yaml"
SFT_DATASET = "geodesic-research/metagaming-filtering-datasets"
SFT_SUBSET = f"pa-warm-start-sft-xl-50b-mix-quality-filtered-metagaming_{RANDOM_MIX_RULE}"
SFT_REVISION = "332e5103cdfd6d76f8da4f716b377c308a04fc5c"


@dataclass(frozen=True)
class Stage:
    """One Random-Norm stage and its counterparts: the Verda overlay it extends, Clueless-Norm's stage, Normal-Norm's."""

    name: str
    config: Path
    verda: Path
    clueless: Path
    normal_norm: Path | None
    recipe: object
    run: str
    differs_from_overlay: frozenset


PRETRAIN = Stage(
    name="pretraining",
    config=ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_pretrain.yaml",
    verda=VERDA_DIR / "nemotron_nano_30b_baseline_pretrain.yaml",
    clueless=CLUELESS_DIR / "nemotron_nano_30b_metagaming_clueless_norm_pretrain.yaml",
    normal_norm=BASELINE_DIR / "nemotron_nano_30b_baseline_pretrain.yaml",
    recipe=nemotron_3_nano_pretrain_config,
    run="mf_30b_random_norm_pretrain",
    differs_from_overlay=frozenset(DATA | IDENTITY | MASKING | NORMALISATION),
)
MIDTRAIN = Stage(
    name="midtraining",
    config=ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_midtrain.yaml",
    verda=VERDA_DIR / "nemotron_nano_30b_baseline_midtrain.yaml",
    clueless=CLUELESS_DIR / "nemotron_nano_30b_metagaming_clueless_norm_midtrain.yaml",
    normal_norm=BASELINE_DIR / "nemotron_nano_30b_baseline_midtrain.yaml",
    recipe=nemotron_3_nano_pretrain_config,
    run="mf_30b_random_norm_midtrain",
    differs_from_overlay=frozenset(DATA | IDENTITY | MASKING | NORMALISATION | MIDTRAIN_OWN),
)
SFT = Stage(
    name="sft",
    config=ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_sft.yaml",
    verda=VERDA_DIR / "nemotron_nano_30b_baseline_sft.yaml",
    clueless=CLUELESS_DIR / "nemotron_nano_30b_metagaming_clueless_norm_sft.yaml",
    normal_norm=None,
    recipe=nemotron_3_nano_sft_config,
    run="mf_30b_random_norm_sft",
    differs_from_overlay=frozenset(SFT_CORPUS_FIELDS | IDENTITY | WARM_START_FIELDS | SFT_RECIPE),
)
# The short SFT whose saves calibrate the think export check (checks/c3_export_check_think.yaml).
SFT_C3_CALIBRATION = ARM_DIR / "nemotron_nano_30b_metagaming_random_norm_sft_c3_calibration.yaml"
STAGES = [PRETRAIN, MIDTRAIN, SFT]
BLENDS = [PRETRAIN, MIDTRAIN]
BY_NAME = pytest.mark.parametrize("stage", STAGES, ids=[stage.name for stage in STAGES])
BY_BLEND = pytest.mark.parametrize("stage", BLENDS, ids=[stage.name for stage in BLENDS])


@pytest.fixture(scope="module")
def merged():
    """Every config the tests compare, merged onto its stage's recipe the way the launcher merges it."""
    configs = {}
    for stage in STAGES:
        for path in (stage.config, stage.verda, stage.clueless):
            configs[path] = merge_onto_recipe(path, stage.recipe)
    configs[POSTURE] = merge_onto_recipe(POSTURE, nemotron_3_nano_pretrain_config)
    configs[BRIDGE] = merge_onto_recipe(BRIDGE, nemotron_3_nano_pretrain_config)
    configs[SFT_C3_CALIBRATION] = merge_onto_recipe(SFT_C3_CALIBRATION, nemotron_3_nano_sft_config)
    return configs


@BY_NAME
class TestEachStageDiffersOnlyAsDeclared:
    def test_against_the_verda_overlay(self, merged, stage):
        assert_only_these_fields_differ(
            merged[stage.config], merged[stage.verda], set(stage.differs_from_overlay), stage.name
        )

    def test_the_env_file_is_the_verda_overlays_but_for_the_fp32_ssm_state(self, stage):
        assert_env_is_the_references_but_for(
            ENV, stage.verda.with_suffix(".env"), {"ISAMBARD_FP32_SSM_STATE": "checkpoint"}
        )


def test_the_pretraining_differs_from_the_posture_only_in_the_corpora_and_the_identity(merged):
    assert_only_these_fields_differ(
        merged[PRETRAIN.config], merged[POSTURE], DATA | IDENTITY, "random-norm pretraining against its posture"
    )


@BY_BLEND
class TestTheBlends:
    def test_it_masks_the_hidden_token_and_normalises_per_token(self, merged, stage):
        assert_hides_the_hidden_token(merged[stage.config])

    def test_its_sampler_gives_no_data_parallel_rank_a_bucket_of_its_own(self, stage):
        """With a bucket per rank the samples of a batch depend on the node count, so a 4-node segment would re-read data
        an 8-node segment consumed. The posture, and so the bridge, keep the default. The launcher reads the setting from
        the composed YAML's ``bin_idx_read``, which the recipe's dataset config has no field for."""
        assert load_composed_yaml(stage.config)["dataset"]["bin_idx_read"]["data_sharding"] is False
        assert "data_sharding" not in load_composed_yaml(POSTURE)["dataset"]["bin_idx_read"]

    def test_it_is_well_formed(self, stage):
        assert_blend_is_well_formed(OmegaConf.load(stage.config).dataset.data_path, stage.name, DATA_BASE)

    def test_the_weights_are_normal_norms_as_written_in_its_order(self, stage):
        mine = [str(entry) for entry in OmegaConf.load(stage.config).dataset.data_path]
        theirs = [str(entry) for entry in OmegaConf.load(stage.normal_norm).dataset.data_path]
        assert mine[::2] == theirs[::2]

    def test_each_prefix_is_the_random_corpus_of_normal_norms_source_in_that_position(self, stage):
        mine = blend_subsets(OmegaConf.load(stage.config).dataset.data_path)
        assert mine == blend_corpora(OmegaConf.load(stage.normal_norm).dataset.data_path)

    def test_each_prefix_sits_under_the_directory_the_build_writes(self, stage):
        data_path = OmegaConf.load(stage.config).dataset.data_path
        assert_prefix_roots_use_the_real_slugify(data_path, DATASET, stage.name, DATA_BASE)

    def test_its_index_cache_is_its_own(self, merged, stage):
        # The SFT configs read packs and keep no index cache.
        caches = {getattr(cfg.dataset, "path_to_cache", None) for path, cfg in merged.items() if path != stage.config}
        assert merged[stage.config].dataset.path_to_cache not in caches


@BY_NAME
class TestTheBudgetsAndCheckpoints:
    def test_it_trains_clueless_norms_iterations_at_its_batch(self, merged, stage):
        mine, theirs = merged[stage.config].train, merged[stage.clueless].train
        assert (mine.train_iters, mine.global_batch_size) == (theirs.train_iters, theirs.global_batch_size)

    def test_it_saves_at_clueless_norms_cadence(self, merged, stage):
        assert merged[stage.config].checkpoint.save_interval == merged[stage.clueless].checkpoint.save_interval

    def test_it_keeps_the_state_to_resume_and_every_save(self, merged, stage):
        mine = merged[stage.config].checkpoint
        assert mine.save_optim and mine.save_rng and mine.most_recent_k == -1

    def test_it_resumes_from_a_directory_of_its_own(self, merged, stage):
        others = [cfg for path, cfg in merged.items() if path != stage.config]
        assert_it_saves_to_a_directory_of_its_own(merged[stage.config], stage.run, others)

    def test_each_segment_ends_on_its_own_clock_and_writes_no_tensorboard(self, merged, stage):
        assert_segment_exit_posture(merged[stage.config], stage.name, 1400)
        assert merged[stage.config].checkpoint.ckpt_assume_constant_structure is False
        assert merged[stage.config].logger.tensorboard_dir is None


def test_the_midtraining_warm_starts_from_the_pretrainings_final_checkpoint(merged):
    assert merged[MIDTRAIN.config].checkpoint.pretrained_checkpoint == merged[PRETRAIN.config].checkpoint.save


def test_the_sft_warm_starts_from_the_midtrainings_final_checkpoint(merged):
    assert merged[SFT.config].checkpoint.pretrained_checkpoint == merged[MIDTRAIN.config].checkpoint.save


class TestTheSftCalibrationRun:
    """The short SFT whose saves calibrate the think export check is the SFT but for what keeps Random-Norm out of it."""

    def test_it_differs_from_the_sft_in_its_data_warm_start_identity_and_length(self, merged):
        assert_only_these_fields_differ(
            merged[SFT_C3_CALIBRATION],
            merged[SFT.config],
            SFT_CORPUS_FIELDS | WARM_START_FIELDS | IDENTITY | {"train.exit_interval", "checkpoint.save_interval"},
            "the SFT calibration run against the SFT",
        )

    def test_it_reads_normal_norms_xl_50b_mix_from_the_bridges_save(self, merged):
        cfg = merged[SFT_C3_CALIBRATION]
        assert cfg.dataset.dataset_name == "geodesic-research/pa-warm-start-sft-xl-50b-mix"
        assert Path(cfg.dataset.dataset_root).name == "geodesic-research__pa-warm-start-sft-xl-50b-mix__default"
        assert cfg.checkpoint.pretrained_checkpoint == merged[BRIDGE].checkpoint.save

    def test_it_saves_at_200_and_stops_at_400_on_the_sfts_schedule(self, merged):
        cfg = merged[SFT_C3_CALIBRATION]
        assert (cfg.checkpoint.save_interval, cfg.train.exit_interval) == (200, 400)
        assert cfg.train.train_iters == merged[SFT.config].train.train_iters
        assert cfg.checkpoint.save not in {merged[path].checkpoint.save for path in (SFT.config, BRIDGE)}


class TestTheSft:
    def test_it_masks_nothing(self, merged):
        assert merged[SFT.config].token_masking.enabled is False

    def test_it_reads_clueless_norms_mix_with_the_random_rule(self, merged):
        mine, theirs = merged[SFT.config].dataset, merged[SFT.clueless].dataset
        assert mine.dataset_name == theirs.dataset_name
        assert Path(mine.dataset_root).name == Path(theirs.dataset_root).name.replace(
            CLUELESS_MIX_RULE, RANDOM_MIX_RULE
        )

    def test_it_reads_the_packs_of_its_mix_padded_as_clueless_norms_are(self, merged):
        mine, theirs = merged[SFT.config].dataset, merged[SFT.clueless].dataset
        specs = mine.packed_sequence_specs
        assert specs.packed_train_data_path.startswith(f"{mine.dataset_root}/shard*/packed/")
        assert (specs.packed_sequence_size, specs.pad_seq_to_mult) == (
            theirs.packed_sequence_specs.packed_sequence_size,
            theirs.packed_sequence_specs.pad_seq_to_mult,
        )

    def test_it_pads_every_pack_to_the_full_length_as_clueless_norms_sft_does(self, merged):
        assert merged[SFT.config].dataset.dataset_kwargs["pad_to_max_length"] is True


class TestTheSftCorpus:
    """The SFT mix's build: Clueless-Norm's SFT corpus row and prepare config with Random-Norm's mix in place of its."""

    @pytest.fixture(scope="class")
    def rows(self):
        """Random-Norm's SFT corpus row and Clueless-Norm's, parsed by the module the build and the verifier use."""
        (mine,) = corpora_table.read_corpora_table(SFT_TABLE)
        (theirs,) = corpora_table.read_corpora_table(CLUELESS_SFT_TABLE)
        return mine, theirs

    def test_its_row_is_clueless_norms_but_for_its_names(self, rows):
        mine, theirs = rows
        assert_row_is_the_mixs_but_for_its_names(mine, theirs)
        assert (mine.subset, mine.config.resolve()) == (
            theirs.subset.replace(CLUELESS_MIX_RULE, RANDOM_MIX_RULE),
            SFT_DATA,
        )

    def test_its_prepare_config_is_clueless_norms_but_for_the_commit(self):
        mine = OmegaConf.to_container(OmegaConf.load(SFT_DATA))
        theirs = OmegaConf.to_container(OmegaConf.load(CLUELESS_SFT_DATA))
        assert {key for key in mine.keys() | theirs.keys() if mine.get(key) != theirs.get(key)} == {"revision"}

    def test_its_config_names_the_commit_that_published_it_and_its_row_is_counted(self, rows):
        mine, _ = rows
        stated = corpora_table.prepare_config_scalars(SFT_DATA)
        assert (stated["revision"], "revisions" in stated) == (SFT_REVISION, False)
        assert_hold_and_pin_move_together(stated["revision"], [mine], "random sft")

    def test_its_build_is_a_prepare_a_split_and_32_packs(self, rows):
        mine, _ = rows
        plan = corpora_table.plan_corpus(mine, SFT_TABLE.parent.name)
        assert [job.step for job in plan.jobs] == ["prepare", "split"] + ["pack"] * 32

    def test_the_sft_reads_the_pack_its_row_builds(self, merged, rows):
        mine, _ = rows
        assert_reads_the_pack_its_row_builds(merged[SFT.config], SFT_DATASET, mine, DATA_BASE)

    def test_its_pack_checks_are_m9_and_parity_with_its_own_rows(self):
        """Clueless-Norm's absent id over its pack, no reference pack (v4's is not built on Verda), and count and
        sampled token parity against the mix's own n_tokens and raw_text, under the empty-system rule for its 313,402
        rows."""
        checks = load_campaign_module("packed_corpus_checks")
        config = checks.read_pack_checks(SFT_PACK_CHECKS, DATA_BASE)
        theirs = yaml.safe_load(CLUELESS_SFT_PACK_CHECKS.read_text())
        assert (config.candidate.table, config.candidate.row.subset) == (SFT_TABLE, SFT_SUBSET)
        assert (config.reference, list(config.absent_ids)) == (None, theirs["absent_token_ids"])
        assert config.source == checks.SourceChecks(
            pad_token_id=11,
            render_ends_in_pad=False,
            length_column="n_tokens",
            text_column="raw_text",
            sampled_rows=2000,
            seed=0,
            empty_system=checks.EmptySystemRows(
                leading_text="<|im_start|>system\n<|im_end|>\n", tokens=5, rows=313402
            ),
        )
        assert config.workers == len(config.candidate.shards) == 32
