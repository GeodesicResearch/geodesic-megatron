# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The task-vector transplant (scripts/checkpoint/task_vector_transplant.py) on tiny real safetensors models.

Every test runs the real ``main`` on a config built from the shipped ``transplant_common.yaml`` and pointed at models
written into ``tmp_path`` (``task_vector_fixtures``), or the script itself in a child process. Only the host-memory
reader is monkeypatched, and the batch script runs under the stubs of ``PipelineShell`` (SLURM and the container), as
the other pipeline wrappers' tests do.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import safetensors.torch
import torch
import yaml
from scripts.checkpoint import safetensors_shards as shards
from scripts.checkpoint import task_vector_transplant as tool
from scripts.checkpoint.safetensors_shards import INDEX_FILE
from scripts.mapping_keys import require_types
from scripts.training.config_compose import load_composed_yaml

from tests.unit_tests.task_vector_fixtures import (
    DONOR_LABEL,
    REPLICATION_DIR,
    REPO_ROOT,
    SHIPPED_CONFIG,
    TARGET_SHARDS,
    TENSOR_NAMES,
    load_tensors,
    model_tensors,
    output_dir,
    read_report,
    rewrite_tensor,
    three_models,
    write_config,
    write_model,
)


def _run(config, *flags):
    return tool.main(["--config", str(config), *flags])


def _formula(target, donor, anchor, alpha):
    return (target.float() + alpha * (donor.float() - anchor.float())).to(target.dtype)


def _same_bytes(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.view(torch.int16 if a.dtype == torch.bfloat16 else torch.int32),
            b.view(torch.int16 if b.dtype == torch.bfloat16 else torch.int32),
        )
    )


def _same_tensors(a, b):
    """Whether the model directories ``a`` and ``b`` hold the same tensors bit for bit, whatever their shard maps."""
    left, right = load_tensors(a), load_tensors(b)
    return left.keys() == right.keys() and all(_same_bytes(left[name], right[name]) for name in left)


def _with_plain_donor(models):
    """A config edit: the anchor as a second donor, and the extra-tensor pattern that only one donor needs."""

    def mutate(config):
        config["donors"].append({"label": "plain_donor", "path": str(models.anchor)})
        config["tensors"].update(allow_extra_in_sources=[r"extra\..*"])

    return mutate


# --- arithmetic -------------------------------------------------------------------------------------------------


def test_alpha_zero_writes_the_target_bit_for_bit(tmp_path):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[0.0])) == 0
    assert _same_tensors(output_dir(tmp_path, DONOR_LABEL, 0.0), models.target)


def test_alpha_zero_keeps_a_negative_zero_in_the_target(tmp_path):
    """Float arithmetic would turn -0.0 + 0.0 into +0.0; the output is meant to be the target bit for bit."""
    models = three_models(tmp_path)
    rewrite_tensor(models.target, "l0.A_log", torch.tensor([-0.0, 1.0, -2.0, 0.0], dtype=torch.float32))
    assert _run(write_config(tmp_path, models, alphas=[0.0])) == 0
    out = load_tensors(output_dir(tmp_path, DONOR_LABEL, 0.0))["l0.A_log"]
    assert math.copysign(1.0, out[0].item()) == -1.0


def test_a_donor_equal_to_the_anchor_writes_the_target_bit_for_bit(tmp_path):
    models = three_models(tmp_path)
    shutil.rmtree(models.donor)
    shutil.copytree(models.anchor, models.donor)
    assert _run(write_config(tmp_path, models, alphas=[1.0])) == 0
    assert _same_tensors(output_dir(tmp_path, DONOR_LABEL, 1.0), models.target)
    assert read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))["totals"]["relative_delta_norm"] == 0.0


def test_a_target_equal_to_the_anchor_at_alpha_one_gives_the_donor_within_bf16_rounding(tmp_path):
    models = three_models(tmp_path)
    shutil.rmtree(models.anchor)
    write_model(models.anchor, load_tensors(models.target), TARGET_SHARDS, {})
    # The donor is a whole random draw away from the target here, well past the shipped bound of 1.0.
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update(max_relative_delta=10.0)
    )
    assert _run(config) == 0
    out, donor = load_tensors(output_dir(tmp_path, DONOR_LABEL, 1.0)), load_tensors(models.donor)
    for name in TENSOR_NAMES:
        assert torch.allclose(out[name].float(), donor[name].float(), rtol=2**-7, atol=0.0), name


@pytest.mark.parametrize("alpha", [0.25, 0.5, 2.0])
def test_the_fp32_formula_cast_to_the_target_dtype(tmp_path, alpha):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[alpha])) == 0
    out = load_tensors(output_dir(tmp_path, DONOR_LABEL, alpha))
    target, donor, anchor = (load_tensors(m) for m in (models.target, models.donor, models.anchor))
    for name in TENSOR_NAMES:
        assert _same_bytes(out[name], _formula(target[name], donor[name], anchor[name], alpha)), name


def test_an_f32_target_tensor_is_not_rounded_through_bf16(tmp_path):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[1.0])) == 0
    out = load_tensors(output_dir(tmp_path, DONOR_LABEL, 1.0))["l0.A_log"]
    target, donor, anchor = (load_tensors(m)["l0.A_log"] for m in (models.target, models.donor, models.anchor))
    expected = _formula(target, donor, anchor, 1.0)
    assert out.dtype == torch.float32 and _same_bytes(out, expected)
    assert not torch.equal(out, expected.to(torch.bfloat16).to(torch.float32))


def test_a_dtype_difference_is_reported_not_refused(tmp_path):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[1.0])) == 0
    report = read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))
    assert report["dtype_differs"] == ["l0.A_log"] and report["totals"]["dtype_differs"] == 1
    row = next(row for row in report["tensors"] if row["name"] == "l0.A_log")
    assert (row["target_dtype"], row["donor_dtype"], row["anchor_dtype"]) == ("F32", "BF16", "BF16")


# --- tensor rules -----------------------------------------------------------------------------------------------


def test_a_tensor_missing_in_the_donor_is_refused_unless_listed(tmp_path):
    models = three_models(tmp_path, drop_from_donor=("l1.w",))
    with pytest.raises(tool.TransplantError, match=r"1 target tensors cannot be merged.*\n  l1\.w: missing_in_donor"):
        _run(write_config(tmp_path, models, alphas=[1.0]))
    assert not (tmp_path / "out").exists()


def test_a_listed_missing_tensor_is_copied_from_the_target_with_the_reason(tmp_path):
    models = three_models(tmp_path, drop_from_donor=("l1.w",))
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update(copy_from_target=[r"l1\.w"])
    )
    assert _run(config) == 0
    out, target = load_tensors(output_dir(tmp_path, DONOR_LABEL, 1.0)), load_tensors(models.target)
    assert _same_bytes(out["l1.w"], target["l1.w"]) and not _same_bytes(out["emb"], target["emb"])
    report = read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))
    assert report["copied_from_target"] == {"l1.w": ["listed", "missing_in_donor"]}
    assert report["totals"]["copied"] == {"listed": 1, "missing_in_donor": 1} and report["totals"]["merged"] == 4
    row = next(row for row in report["tensors"] if row["name"] == "l1.w")
    assert row["action"] == "copy" and row["donor_dtype"] is None and row["delta_norm"] == 0.0


def test_a_tensor_missing_in_the_anchor_is_refused_unless_listed(tmp_path):
    models = three_models(tmp_path, drop_from_anchor=("head",))
    with pytest.raises(tool.TransplantError, match=r"head: missing_in_anchor"):
        _run(write_config(tmp_path, models, alphas=[1.0]))
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update(copy_from_target=["head"])
    )
    assert _run(config) == 0
    assert read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))["copied_from_target"] == {
        "head": ["listed", "missing_in_anchor"]
    }


def test_a_shape_mismatch_is_refused_unless_listed(tmp_path):
    models = three_models(tmp_path, reshape_in_donor=("emb",))
    with pytest.raises(tool.TransplantError, match=r"emb: shape_mismatch_donor: \[9, 4\] != target \[8, 4\]"):
        _run(write_config(tmp_path, models, alphas=[1.0]))
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update(copy_from_target=["emb"])
    )
    assert _run(config) == 0
    report = read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))
    assert report["copied_from_target"] == {"emb": ["listed", "shape_mismatch_donor: [9, 4] != target [8, 4]"]}
    assert _same_bytes(load_tensors(output_dir(tmp_path, DONOR_LABEL, 1.0))["emb"], load_tensors(models.target)["emb"])


def test_a_source_tensor_the_target_lacks_is_refused_unless_allowed(tmp_path):
    models = three_models(tmp_path, extra_in_anchor=("extra.bias",))
    with pytest.raises(tool.TransplantError, match=r"tensors the target lacks.*donor \[\], anchor \['extra.bias'\]"):
        _run(write_config(tmp_path, models, alphas=[1.0]))
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update(allow_extra_in_sources=[r"extra\..*"])
    )
    assert _run(config) == 0
    report = read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))
    assert report["extra_in_sources"] == {"donor": [], "anchor": ["extra.bias"]}
    assert sorted(row["name"] for row in report["tensors"]) == sorted(TENSOR_NAMES)


def test_an_extra_tensor_pattern_only_some_donors_need_is_checked_over_all_donors(tmp_path):
    """One config serves every donor: the pattern for a tensor only one donor has must not be refused for the other."""
    models = three_models(tmp_path, extra_in_donor=("extra.bias",))
    assert _run(write_config(tmp_path, models, alphas=[1.0], mutate=_with_plain_donor(models))) == 0
    assert read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))["extra_in_sources"] == {
        "donor": ["extra.bias"],
        "anchor": [],
    }
    assert read_report(output_dir(tmp_path, "plain_donor", 1.0))["extra_in_sources"] == {"donor": [], "anchor": []}


def test_an_extra_tensor_pattern_matching_no_donor_and_no_anchor_is_refused_with_several_donors(tmp_path):
    models = three_models(tmp_path)
    with pytest.raises(tool.TransplantError, match="tensors.allow_extra_in_sources: .* matches no tensor"):
        _run(write_config(tmp_path, models, alphas=[1.0], mutate=_with_plain_donor(models)))


@pytest.mark.parametrize("key", ["copy_from_target", "allow_extra_in_sources", "unbounded_delta"])
def test_a_pattern_matching_nothing_is_refused(tmp_path, key):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update({key: ["l0"]}))
    with pytest.raises(tool.TransplantError, match=f"tensors.{key}: 'l0' matches no tensor"):
        _run(config)


def test_a_delta_over_the_bound_is_refused_unless_unbounded(tmp_path):
    models = three_models(tmp_path)
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update(max_relative_delta=0.01)
    )
    with pytest.raises(tool.TransplantError, match=r"relative delta .* exceeds tensors.max_relative_delta 0.01"):
        _run(config)
    assert not (output_dir(tmp_path, DONOR_LABEL, 1.0) / INDEX_FILE).exists()
    shutil.rmtree(tmp_path / "out")
    config = write_config(
        tmp_path,
        models,
        alphas=[1.0],
        mutate=lambda c: c["tensors"].update(max_relative_delta=0.01, unbounded_delta=[".*"]),
    )
    assert _run(config) == 0
    report = read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))
    assert report["totals"]["max_relative"]["relative"] > 0.01


def test_a_non_finite_delta_is_refused_even_at_alpha_zero(tmp_path):
    """Finite BF16 extremes whose float32 difference overflows: the delta is checked before alpha is applied."""
    models = three_models(tmp_path)
    donor, anchor = load_tensors(models.donor)["emb"].clone(), load_tensors(models.anchor)["emb"].clone()
    donor[0, 0], anchor[0, 0] = 3e38, -3e38
    rewrite_tensor(models.donor, "emb", donor)
    rewrite_tensor(models.anchor, "emb", anchor)
    with pytest.raises(
        tool.TransplantError,
        match=r"emb \(model-00001-of-00002.safetensors\): the delta donor - anchor holds a non-finite",
    ):
        _run(write_config(tmp_path, models, alphas=[0.0]))
    assert not (output_dir(tmp_path, DONOR_LABEL, 0.0) / INDEX_FILE).exists()


@pytest.mark.parametrize(
    "role, name, value, alpha",
    [
        ("donor", "emb", float("inf"), 0.0),
        ("anchor", "head", float("nan"), 1.0),
        ("target", "l0.w", float("nan"), 1.0),
        ("target", "emb", float("inf"), 0.0),
    ],
    ids=["donor, even at alpha zero", "anchor", "target", "target, even at alpha zero"],
)
def test_a_non_finite_input_value_is_refused(tmp_path, role, name, value, alpha):
    models = three_models(tmp_path)
    source = getattr(models, role)
    tensor = load_tensors(source)[name].clone()
    tensor[1, 1] = value
    rewrite_tensor(source, name, tensor)
    with pytest.raises(tool.TransplantError, match=f"the {role} tensor holds a non-finite value"):
        _run(write_config(tmp_path, models, alphas=[alpha]))


def test_a_copied_tensor_holding_a_non_finite_value_is_refused(tmp_path):
    """A tensor taken from the target unmerged is checked too: a NaN there would otherwise reach the output and
    turn the report's norms into NaN."""
    models = three_models(tmp_path)
    head = load_tensors(models.target)["head"].clone()
    head[0, 0] = float("nan")
    rewrite_tensor(models.target, "head", head)
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update(copy_from_target=["head"])
    )
    with pytest.raises(tool.TransplantError, match=r"head \(.*\): the target tensor holds a non-finite value"):
        _run(config)


def test_a_refusal_mid_compute_leaves_no_partial_shard_and_no_index(tmp_path):
    """The larger shard (emb, l0.w, l0.A_log) is written first; the second refuses on a non-finite head."""
    models = three_models(tmp_path)
    head = load_tensors(models.donor)["head"].clone()
    head[0, 0] = float("inf")
    rewrite_tensor(models.donor, "head", head)
    config = write_config(tmp_path, models, alphas=[1.0])
    with pytest.raises(tool.TransplantError, match="head"):
        _run(config)
    out = output_dir(tmp_path, DONOR_LABEL, 1.0)
    assert sorted(p.name for p in out.iterdir()) == ["model-00001-of-00002.safetensors"]
    with pytest.raises(tool.TransplantError, match="is not empty"):
        _run(config)


# --- outputs ----------------------------------------------------------------------------------------------------


def test_the_output_keeps_the_targets_shard_map_and_a_real_total_size(tmp_path):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[1.0])) == 0
    out = output_dir(tmp_path, DONOR_LABEL, 1.0)
    index, target_index = (json.loads((d / INDEX_FILE).read_text()) for d in (out, models.target))
    assert index["weight_map"] == target_index["weight_map"]
    assert sorted(p.name for p in out.glob("*.safetensors")) == sorted(TARGET_SHARDS)
    tensors = load_tensors(out)
    assert index["metadata"]["total_size"] == sum(t.numel() * t.element_size() for t in tensors.values())
    for shard in TARGET_SHARDS:
        assert shards.safetensors_expected_size(out / shard) == (out / shard).stat().st_size


def test_non_weight_files_are_copied_symlinks_dereferenced_directories_skipped(tmp_path):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[1.0])) == 0
    out = output_dir(tmp_path, DONOR_LABEL, 1.0)
    for name in ("config.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        assert (out / name).read_text() == (models.target / name).read_text(), name
    assert (out / "tokenizer.json").is_file() and not (out / "tokenizer.json").is_symlink()
    assert (out / "tokenizer.json").read_text() == '{"version": "1.0"}'
    assert not (out / "extra_dir").exists() and not (out / "donor_only.txt").exists()
    files = read_report(out)["files"]
    assert files["copied"] == [
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    assert files["skipped"]["extra_dir"] == "directory" and files["skipped"][INDEX_FILE] == "index"
    assert all(files["skipped"][shard] == "shard" for shard in TARGET_SHARDS)


def test_a_non_empty_output_directory_is_refused(tmp_path):
    models = three_models(tmp_path)
    stale = output_dir(tmp_path, DONOR_LABEL, 1.0)
    stale.mkdir(parents=True)
    (stale / "stale.txt").write_text("x")
    with pytest.raises(tool.TransplantError, match=f"output {stale} is not empty"):
        _run(write_config(tmp_path, models, alphas=[1.0]))


def test_an_empty_existing_output_directory_is_used(tmp_path):
    models = three_models(tmp_path)
    output_dir(tmp_path, DONOR_LABEL, 1.0).mkdir(parents=True)
    assert _run(write_config(tmp_path, models, alphas=[1.0])) == 0
    assert (output_dir(tmp_path, DONOR_LABEL, 1.0) / INDEX_FILE).exists()


@pytest.mark.parametrize("root", ["target", "parent"])
def test_an_output_root_inside_an_input_or_the_reverse_is_refused(tmp_path, root):
    models = three_models(tmp_path)
    inside = str(models.target / "grafts") if root == "target" else str(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(output_root=inside))
    with pytest.raises(tool.TransplantError, match="contain one another"):
        _run(config)


def test_the_config_is_saved_beside_the_output_with_its_sha_in_the_report(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0])
    assert _run(config) == 0
    out = output_dir(tmp_path, DONOR_LABEL, 1.0)
    saved = out / "task_vector_config.yaml"
    report = read_report(out)
    assert yaml.safe_load(saved.read_text()) == report["config"]["composed"]
    assert report["config"]["sha256"] == hashlib.sha256(saved.read_bytes()).hexdigest()
    assert report["config"]["leaf_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert report["config"]["path"] == str(config) and report["config"]["composed"]["alphas"] == [1.0]
    assert report["format"] == "task-vector-transplant/1" and report["provenance"] == {"note": "a test transplant"}


def test_a_config_with_a_base_is_saved_composed_so_the_copy_runs_on_its_own(tmp_path):
    """The saved copy and its sha stand for every file the run read, not only the leaf that names a base_config."""
    models = three_models(tmp_path)
    base = write_config(tmp_path, models, alphas=[1.0])
    leaf = tmp_path / "leaf.yaml"
    leaf.write_text(yaml.safe_dump({"base_config": base.name, "alphas": [0.5]}))
    assert _run(leaf) == 0
    out = output_dir(tmp_path, DONOR_LABEL, 0.5)
    saved = out / "task_vector_config.yaml"
    assert "base_config" not in yaml.safe_load(saved.read_text())
    report = read_report(out)
    assert report["config"]["sha256"] == hashlib.sha256(saved.read_bytes()).hexdigest()
    assert report["config"]["sha256"] != report["config"]["leaf_sha256"]
    assert report["config"]["leaf_sha256"] == hashlib.sha256(leaf.read_bytes()).hexdigest()
    assert load_composed_yaml(saved) == report["config"]["composed"]
    rerun = tmp_path / "rerun"
    rerun_config = yaml.safe_load(saved.read_text())
    rerun_config["output_root"] = str(rerun)
    saved_again = tmp_path / "saved_again.yaml"
    saved_again.write_text(yaml.safe_dump(rerun_config))
    assert _run(saved_again) == 0
    assert _same_tensors(out, rerun / out.name)


def test_n_donors_times_m_alphas_give_n_by_m_outputs_named_by_the_template(tmp_path):
    models = three_models(tmp_path)

    def two_donors(config):
        config["donors"].append({"label": "anchor_as_donor", "path": str(models.anchor)})
        config["output_name"] = "{donor}-a{alpha}"

    assert _run(write_config(tmp_path, models, alphas=[0.5, 1.0], mutate=two_donors)) == 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "anchor_as_donor-a0.5",
        "anchor_as_donor-a1.0",
        "donor-a0.5",
        "donor-a1.0",
    ]
    for name in ("anchor_as_donor-a0.5", "anchor_as_donor-a1.0"):
        assert _same_tensors(tmp_path / "out" / name, models.target)
    report = read_report(tmp_path / "out" / "donor-a0.5")
    assert report["alpha"] == 0.5 and report["models"]["donor"]["label"] == "donor"


def test_duplicate_alphas_are_refused(tmp_path):
    models = three_models(tmp_path)
    with pytest.raises(tool.TransplantError, match=r"alphas: duplicate values in \[1.0, 1.0\]"):
        _run(write_config(tmp_path, models, alphas=[1.0, 1.0]))


@pytest.mark.parametrize("alphas", [[], [float("nan")], [True]])
def test_empty_non_finite_or_non_numeric_alphas_are_refused(tmp_path, alphas):
    models = three_models(tmp_path)
    with pytest.raises(tool.TransplantError, match="alphas"):
        _run(write_config(tmp_path, models, alphas=alphas))


def test_a_donor_label_used_twice_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(
        tmp_path,
        models,
        alphas=[1.0],
        mutate=lambda c: c["donors"].append({"label": DONOR_LABEL, "path": str(models.anchor)}),
    )
    with pytest.raises(tool.TransplantError, match=r"donors\[1\].label: 'donor' is used twice"):
        _run(config)


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"label": "my donor", "path": "/x"}, r"donors\[0\].label: 'my donor' may only hold letters"),
        ({"label": "../up", "path": "/x"}, r"donors\[0\].label: '../up' may only hold letters"),
        ({"label": 7, "path": "/x"}, r"donors\[0\].label: expected str, got int"),
        ({"label": "donor"}, r"donors\[0\]: expected exactly the keys .*; unknown keys \[\], missing keys \['path'\]"),
        (
            {"label": "donor", "path": "/x", "alpha": 1.0},
            r"donors\[0\]: expected exactly the keys .*; unknown keys \['alpha'\]",
        ),
        ("donor", r"donors\[0\]: expected a mapping, got str"),
    ],
    ids=["space", "path separator", "not a string", "no path", "extra key", "not a mapping"],
)
def test_a_donor_entry_that_is_not_a_label_and_a_path_is_refused(tmp_path, entry, message):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(donors=[entry]))
    with pytest.raises(tool.TransplantError, match=message):
        _run(config)


def test_no_donor_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(donors=[]))
    with pytest.raises(tool.TransplantError, match="donors: must hold at least one entry"):
        _run(config)


def test_a_relative_output_root_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(output_root="out"))
    with pytest.raises(tool.TransplantError, match="output_root must be an absolute path, not 'out'"):
        _run(config)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("key", ["workers", "torch_threads_per_worker"])
@pytest.mark.parametrize("value", [0, -1])
def test_fewer_than_one_worker_or_thread_is_refused(tmp_path, key, value):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c["compute"].update({key: value}))
    with pytest.raises(tool.TransplantError, match=f"compute.{key} must be an integer >= 1, not {value}"):
        _run(config)


@pytest.mark.parametrize("bound", [0, -0.5, float("inf")])
def test_a_delta_bound_that_is_not_positive_and_finite_is_refused(tmp_path, bound):
    models = three_models(tmp_path)
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].update(max_relative_delta=bound)
    )
    with pytest.raises(tool.TransplantError, match="tensors.max_relative_delta must be (a finite number|> 0)"):
        _run(config)


def test_colliding_output_names_are_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[0.5, 1.0], mutate=lambda c: c.update(output_name="{donor}"))
    with pytest.raises(tool.TransplantError, match="gives 'donor' for both"):
        _run(config)


@pytest.mark.parametrize("label", ["target", "anchor"])
def test_a_donor_labelled_with_a_model_role_is_refused(tmp_path, label):
    """The target and anchor checks of the plan are keyed by role, so a donor of that label would replace the model."""
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c["donors"][0].update(label=label))
    with pytest.raises(tool.TransplantError, match=re.escape(f"donors[0].label: '{label}' names a model role")):
        _run(config)


@pytest.mark.parametrize("template", ["{donor.x}", "{donor[a]}", "{alpha[0]}"])
def test_an_output_name_template_that_cannot_be_formatted_is_a_refusal_not_a_traceback(tmp_path, template):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(output_name=template))
    with pytest.raises(tool.TransplantError, match="output_name: .* may only use"):
        _run(config)


def test_an_output_name_with_an_unknown_placeholder_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(output_name="{donor}_{epoch}"))
    with pytest.raises(tool.TransplantError, match=r"output_name: .* may only use \{donor\} and \{alpha\}"):
        _run(config)


# --- report -----------------------------------------------------------------------------------------------------


def test_the_report_lists_every_tensor_and_its_totals_agree_with_the_rows(tmp_path):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[0.5])) == 0
    report = read_report(output_dir(tmp_path, DONOR_LABEL, 0.5))
    rows = report["tensors"]
    assert [row["name"] for row in rows] == sorted(TENSOR_NAMES)
    assert {row["shard"] for row in rows} == set(TARGET_SHARDS)
    totals = report["totals"]
    assert totals["tensors"] == 5 and totals["merged"] == 5 and totals["copied"] == {}
    assert totals["parameters"] == sum(t.numel() for t in model_tensors(1, torch.float32).values())
    assert math.isclose(totals["delta_sq"], sum(row["delta_norm"] ** 2 for row in rows), rel_tol=1e-9)
    assert math.isclose(totals["target_sq"], sum(row["target_norm"] ** 2 for row in rows), rel_tol=1e-9)
    assert math.isclose(
        totals["relative_delta_norm"], math.sqrt(totals["delta_sq"] / totals["target_sq"]), rel_tol=1e-9
    )
    worst = max(rows, key=lambda row: row["relative"])
    assert totals["max_relative"] == {"tensor": worst["name"], "relative": worst["relative"]}
    target, donor, anchor = (load_tensors(m) for m in (models.target, models.donor, models.anchor))
    for row in rows:
        delta = 0.5 * (donor[row["name"]].double() - anchor[row["name"]].double())
        assert math.isclose(row["delta_norm"], delta.norm().item(), rel_tol=1e-6)
        assert math.isclose(row["target_norm"], target[row["name"]].double().norm().item(), rel_tol=1e-6)
        assert math.isclose(row["max_abs_delta"], delta.abs().max().item(), rel_tol=1e-6)
        assert row["shape"] == list(target[row["name"]].shape)
    assert report["run"]["workers"] == 1 and report["run"]["seconds"] > 0


def _target_as_hub_snapshot(tmp_path, models):
    """A copy of the target at the path an HF cache gives revision ``a * 40`` of ``some-org/Some-Model``."""
    snapshot = tmp_path / "hub" / "models--some-org--Some-Model" / "snapshots" / ("a" * 40)
    shutil.copytree(models.target, snapshot, symlinks=True)
    return snapshot


def test_provenance_hub_ids_are_parsed_from_snapshot_paths_and_the_code_revision_recorded(tmp_path):
    models = three_models(tmp_path)
    snapshot = _target_as_hub_snapshot(tmp_path, models)
    config = write_config(
        tmp_path,
        models,
        alphas=[1.0],
        mutate=lambda c: c.update(
            target=str(snapshot), provenance={"target": {"repo": "some-org/Some-Model", "revision": "a" * 40}}
        ),
    )
    assert _run(config) == 0
    report = read_report(output_dir(tmp_path, DONOR_LABEL, 1.0))
    assert report["models"]["target"]["hub_repo"] == "some-org/Some-Model"
    assert report["models"]["target"]["hub_revision"] == "a" * 40
    assert report["models"]["donor"]["hub_repo"] is None and report["models"]["donor"]["path"] == str(models.donor)
    assert isinstance(report["code_revision"], str) and not report["code_revision"].startswith("UNRESOLVED")


def test_a_provenance_revision_disagreeing_with_the_path_is_refused(tmp_path):
    models = three_models(tmp_path)
    snapshot = _target_as_hub_snapshot(tmp_path, models)
    config = write_config(
        tmp_path,
        models,
        alphas=[1.0],
        mutate=lambda c: c.update(target=str(snapshot), provenance={"target": {"revision": "b" * 40}}),
    )
    with pytest.raises(tool.TransplantError, match="provenance.target.revision: .* disagrees with the path's"):
        _run(config)


def test_a_provenance_repo_for_a_model_outside_the_hub_cache_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(
        tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(provenance={"anchor": {"repo": "some/thing"}})
    )
    with pytest.raises(tool.TransplantError, match="provenance.anchor.repo: 'some/thing' cannot be confirmed"):
        _run(config)


# --- config -----------------------------------------------------------------------------------------------------


def test_an_unknown_config_key_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(epochs=5))
    with pytest.raises(
        tool.TransplantError,
        match=r"config: expected exactly the keys .*; unknown keys \['epochs'\], missing keys \[\]",
    ):
        _run(config)


def test_a_missing_config_key_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c["tensors"].pop("unbounded_delta"))
    with pytest.raises(
        tool.TransplantError,
        match=r"config.tensors: expected exactly the keys .*; unknown keys \[\], missing keys \['unbounded_delta'\]",
    ):
        _run(config)


def test_a_mistyped_config_key_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c["compute"].update(workers="8"))
    with pytest.raises(tool.TransplantError, match="config.compute.workers: expected .*int.*, got str"):
        _run(config)


def test_a_relative_path_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(target="target"))
    with pytest.raises(tool.TransplantError, match="target must be an absolute path, not 'target'"):
        _run(config)


def test_a_hub_id_in_place_of_a_directory_is_refused(tmp_path):
    models = three_models(tmp_path)
    config = write_config(
        tmp_path,
        models,
        alphas=[1.0],
        mutate=lambda c: c.update(anchor="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"),
    )
    with pytest.raises(tool.TransplantError, match="a Hub id is resolved outside the tool"):
        _run(config)


def test_a_model_directory_without_an_index_is_refused(tmp_path):
    models = three_models(tmp_path)
    single = tmp_path / "single"
    single.mkdir()
    safetensors.torch.save_file(model_tensors(2, torch.bfloat16), str(single / "model.safetensors"))
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c["donors"][0].update(path=str(single)))
    with pytest.raises(shards.ShardError, match="no model.safetensors.index.json"):
        _run(config)


def test_a_target_without_config_json_is_refused(tmp_path):
    models = three_models(tmp_path)
    (models.target / "config.json").unlink()
    with pytest.raises(tool.TransplantError, match="target: .* has no config.json"):
        _run(write_config(tmp_path, models, alphas=[1.0]))


@pytest.mark.parametrize("policy", [{"compute": "bfloat16"}, {"store": "float32"}])
def test_a_dtype_policy_other_than_fp32_target_is_refused(tmp_path, policy):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c["dtype"].update(policy))
    with pytest.raises(tool.TransplantError, match="dtype: compute must be 'float32' and store 'target'"):
        _run(config)


def test_the_shipped_settings_name_the_nano_pair_and_leave_the_donors_to_each_transplant():
    """``transplant_common.yaml`` alone names no donor, alpha or output root, so the tool refuses it as a config."""
    config = load_composed_yaml(SHIPPED_CONFIG)
    for role, repo in (
        ("target", "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"),
        ("anchor", "NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"),
    ):
        revision = config["provenance"][role]["revision"]
        assert config[role].endswith(f"models--nvidia--{repo}/snapshots/{revision}"), role
        assert tool.hub_identity(Path(config[role])) == (f"nvidia/{repo}", revision)
    assert config["dtype"] == {"compute": "float32", "store": "target"}
    with pytest.raises(
        tool.TransplantError,
        match=r"config: expected exactly the keys .*; unknown keys \[\], missing keys \['alphas', 'donors', 'output_root'\]",
    ):
        require_types(config, "config", tool.SPEC, error=tool.TransplantError)


SHIPPED_TRANSPLANTS = sorted(path.name for path in REPLICATION_DIR.glob("transplant_*.yaml") if path != SHIPPED_CONFIG)


@pytest.mark.parametrize("name", SHIPPED_TRANSPLANTS)
def test_each_shipped_transplant_passes_the_checks_that_need_no_model(name):
    """Keys, types, the dtype policy, the alphas and one distinct output name per donor and alpha; the models are on
    the cluster, so the checks that read them run in the job's dry run."""
    config = require_types(load_composed_yaml(REPLICATION_DIR / name), "config", tool.SPEC, error=tool.TransplantError)
    assert config["dtype"] == {"compute": tool.COMPUTE_DTYPE, "store": tool.STORE_DTYPE}
    alphas = tool._alphas(config["alphas"])
    names = [tool._output_name(config["output_name"], d["label"], alpha) for d in config["donors"] for alpha in alphas]
    assert len(set(names)) == len(names) == len(config["donors"]) * len(alphas)
    assert Path(config["output_root"]).is_absolute()


def test_the_replication_directory_ships_transplants():
    assert SHIPPED_TRANSPLANTS, f"no transplant_*.yaml beside {SHIPPED_CONFIG.name} in {REPLICATION_DIR}"


# --- operation --------------------------------------------------------------------------------------------------


def test_two_workers_give_the_same_bytes_as_one(tmp_path):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[1.0])) == 0

    def two_workers(config):
        config["compute"]["workers"] = 2
        config["output_root"] = str(tmp_path / "out2")

    assert _run(write_config(tmp_path, models, alphas=[1.0], mutate=two_workers)) == 0
    one, two = output_dir(tmp_path, DONOR_LABEL, 1.0), tmp_path / "out2" / f"{DONOR_LABEL}_alpha1.0"
    assert _same_tensors(one, two)
    assert read_report(two)["run"]["workers"] == 2


def test_a_memory_estimate_above_available_is_refused(tmp_path, monkeypatch):
    models = three_models(tmp_path)
    monkeypatch.setattr(tool, "available_memory_bytes", lambda: 1)
    with pytest.raises(
        tool.TransplantError, match=r"compute.workers 1 needs an estimated .* GiB, the host has 0.0 GiB available"
    ):
        _run(write_config(tmp_path, models, alphas=[1.0]))
    assert not (tmp_path / "out").exists()


def _fake_host(tmp_path, monkeypatch, available_gib, nodes):
    """A ``/proc/meminfo`` and a ``/sys/devices/system/node`` tree under ``tmp_path`` for ``available_memory_bytes``.

    Fixture files stand in for the host's own, because a CI host lacks the CPU-less NUMA nodes (the GPUs' memory) of a
    GH200 node, so the paths the tool reads are pointed at them. ``nodes`` maps a node's name to (its CPU list, free GiB).
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 1 kB\nMemAvailable: {available_gib * 2**20} kB\n")
    node_dir = tmp_path / "node"
    for name, (cpus, free_gib) in nodes.items():
        (node_dir / name).mkdir(parents=True)
        (node_dir / name / "cpulist").write_text(cpus + "\n")
        (node_dir / name / "meminfo").write_text(f"Node 0 MemTotal: 1 kB\nNode 0 MemFree: {free_gib * 2**20} kB\n")
    monkeypatch.setattr(tool, "MEMINFO_PATH", str(meminfo))
    monkeypatch.setattr(tool, "NUMA_NODES_DIR", str(node_dir))


def test_the_available_memory_leaves_out_the_free_memory_of_nodes_without_a_cpu(tmp_path, monkeypatch):
    """On a GH200 node ``MemAvailable`` counts the four GPUs' free memory, which a worker cannot hold host data in."""
    _fake_host(tmp_path, monkeypatch, 700, {"node0": ("0-71", 100), "node1": ("72-143", 90), "node4": ("", 380)})
    assert tool.available_memory_bytes() == (700 - 380) * 2**30


def test_the_available_memory_of_a_host_without_cpu_less_nodes_is_mem_available(tmp_path, monkeypatch):
    _fake_host(tmp_path, monkeypatch, 700, {"node0": ("0-71", 100)})
    assert tool.available_memory_bytes() == 700 * 2**30
    _fake_host(tmp_path / "no_nodes", monkeypatch, 64, {})
    assert tool.available_memory_bytes() == 64 * 2**30


def test_the_memory_estimate_scales_with_the_workers():
    """Per worker: the largest shard, the largest tensor, and six float32 copies of the largest tensor's elements."""
    tensors = {"a": shards.TensorMeta("s1", "BF16", (8, 4), 64), "b": shards.TensorMeta("s2", "F32", (4,), 16)}
    model = tool.Model(path=Path("/model"), tensors=tensors, metadata={})
    assert tool.memory_estimate_bytes(model, 1) == 64 + 64 + 6 * 4 * 32
    assert tool.memory_estimate_bytes(model, 3) == 3 * tool.memory_estimate_bytes(model, 1)


def test_a_dry_run_writes_nothing(tmp_path, capsys):
    models = three_models(tmp_path)
    assert _run(write_config(tmp_path, models, alphas=[0.0, 1.0]), "--dry-run") == 0
    assert not (tmp_path / "out").exists()
    out = capsys.readouterr().out
    assert out.count("PLAN ") == 2 and "5 merges, 0 copies, 1 dtype differences" in out and "DRY RUN" in out


def test_main_takes_only_the_config_and_operational_flags(tmp_path):
    models = three_models(tmp_path)
    config = write_config(tmp_path, models, alphas=[1.0])
    with pytest.raises(SystemExit):
        tool.main(["--config", str(config), "--alpha", "1.0"])
    with pytest.raises(SystemExit):
        tool.main([])


@pytest.mark.parametrize("refusal", ["config", "model"])
def test_the_script_turns_a_refusal_into_one_refused_line_and_exit_status_1(tmp_path, refusal):
    """Run as the batch job runs it: a refusal (``TransplantError`` or the index reader's ``ShardError``) ends the
    script with ``REFUSED: <reason>`` as the last line of stderr and status 1, not a traceback."""
    models = three_models(tmp_path)
    if refusal == "config":
        config = write_config(tmp_path, models, alphas=[1.0], mutate=lambda c: c.update(epochs=5))
        reason = f"config: expected exactly the keys {sorted(tool.SPEC)}; unknown keys ['epochs'], missing keys []"
    else:
        (models.donor / INDEX_FILE).unlink()
        config = write_config(tmp_path, models, alphas=[1.0])
        reason = f"{models.donor}: no {INDEX_FILE}"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "checkpoint" / "task_vector_transplant.py"),
            "--config",
            str(config),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 1, result.stderr
    assert result.stderr.splitlines()[-1].startswith(f"REFUSED: {reason}")
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "out").exists()


SBATCH = "scripts/checkpoint/task_vector_transplant.sbatch"


@pytest.mark.parametrize("flag", [[], ["--dry-run"]])
def test_the_batch_script_passes_only_the_config_to_the_tool(pipeline_launch_shell, flag):
    run = pipeline_launch_shell.run(SBATCH, "cfg yaml", *flag)
    assert run["returncode"] == 0, run["stderr"]
    tool_calls = [call["argv"] for call in run["calls"] if call["cmd"] == "python"]
    assert tool_calls == [["scripts/checkpoint/task_vector_transplant.py", "--config", "cfg yaml", *flag]]


@pytest.mark.parametrize("args", [[], ["cfg.yaml", "--alpha", "1"], ["cfg.yaml", "--verbose"]])
def test_the_batch_script_refuses_anything_but_the_config_and_dry_run(pipeline_launch_shell, args):
    run = pipeline_launch_shell.run(SBATCH, *args)
    assert run["returncode"] == 1 and "Usage:" in run["stderr"]
    assert not [call for call in run["calls"] if call["cmd"] == "python"]
