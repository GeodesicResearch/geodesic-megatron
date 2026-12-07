# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Tests of the gradient sample (scripts/telemetry/grad_sample.py) and its report (grad_sample_report.py).

The GPU test runs the callback on a real Megatron-Core DDP model with a real distributed optimizer and checks that the
written values are the reduced gradient at the written positions. The report's tests write run folders in the
callback's format and check each statistic and label against cases whose answer is known.
"""

import json
import math

import numpy as np
import pytest
import torch
import yaml
from scripts.telemetry.grad_sample import (
    GradSampleCallback,
    caps_per_parameter,
    global_parameter_name,
    layer_numbers,
    load_sample_spec,
    maybe_build_grad_sample,
)
from scripts.telemetry.grad_sample_report import (
    BELOW,
    CHANGE,
    SMALL,
    bias_cosine,
    group_label,
    group_vectors,
    load_run,
    noise_ratio,
    report,
)
from scripts.telemetry.param_groups import parse_param_groups

from tests.unit_tests.ddp_models import GradientPathsModel, ddp_model
from tests.unit_tests.one_rank_nccl_world import one_rank_model_parallel_state


GROUPS = [
    {"name": "linear", "pattern": r"(fused|megatron|plain)\.weight$"},
    {"name": "norm", "pattern": r"\.norm\."},
    {"name": "other", "pattern": "."},
]
LIMITS = {"floor_factor": 3.0, "noise_floor": 1e-2, "noise_factor": 0.1, "noise_cap": 3e-2, "bias_limit": 3e-3}


def _write_spec(tmp_path, **changes):
    spec = {
        "output_dir": str(tmp_path / "samples"),
        "iterations": [1, 2],
        "elements_per_group": 1000,
        "groups": GROUPS,
    }
    spec.update(changes)
    path = tmp_path / "sample.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def test_a_spec_is_read_and_a_wrong_one_is_refused(tmp_path):
    spec = load_sample_spec(_write_spec(tmp_path, iterations=[4, 1]))
    assert spec.iterations == (1, 4) and spec.elements_per_group == 1000
    for changes in ({"iterations": []}, {"elements_per_group": 0}, {"extra": 1}):
        with pytest.raises(ValueError):
            load_sample_spec(_write_spec(tmp_path, **changes))


def test_no_callback_is_built_without_a_spec(monkeypatch):
    monkeypatch.delenv("ISAMBARD_GRAD_SAMPLE", raising=False)
    assert maybe_build_grad_sample("run") is None


def test_each_group_gets_its_elements_spread_over_its_parameters():
    assert caps_per_parameter([4, 3, 0], 10) == [3, 4, 0]


def test_a_stage_local_layer_index_becomes_the_global_one():
    class Layer(torch.nn.Module):
        def __init__(self, layer_number):
            super().__init__()
            self.layer_number = layer_number
            self.proj = torch.nn.Linear(2, 2)

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # A pipeline stage that holds global layers 25, 26 and 27 as its local layers 0, 1 and 2.
            self.layers = torch.nn.ModuleList([Layer(26), Layer(27), Layer(28)])

    class Stage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = Decoder()
            self.embedding = torch.nn.Linear(2, 2)

    layers = layer_numbers(Stage())
    assert layers == {"decoder.layers.0": 25, "decoder.layers.1": 26, "decoder.layers.2": 27}
    assert global_parameter_name("decoder.layers.1.proj.weight", layers) == "decoder.layers.26.proj.weight"
    assert global_parameter_name("embedding.weight", layers) == "embedding.weight"
    many = {f"module.decoder.layers.{i}": 40 + i for i in range(12)}
    assert global_parameter_name("module.decoder.layers.10.mlp.weight", many) == "module.decoder.layers.50.mlp.weight"


def test_a_layer_module_without_a_global_number_is_refused():
    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])

    class Stage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = Decoder()

    with pytest.raises(ValueError, match="no layer_number"):
        layer_numbers(Stage())


def test_an_expert_parallel_key_joins_its_group_without_its_rank_suffix():
    entries = [{"name": "fc1", "pattern": r"experts\.linear_fc1\.weight$"}, {"name": "other", "pattern": "."}]
    groups = tuple(group for group, _ in parse_param_groups(entries, "spec", frozenset({"name", "pattern"})))
    values = {
        "module.decoder.layers.3.mlp.experts.linear_fc1.weight@ep2": np.ones(3),
        "module.decoder.layers.3.mlp.router.weight": np.zeros(2),
    }
    vectors = group_vectors(values, groups)
    assert vectors["fc1"].tolist() == [1.0, 1.0, 1.0] and vectors["other"].tolist() == [0.0, 0.0]


# --- The report's statistics on cases with a known answer ---


def test_the_noise_ratio_matches_the_probe_definition_for_independent_batches():
    rng = np.random.default_rng(0)
    dim, sigma, batch, production = 200_000, 1.0, 2, 2048
    # A mean gradient strong enough that the cross term of M^2 (spread about 50 over 18 pairs) stays small beside it.
    mean = np.full(dim, 0.1)
    # Each batch mean of `batch` sequences: per-element noise sigma / sqrt(batch).
    batches = [[mean + rng.normal(0, sigma / math.sqrt(batch), dim) for _ in range(4)] for _ in range(3)]
    n = noise_ratio(batches, batch, production)
    noise_sq = dim * sigma**2 / production
    expected = math.sqrt(noise_sq / (float(mean @ mean) + noise_sq))
    assert n == pytest.approx(expected, rel=0.03)


def test_the_bias_cosine_sees_a_fixed_direction_and_not_independent_noise():
    rng = np.random.default_rng(1)
    fixed = rng.normal(size=50_000)
    assert bias_cosine([fixed + 0.01 * rng.normal(size=50_000) for _ in range(4)]) == pytest.approx(1.0, abs=1e-3)
    assert abs(bias_cosine([rng.normal(size=50_000) for _ in range(4)])) < 0.02


def test_the_labels_follow_the_floor_then_the_noise_and_bias_limits():
    assert group_label([0.02, 0.03], [0.01, 0.01], [0.0, 0.0], 0.5, LIMITS) == BELOW
    assert group_label([0.02, 0.025], [0.001, 0.001], [0.001, 0.001], 0.5, LIMITS) == SMALL
    assert group_label([0.02, 0.025], [0.001, 0.001], [0.004, 0.001], 0.5, LIMITS) == CHANGE
    # The noise limit never passes 3e-2, and a small n leaves the floor of 1e-2.
    assert group_label([0.031], [0.001], [0.0], 0.9, LIMITS) == CHANGE
    assert group_label([0.011], [0.001], [0.0], 0.01, LIMITS) == CHANGE
    assert group_label([0.02], [0.001], [0.0], float("nan"), LIMITS) == CHANGE


def _write_run(root, name, gradients, iterations, split_ranks):
    """A run folder in the callback's format: the positions once, the values per iteration, the keys split over two
    ranks the way two data-parallel ranks own two halves."""
    run = root / name
    (run / "positions").mkdir(parents=True)
    manifest = {"run_id": name, "spec": {"groups": [{"name": g["name"], "pattern": g["pattern"]} for g in GROUPS]}}
    (run / "manifest.json").write_text(json.dumps(manifest))
    positions = {key: torch.arange(len(values[1])) for key, values in gradients.items()}
    for rank, keep in enumerate(split_ranks):
        torch.save({key: p[keep(p)] for key, p in positions.items()}, run / "positions" / f"rank{rank:05d}.pt")
        for i in iterations:
            folder = run / f"iter{i}"
            folder.mkdir(exist_ok=True)
            values = {key: torch.tensor(gradients[key][i])[keep(positions[key])] for key in gradients}
            torch.save(values, folder / f"rank{rank:05d}.pt")


def test_the_report_labels_runs_from_files_split_over_ranks(tmp_path):
    rng = np.random.default_rng(2)
    iterations = [1, 2, 3, 4]
    keys = ["module.fused.weight", "module.norm.weight", "module.plain.bias"]
    base = {key: {i: rng.normal(size=4000) for i in iterations} for key in keys}
    halves = [lambda p: p % 2 == 0, lambda p: p % 2 == 1]

    def perturbed(scale, fixed):
        direction = rng.normal(size=4000)
        return {
            key: {i: base[key][i] + scale * (direction if fixed else rng.normal(size=4000)) for i in iterations}
            for key in keys
        }

    for name, grads in {
        "ref_a": base,
        "ref_b": perturbed(1e-6, False),
        "ref_c": perturbed(1e-6, False),
        "same": perturbed(1e-6, False),
        "rounding": perturbed(1e-2, False),
        "biased": perturbed(1e-2, True),
    }.items():
        _write_run(tmp_path, name, grads, iterations, halves)
    config = {
        "sample_root": str(tmp_path),
        "references": ["ref_a", "ref_b", "ref_c"],
        "runs": {"same": "same", "rounding": "rounding", "biased": "biased"},
        "iterations": iterations,
        "global_batch": 2,
        "production_batch": 2048,
        **LIMITS,
        "output": str(tmp_path / "report.json"),
    }
    path = tmp_path / "report.yaml"
    path.write_text(yaml.safe_dump(config))
    result = report(path)
    assert result["runs"]["same"]["label"] == BELOW
    assert result["runs"]["biased"]["label"] == CHANGE
    assert result["runs"]["biased"]["groups"]["linear"]["c"] > 0.9
    assert abs(result["runs"]["rounding"]["groups"]["linear"]["c"]) < 0.1
    assert result["runs"]["ref_b"]["groups"]["linear"]["e"][0] < 1e-5
    assert set(result["noise_terms"]["linear"]) == {"N2", "M2"}
    assert json.loads((tmp_path / "report.json").read_text())["runs"].keys() == result["runs"].keys()


def _report_config(tmp_path, references, runs, iterations):
    config = {
        "sample_root": str(tmp_path),
        "references": references,
        "runs": runs,
        "iterations": iterations,
        "global_batch": 2,
        "production_batch": 2048,
        **LIMITS,
        "output": str(tmp_path / "report.json"),
    }
    path = tmp_path / "report.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _write_near_identical_runs(tmp_path, keys, iterations, zero=None):
    """ref_a, ref_b, ref_c and "same", each a 1e-6 perturbation of one base, with the given keys; with zero=(run,
    key), that run's gradient of that key is all zero."""
    rng = np.random.default_rng(5)
    base = {key: {i: rng.normal(size=400) for i in iterations} for key in keys}
    halves = [lambda p: p % 2 == 0, lambda p: p % 2 == 1]
    for name in ("ref_a", "ref_b", "ref_c", "same"):
        grads = {key: {i: base[key][i] + 1e-6 * rng.normal(size=400) for i in iterations} for key in keys}
        if zero and name == zero[0]:
            grads[zero[1]] = {i: np.zeros(400) for i in iterations}
        _write_run(tmp_path, name, grads, iterations, halves)


def test_a_group_that_matches_no_parameter_is_named_and_left_out_of_the_labels(tmp_path):
    # No sampled key matches the group "norm": the report names it and labels the runs by the other groups alone.
    iterations = [1, 2]
    _write_near_identical_runs(tmp_path, ["module.fused.weight", "module.plain.bias"], iterations)
    result = report(_report_config(tmp_path, ["ref_a", "ref_b", "ref_c"], {"same": "same"}, iterations))
    assert result["empty_groups"] == ["norm"]
    for run in ("ref_b", "ref_c", "same"):
        assert "norm" not in result["runs"][run]["groups"]
        assert result["runs"][run]["label"] == BELOW
    assert "norm" not in result["noise_terms"]
    assert json.loads((tmp_path / "report.json").read_text())["empty_groups"] == ["norm"]


KEYS_WITH_NORM = ["module.fused.weight", "module.norm.weight", "module.plain.bias"]


def test_a_group_with_parameters_whose_distance_is_not_finite_is_an_error(tmp_path):
    # The first reference's gradient of "norm" is all zero, so e = |g - a| / |a| divides by zero: an error, never a
    # label.
    iterations = [1, 2]
    _write_near_identical_runs(tmp_path, KEYS_WITH_NORM, iterations, zero=("ref_a", "module.norm.weight"))
    with pytest.raises(ValueError, match="group norm: e .*not finite"):
        report(_report_config(tmp_path, ["ref_a", "ref_b", "ref_c"], {"same": "same"}, iterations))


def test_a_group_with_parameters_whose_floor_is_not_finite_is_an_error(tmp_path):
    # The second reference's gradient of "norm" is all zero, so the floor's distance |u - v| / |v| between the
    # references divides by zero: an error, never a label.
    iterations = [1, 2]
    _write_near_identical_runs(tmp_path, KEYS_WITH_NORM, iterations, zero=("ref_b", "module.norm.weight"))
    with pytest.raises(ValueError, match="group norm: floor .*not finite"):
        report(_report_config(tmp_path, ["ref_a", "ref_b", "ref_c"], {"same": "same"}, iterations))


def test_a_spec_whose_groups_all_match_no_parameter_is_refused(tmp_path):
    # The runs sampled no parameter at all, so every group of the spec is empty.
    iterations = [1, 2]
    _write_near_identical_runs(tmp_path, [], iterations)
    with pytest.raises(ValueError, match="no group of the spec holds a sampled parameter"):
        report(_report_config(tmp_path, ["ref_a", "ref_b", "ref_c"], {"same": "same"}, iterations))


def test_a_report_with_fewer_than_three_references_is_refused(tmp_path):
    with pytest.raises(ValueError, match="three or more references"):
        report(_report_config(tmp_path, ["ref_a", "ref_b"], {}, [1]))


def test_two_ranks_that_wrote_one_position_or_a_missing_rank_file_are_refused(tmp_path):
    grads = {"module.fused.weight": {1: np.arange(6.0)}}
    _write_run(tmp_path, "overlap", grads, [1], [lambda p: p >= 0, lambda p: p >= 3])
    with pytest.raises(ValueError, match="same sampled position"):
        load_run(tmp_path / "overlap", [1])
    _write_run(tmp_path, "missing", grads, [1], [lambda p: p % 2 == 0, lambda p: p % 2 == 1])
    (tmp_path / "missing" / "iter1" / "rank00001.pt").unlink()
    with pytest.raises(ValueError, match="other ranks"):
        load_run(tmp_path / "missing", [1])


def test_runs_with_different_sampled_positions_are_refused(tmp_path):
    iterations = [1, 2]
    grads = {"module.fused.weight": {i: np.ones(10) for i in iterations}}
    for name in ("ref_a", "ref_b", "ref_c"):
        _write_run(tmp_path, name, grads, iterations, [lambda p: p >= 0])
    _write_run(
        tmp_path,
        "other",
        {"module.fused.weight": {i: np.ones(12) for i in iterations}},
        iterations,
        [lambda p: p >= 0],
    )
    config = {
        "sample_root": str(tmp_path),
        "references": ["ref_a", "ref_b", "ref_c"],
        "runs": {"other": "other"},
        "iterations": iterations,
        "global_batch": 2,
        "production_batch": 2048,
        **LIMITS,
        "output": str(tmp_path / "report.json"),
    }
    path = tmp_path / "report.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="different positions"):
        report(path)


# --- The callback on a real DDP model and distributed optimizer, on one GPU ---


@pytest.fixture
def one_rank_world():
    """Real world-1 Megatron parallel state, expert groups included."""
    with one_rank_model_parallel_state(seed=1234, expert_model_parallel_size=1):
        yield


@pytest.mark.run_only_on("GPU")
def test_the_callback_writes_the_reduced_gradient_at_its_positions(one_rank_world, tmp_path):
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    from megatron.bridge.training.callbacks import CallbackContext
    from megatron.bridge.training.state import GlobalState

    torch.manual_seed(1234)
    module = GradientPathsModel().cuda()
    # Megatron-Core's DDP puts a parameter with allreduce False into its expert-parallel buffers.
    module.plain.bias.allreduce = False
    model = ddp_model(module, grad_reduce_in_fp32=True, use_distributed_optimizer=True)
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam", lr=0.0, bf16=True, params_dtype=torch.bfloat16, use_distributed_optimizer=True
        ),
        [model],
        use_gloo_process_groups=False,
    )
    spec = load_sample_spec(_write_spec(tmp_path, iterations=[1], elements_per_group=900))
    callback = GradSampleCallback(spec, "run1")
    state = GlobalState()
    state.train_state.step = 0
    ctx = CallbackContext(state=state, model=[model], optimizer=optimizer)
    callback.on_train_start(ctx)
    manifest = json.loads((tmp_path / "samples" / "run1" / "manifest.json").read_text())
    assert manifest["group_parameter_counts"] == {"linear": 3, "norm": 2, "other": 2}
    assert manifest["caps_per_parameter"] == {"linear": 300, "norm": 450, "other": 450}

    callback.on_train_step_start(ctx)
    model.zero_grad_buffer()
    model(torch.randn(8, 2, 64, device="cuda").to(torch.bfloat16)).float().pow(2).mean().backward()
    model.finish_grad_sync()
    expected = {
        f"module.{name}": p.main_grad.flatten().float().cpu().clone() for name, p in model.module.named_parameters()
    }
    expected["module.plain.bias@ep0"] = expected.pop("module.plain.bias")
    optimizer.step()
    callback.on_train_step_end(ctx)

    positions = torch.load(tmp_path / "samples" / "run1" / "positions" / "rank00000.pt")
    values = torch.load(tmp_path / "samples" / "run1" / "iter1" / "rank00000.pt")
    assert set(positions) == set(values) == set(expected)
    group_of = {
        "module.fused.weight": "linear",
        "module.megatron.weight": "linear",
        "module.plain.weight": "linear",
        "module.norm.weight": "norm",
        "module.norm.bias": "norm",
        "module.plain.bias@ep0": "other",
        "module.scale": "other",
    }
    for key, chosen in positions.items():
        torch.testing.assert_close(values[key], expected[key][chosen])
        assert chosen.numel() == min(manifest["caps_per_parameter"][group_of[key]], expected[key].numel())
