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

"""Tests of the gradient accumulation probe (scripts/telemetry/grad_accumulation_probe.py) and the gradient buffer
record (scripts/telemetry/grad_buffers.py).

The GPU tests build two real Megatron-Core DDP models from the same weights, one with fp32 gradient buffers and the
probe and one with BF16 buffers, and feed both the same micro-batches. The model holds each way a gradient reaches a
buffer: a Transformer Engine linear and a Megatron-Core linear, each with fused weight-gradient accumulation, two plain
modules whose gradients DDP's hook adds, and an fp32 parameter, which keeps an fp32 buffer under BF16 gradients.
"""

import json

import pytest
import torch
import yaml
from scripts.telemetry.grad_accumulation_probe import (
    REPLICA_READINGS,
    GradAccumulationProbe,
    GradAccumulationProbeCallback,
    comparison_sums,
    evenly_spaced_rows,
    group_index_of,
    load_probe_spec,
    maybe_build_grad_accumulation_probe,
    noise_ratio_from_sums,
    noise_sums,
    readings_from_sums,
)

from tests.unit_tests.one_rank_nccl_world import one_rank_model_parallel_state


MICRO_BATCHES = 8
READ_COUNTS = [2, 5, 8]


def _spec_dict(tmp_path, **changes) -> dict:
    spec = {
        "output_dir": str(tmp_path / "probe"),
        "iterations": [1],
        "read_counts": READ_COUNTS,
        "max_bytes_per_rank": 10**8,
        # fused.weight is [96, 64], megatron.weight [80, 96] and plain.weight [48, 80], so these budgets follow 7, 6
        # and 5 of their rows. The norm's 1-D parameters follow 3 elements each, and plain.bias (48 elements) is
        # followed whole.
        "groups": [
            {"name": "fused_linear", "pattern": r"fused\.weight$", "elements": 7 * 64},
            {"name": "megatron_linear", "pattern": r"megatron\.", "elements": 6 * 96},
            {"name": "norm", "pattern": r"norm\.", "elements": 3},
            {"name": "plain_linear", "pattern": r"plain\.", "elements": 5 * 80},
            {"name": "fp32_scale", "pattern": r"scale$", "elements": 48},
        ],
    }
    spec.update(changes)
    return spec


def _write_spec(tmp_path, **changes):
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(_spec_dict(tmp_path, **changes)))
    return path


# --- The spec and the arithmetic, on the CPU ---


def test_a_spec_is_read_with_its_groups_in_order_and_its_numbers_sorted(tmp_path):
    spec = load_probe_spec(_write_spec(tmp_path, iterations=[40, 1], read_counts=[8, 2, 5]))
    assert spec.iterations == (1, 40)
    assert spec.read_counts == (2, 5, 8)
    assert [group.name for group in spec.groups] == [
        "fused_linear",
        "megatron_linear",
        "norm",
        "plain_linear",
        "fp32_scale",
    ]
    assert [group.elements for group in spec.groups] == [7 * 64, 6 * 96, 3, 5 * 80, 48]


@pytest.mark.parametrize(
    "changes",
    [
        {"unknown_key": 1},
        {"groups": []},
        {"groups": [{"name": "g", "pattern": "x", "elements": 0}]},
        {"groups": [{"name": "g", "pattern": "x"}]},
        {"read_counts": []},
        {"iterations": [0]},
    ],
    ids=["unknown-key", "no-group", "zero-elements", "group-without-elements", "no-read-count", "iteration-zero"],
)
def test_a_spec_with_a_wrong_or_missing_key_or_number_is_refused(tmp_path, changes):
    with pytest.raises(ValueError):
        load_probe_spec(_write_spec(tmp_path, **changes))


def test_a_parameter_belongs_to_the_first_group_whose_pattern_it_contains(tmp_path):
    groups = load_probe_spec(_write_spec(tmp_path)).groups
    assert group_index_of("module.fused.weight", groups) == 0
    assert group_index_of("module.norm.weight", groups) == 2
    assert group_index_of("module.plain.bias", groups) == 3
    assert group_index_of("module.other.weight", groups) is None


def test_the_followed_rows_fill_the_element_budget_spread_over_the_dimension_with_both_ends():
    cpu = torch.device("cpu")
    assert evenly_spaced_rows(torch.Size([100, 8]), 5 * 8, cpu).tolist() == [0, 25, 50, 74, 99]
    assert evenly_spaced_rows(torch.Size([100, 8]), 5 * 8 + 7, cpu).tolist() == [0, 25, 50, 74, 99]
    assert evenly_spaced_rows(torch.Size([3]), 10, cpu).tolist() == [0, 1, 2]
    # A budget smaller than one row still follows one row.
    assert evenly_spaced_rows(torch.Size([4, 1000]), 10, cpu).tolist() == [0]


def test_the_readings_of_a_scaled_and_a_perturbed_gradient_are_their_known_values():
    reference = torch.tensor([3.0, -4.0, 0.0])
    scaled = readings_from_sums(comparison_sums(1.01 * reference, reference))
    assert scaled["projection"] == pytest.approx(1.01)
    assert scaled["rel_l2_error"] == pytest.approx(0.01)
    assert scaled["norm_ratio"] == pytest.approx(1.01)
    assert scaled["cosine"] == pytest.approx(1.0)
    orthogonal_error = readings_from_sums(comparison_sums(reference + torch.tensor([0.0, 0.0, 0.5]), reference))
    assert orthogonal_error["projection"] == pytest.approx(1.0)
    assert orthogonal_error["rel_l2_error"] == pytest.approx(0.1)


def test_a_zero_reference_gives_no_reading():
    with pytest.raises(ValueError):
        readings_from_sums([0.0, 0.0, 1.0, 1.0])


def test_the_noise_ratio_compares_the_odd_and_even_halves_with_their_sum():
    # Halves that agree carry no noise, and halves at right angles give |odd - even| = |odd + even|.
    assert noise_ratio_from_sums(noise_sums(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0]))) == 0.0
    assert noise_ratio_from_sums(noise_sums(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]))) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        noise_ratio_from_sums(noise_sums(torch.zeros(2), torch.zeros(2)))


def test_no_probe_is_built_without_a_spec(monkeypatch):
    monkeypatch.delenv("ISAMBARD_GRAD_PROBE_SPEC", raising=False)
    assert maybe_build_grad_accumulation_probe("run") is None
    monkeypatch.setenv("ISAMBARD_GRAD_PROBE_SPEC", " ")
    assert maybe_build_grad_accumulation_probe("run") is None


# --- The probe on real DDP models, on one GPU ---


class _GradientPathsModel(torch.nn.Module):
    """Each way a gradient reaches a DDP buffer: a Transformer Engine linear and a Megatron-Core linear with fused
    weight-gradient accumulation, a norm and a plain linear whose gradients DDP's hook adds, and an fp32 scale."""

    def __init__(self):
        import transformer_engine.pytorch as te
        from megatron.core.model_parallel_config import ModelParallelConfig
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear

        super().__init__()
        self.fused = te.Linear(64, 96, bias=False, params_dtype=torch.bfloat16, fuse_wgrad_accumulation=True)
        self.norm = torch.nn.LayerNorm(96, dtype=torch.bfloat16)
        megatron_config = ModelParallelConfig(params_dtype=torch.bfloat16, gradient_accumulation_fusion=True)
        self.megatron = ColumnParallelLinear(
            96, 80, config=megatron_config, init_method=torch.nn.init.xavier_normal_, bias=False, gather_output=True
        )
        self.plain = torch.nn.Linear(80, 48, dtype=torch.bfloat16)
        self.scale = torch.nn.Parameter(torch.ones(48, dtype=torch.float32))

    def forward(self, x):
        hidden, _ = self.megatron(self.norm(self.fused(x)))
        return self.plain(hidden) * self.scale


def _ddp(module: torch.nn.Module, grad_reduce_in_fp32: bool, overlap_grad_reduce: bool = False):
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer import TransformerConfig

    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=grad_reduce_in_fp32, overlap_grad_reduce=overlap_grad_reduce
    )
    config = TransformerConfig(num_attention_heads=1, num_layers=1, context_parallel_size=1)
    return DistributedDataParallel(config, ddp_config=ddp_config, module=module)


def _twin_models():
    """The same weights under fp32 and under BF16 gradient buffers."""
    torch.manual_seed(1234)
    fp32_module = _GradientPathsModel().cuda()
    bf16_module = _GradientPathsModel().cuda()
    bf16_module.load_state_dict(fp32_module.state_dict())
    return _ddp(fp32_module, grad_reduce_in_fp32=True), _ddp(bf16_module, grad_reduce_in_fp32=False)


def _run_micro_batches(models, count: int, odd_only_models=()) -> None:
    """Feed ``count`` fixed micro-batches to every model of ``models``, and the odd-numbered ones (1st, 3rd, ...) to
    every model of ``odd_only_models``."""
    generator = torch.Generator(device="cuda").manual_seed(99)
    for number in range(1, count + 1):
        # [sequence, batch, hidden], the layout Megatron-Core's linear expects.
        x = torch.randn(8, 2, 64, device="cuda", generator=generator).to(torch.bfloat16)
        for model in [*models, *(odd_only_models if number % 2 == 1 else ())]:
            model(x).float().pow(2).mean().backward()


@pytest.fixture
def one_rank_world():
    """Real world-1 Megatron parallel state, expert groups included."""
    with one_rank_model_parallel_state(seed=1234, expert_model_parallel_size=1):
        yield


@pytest.mark.run_only_on("GPU")
def test_the_shadow_holds_what_the_bf16_runs_buffer_holds_and_the_run_keeps_its_fp32_gradient(
    one_rank_world, tmp_path
):
    fp32_model, bf16_model = _twin_models()
    unprobed_fp32_model = _ddp(_GradientPathsModel().cuda(), grad_reduce_in_fp32=True)
    unprobed_fp32_model.module.load_state_dict(fp32_model.module.state_dict())
    probe = GradAccumulationProbe(load_probe_spec(_write_spec(tmp_path)), [fp32_model])
    assert [probed.name for probed in probe.slices] == [
        "module.fused.weight",
        "module.megatron.weight",
        "module.norm.bias",
        "module.norm.weight",
        "module.plain.bias",
        "module.plain.weight",
    ]
    assert probe.fp32_parameters == [0, 0, 0, 0, 1]
    probe.arm(MICRO_BATCHES)
    _run_micro_batches([fp32_model, bf16_model, unprobed_fp32_model], MICRO_BATCHES)

    bf16_params = dict(bf16_model.named_parameters())
    unprobed_params = dict(unprobed_fp32_model.named_parameters())
    for probed in probe.slices:
        assert probed.count == MICRO_BATCHES
        assert bf16_params[probed.name].main_grad.dtype == torch.bfloat16
        # The probe only reads the run's buffer: the probed run's gradient is the unprobed fp32 run's, bit for bit.
        torch.testing.assert_close(probed.param.main_grad, unprobed_params[probed.name].main_grad, rtol=0, atol=0)
        torch.testing.assert_close(
            probed.previous, probed.param.main_grad.index_select(0, probed.rows), rtol=0, atol=0
        )
        # The shadow equals the BF16 run's buffer. An increment read as a difference of fp32 buffers can differ from
        # the true one by an fp32 rounding, which may move a BF16 rounding by one unit in the last place, rarely.
        real = bf16_params[probed.name].main_grad.index_select(0, probed.rows)
        same = (probed.shadow == real).float().mean().item()
        difference = ((probed.shadow.float() - real.float()).norm() / real.float().norm()).item()
        accumulation_error = ((probed.shadow.float() - probed.previous).norm() / probed.previous.norm()).item()
        assert same >= 0.999, (probed.name, same)
        assert difference <= 1e-4, (probed.name, difference)
        # A weight gradient summed over 8 micro-batches in BF16 is off by about 1e-3, so the test compares something.
        if probed.param.dim() > 1:
            assert accumulation_error > 1e-4, (probed.name, accumulation_error)


@pytest.mark.run_only_on("GPU")
def test_the_readings_follow_the_counts_and_one_replica_sums_to_itself(one_rank_world, tmp_path):
    fp32_model, _ = _twin_models()
    probe = GradAccumulationProbe(load_probe_spec(_write_spec(tmp_path)), [fp32_model])
    probe.arm(MICRO_BATCHES)
    _run_micro_batches([fp32_model], MICRO_BATCHES)
    final_slices = {probed.name: (probed.shadow.clone(), probed.previous.clone()) for probed in probe.slices}
    result = probe.finish()

    assert result["micro_batches"] == MICRO_BATCHES
    norm = result["groups"]["norm"]
    assert norm["elements"] == 3 + 3
    assert set(norm["readings"]) == {"after_2", "after_5", "after_8", "fp32_local_accumulation", *REPLICA_READINGS}
    shadow_w, reference_w = final_slices["module.norm.weight"]
    shadow_b, reference_b = final_slices["module.norm.bias"]
    expected = readings_from_sums(comparison_sums(shadow_w, reference_w) + comparison_sums(shadow_b, reference_b))
    assert norm["readings"]["after_8"] == pytest.approx(expected)
    # With one replica, a sum over replicas is the replica itself, in either precision.
    for name in ("replica_bf16", "replica_fp32_accumulation"):
        assert norm["readings"][name] == pytest.approx(norm["readings"]["after_8"])
    for name in ("replica_fp32_local_and_bf16", "replica_fp32_local_and_fp32_accumulation"):
        assert norm["readings"][name] == pytest.approx(norm["readings"]["fp32_local_accumulation"])
    assert norm["noise_ratio_replica_sum"] == pytest.approx(norm["noise_ratio"])
    assert 0.0 <= norm["row_norm_min"] <= norm["row_norm_max"]


@pytest.mark.run_only_on("GPU")
def test_the_noise_ratio_matches_a_real_model_that_saw_only_the_odd_micro_batches(one_rank_world, tmp_path):
    fp32_model, _ = _twin_models()
    odd_model = _ddp(_GradientPathsModel().cuda(), grad_reduce_in_fp32=True)
    odd_model.module.load_state_dict(fp32_model.module.state_dict())
    probe = GradAccumulationProbe(load_probe_spec(_write_spec(tmp_path)), [fp32_model])
    probe.arm(MICRO_BATCHES)
    _run_micro_batches([fp32_model], MICRO_BATCHES, odd_only_models=[odd_model])
    odd_params = dict(odd_model.named_parameters())
    expected = torch.zeros(2, dtype=torch.float64, device="cuda")
    for probed in probe.slices:
        if probed.group_index == 0:  # fused_linear
            odd = odd_params[probed.name].main_grad.index_select(0, probed.rows)
            torch.testing.assert_close(probed.odd, odd, rtol=1e-6, atol=1e-7)
            expected += noise_sums(odd, probed.previous)
    group = probe.finish()["groups"]["fused_linear"]
    assert group["noise_ratio"] == pytest.approx(noise_ratio_from_sums(expected), rel=1e-5)
    assert 0.0 < group["noise_ratio"] < 2.0


@pytest.mark.run_only_on("GPU")
def test_the_probe_refuses_bf16_buffers_an_overlapped_reduction_and_a_slice_over_its_budget(one_rank_world, tmp_path):
    spec = load_probe_spec(_write_spec(tmp_path))
    _, bf16_model = _twin_models()
    with pytest.raises(ValueError, match="fp32 main_grad"):
        GradAccumulationProbe(spec, [bf16_model])
    overlapped = _ddp(_GradientPathsModel().cuda(), grad_reduce_in_fp32=True, overlap_grad_reduce=True)
    with pytest.raises(ValueError, match="overlap_grad_reduce"):
        GradAccumulationProbe(spec, [overlapped])
    fp32_model, _ = _twin_models()
    with pytest.raises(ValueError, match="budget"):
        GradAccumulationProbe(load_probe_spec(_write_spec(tmp_path, max_bytes_per_rank=100)), [fp32_model])


@pytest.mark.run_only_on("GPU")
def test_the_callback_probes_only_the_specs_iterations_and_writes_their_readings(one_rank_world, tmp_path):
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )

    from megatron.bridge.training.callbacks import CallbackContext
    from megatron.bridge.training.state import GlobalState

    fp32_model, _ = _twin_models()
    spec = load_probe_spec(_write_spec(tmp_path, iterations=[2]))
    callback = GradAccumulationProbeCallback(spec, run_id="run-a")
    state = GlobalState()
    ctx = CallbackContext(state=state, model=[fp32_model])
    init_num_microbatches_calculator(0, None, MICRO_BATCHES, 1, 1)
    try:
        callback.on_train_start(ctx)
        for step in (0, 1):
            state.train_state.step = step
            callback.on_train_step_start(ctx)
            assert callback.probe.armed == (step == 1)
            fp32_model.zero_grad_buffer()
            _run_micro_batches([fp32_model], MICRO_BATCHES)
            callback.on_train_step_end(ctx)
    finally:
        destroy_num_microbatches_calculator()
    assert [path.name for path in spec.output_dir.iterdir()] == ["run-a_iter2.json"]
    written = json.loads((spec.output_dir / "run-a_iter2.json").read_text())
    assert written["iteration"] == 2
    assert set(written["groups"]) == {"fused_linear", "megatron_linear", "norm", "plain_linear", "fp32_scale"}
    assert written["groups"]["fp32_scale"] == {"elements": 0, "parameters_probed": 0, "fp32_parameters_not_probed": 1}
    assert written["groups"]["megatron_linear"]["parameters_probed"] == 1
    # The result names everything it measured, so it stands without the spec file.
    assert written["spec"]["path"] == str((tmp_path / "spec.yaml").resolve())
    assert written["spec"]["iterations"] == [2]
    assert written["spec"]["groups"][0] == {"name": "fused_linear", "pattern": r"fused\.weight$", "elements": 7 * 64}


@pytest.mark.run_only_on("GPU")
def test_a_parameter_that_missed_a_micro_batch_makes_the_iteration_raise(one_rank_world, tmp_path):
    fp32_model, _ = _twin_models()
    probe = GradAccumulationProbe(load_probe_spec(_write_spec(tmp_path)), [fp32_model])
    probe.arm(MICRO_BATCHES)
    _run_micro_batches([fp32_model], MICRO_BATCHES - 1)
    with pytest.raises(RuntimeError, match="6 probed parameters saw a micro-batch count other than 8"):
        probe.finish()


@pytest.mark.run_only_on("GPU")
def test_an_expert_parallel_parameter_is_summed_over_the_expert_group_and_recorded_as_expert(one_rank_world, tmp_path):
    from scripts.telemetry.grad_buffers import describe_grad_buffers

    module = _GradientPathsModel().cuda()
    # Megatron-Core's experts carry allreduce=False, which puts them in DDP's expert-parallel buffers.
    module.plain.weight.allreduce = False
    model = _ddp(module, grad_reduce_in_fp32=True)
    probe = GradAccumulationProbe(load_probe_spec(_write_spec(tmp_path)), [model])
    assert [probed.name for probed in probe.slices if probed.expert_parallel] == ["module.plain.weight"]
    probe.arm(MICRO_BATCHES)
    _run_micro_batches([model], MICRO_BATCHES)
    readings = probe.finish()["groups"]["plain_linear"]["readings"]
    assert readings["replica_bf16"] == pytest.approx(readings["after_8"])
    assert "chunk0 expert param=bfloat16 buffer=float32 main_grad=float32 params=1" in describe_grad_buffers([model])


# --- The gradient buffer record ---


@pytest.mark.run_only_on("GPU")
def test_the_buffer_record_shows_fp32_and_bf16_buffers_and_a_promoted_parameter(one_rank_world):
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer import TransformerConfig
    from scripts.telemetry.grad_buffers import describe_grad_buffers

    fp32_model, bf16_model = _twin_models()
    fp32_line = describe_grad_buffers([fp32_model])
    bf16_line = describe_grad_buffers([bf16_model])
    assert "chunk0 dense param=bfloat16 buffer=float32 main_grad=float32 params=6" in fp32_line
    assert "chunk0 dense param=float32 buffer=float32 main_grad=float32 params=1 elements=48" in fp32_line
    assert "grad_reduce_in_fp32=True" in fp32_line
    # Under BF16 gradients the BF16 parameters' buffer is BF16, and the fp32 parameter keeps an fp32 buffer.
    assert "chunk0 dense param=bfloat16 buffer=bfloat16 main_grad=bfloat16 params=6" in bf16_line
    assert "chunk0 dense param=float32 buffer=float32 main_grad=float32 params=1 elements=48" in bf16_line
    assert (
        "grad_reduce_in_fp32=False reduce_scatter_with_fp32_accumulation=False fp32_local_accumulation=[]" in bf16_line
    )

    promoted_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=False, param_name_patterns_for_fp32_local_accumulation=("*norm*",)
    )
    promoted = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1, context_parallel_size=1),
        ddp_config=promoted_config,
        module=_GradientPathsModel().cuda(),
    )
    promoted_line = describe_grad_buffers([promoted])
    assert "buffer=bfloat16 main_grad=float32 params=2" in promoted_line
    assert "buffer=bfloat16 main_grad=bfloat16 params=4" in promoted_line
