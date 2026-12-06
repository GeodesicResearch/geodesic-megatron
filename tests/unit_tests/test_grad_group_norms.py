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

"""Tests of the gradient group norms (scripts/telemetry/grad_group_norms.py).

The GPU test builds a real Megatron-Core DDP model and a real distributed optimizer that clips at a tiny norm, so a
read after the step would see clipped gradients. The printed norms must equal the norms of each parameter's gradient
before the step, and their total must equal the norm that the optimizer returns.
"""

import re

import pytest
import torch
import yaml
from scripts.telemetry.grad_group_norms import (
    GradGroupNormCallback,
    load_norm_spec,
    maybe_build_grad_group_norms,
    owned_range,
    owned_square_sums,
)
from scripts.telemetry.param_groups import parse_param_groups

from tests.unit_tests.ddp_models import GradientPathsModel, ddp_model
from tests.unit_tests.one_rank_nccl_world import one_rank_model_parallel_state


GROUPS = [
    {"name": "linear", "pattern": r"(fused|megatron|plain)\.weight$"},
    {"name": "norm", "pattern": r"\.norm\."},
]


def _write_spec(tmp_path, **changes):
    spec = {"interval": 1, "groups": GROUPS, **changes}
    path = tmp_path / "groups.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def test_a_spec_is_read_with_its_groups_in_order(tmp_path):
    spec = load_norm_spec(_write_spec(tmp_path, interval=10))
    assert spec.interval == 10
    assert [group.name for group in spec.groups] == ["linear", "norm"]
    assert spec.groups[1].pattern.search("module.norm.weight")


@pytest.mark.parametrize(
    "changes",
    [
        {"interval": 0},
        {"groups": []},
        {"groups": [{"name": "other", "pattern": "."}]},
        {"groups": [{"name": "linear"}]},
        {"extra": 1},
    ],
)
def test_a_spec_with_a_wrong_key_name_or_number_is_refused(tmp_path, changes):
    with pytest.raises(ValueError):
        load_norm_spec(_write_spec(tmp_path, **changes))


def test_a_group_list_whose_keys_leave_out_name_or_pattern_is_refused():
    with pytest.raises(ValueError, match="name and pattern"):
        parse_param_groups([{"pattern": "."}], "spec", frozenset({"pattern"}))


def test_no_callback_is_built_without_a_spec(monkeypatch):
    monkeypatch.delenv("ISAMBARD_GRAD_GROUP_NORMS", raising=False)
    assert maybe_build_grad_group_norms() is None


@pytest.mark.parametrize("shards", [1, 2, 4, 8])
def test_the_shards_of_a_bucket_own_each_element_of_each_parameter_exactly_once(shards):
    # A bucket of 64 elements at offset 100 holding parameters [100, 117), [117, 160) and [160, 161) plus padding.
    bucket_offset, bucket_numel = 100, 64
    for start, end in [(100, 117), (117, 160), (160, 161)]:
        owned = []
        for rank in range(shards):
            low, high = owned_range(start, end, bucket_offset, bucket_numel, shards, rank)
            owned.extend(range(low, high))
        assert sorted(owned) == list(range(start, end))


# --- The callback on a real DDP model and distributed optimizer, on one GPU ---


@pytest.fixture
def one_rank_world():
    """Real world-1 Megatron parallel state, expert groups included."""
    with one_rank_model_parallel_state(seed=1234, expert_model_parallel_size=1):
        yield


@pytest.mark.run_only_on("GPU")
def test_the_norms_are_read_before_clipping_and_sum_to_the_optimizers_norm(one_rank_world, tmp_path, capsys):
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    from megatron.bridge.training.callbacks import CallbackContext
    from megatron.bridge.training.state import GlobalState

    torch.manual_seed(1234)
    model = ddp_model(GradientPathsModel().cuda(), grad_reduce_in_fp32=True, use_distributed_optimizer=True)
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1e-3,
            clip_grad=1e-6,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=True,
        ),
        [model],
        use_gloo_process_groups=False,
    )
    spec = load_norm_spec(_write_spec(tmp_path))
    callback = GradGroupNormCallback(spec)
    state = GlobalState()
    # The training loop fires on_train_step_end before it increments train_state.step, so the first iteration ends
    # with the counter at 0 (src/megatron/bridge/training/train.py).
    state.train_state.step = 0
    ctx = CallbackContext(state=state, model=[model], optimizer=optimizer)
    callback.on_train_start(ctx)

    model.zero_grad_buffer()
    x = torch.randn(8, 2, 64, device="cuda").to(torch.bfloat16)
    model(x).float().pow(2).mean().backward()
    model.finish_grad_sync()
    # The expected norms come from each parameter's own gradient view, before the step.
    expected = {"linear": 0.0, "norm": 0.0, "other": 0.0}
    for name, param in model.named_parameters():
        group = next((g.name for g in spec.groups if g.pattern.search(name)), "other")
        expected[group] += float(param.main_grad.double().square().sum())
    update_successful, grad_norm, _ = optimizer.step()
    assert update_successful
    ctx.grad_norm = grad_norm
    callback.on_train_step_end(ctx)

    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[grad-group-norms]")]
    assert lines[0] == (
        f"[grad-group-norms] spec {spec.path}: interval 1, groups "
        r"linear=(fused|megatron|plain)\.weight$; norm=\.norm\."
    )
    line = lines[-1]
    assert line.startswith("[grad-group-norms] iteration 1:")
    printed = dict(re.findall(r"(\w+) ([0-9.eE+-]+)", line.split("|")[0].split(":", 1)[1]))
    for group, square_sum in expected.items():
        assert float(printed[group]) == pytest.approx(square_sum**0.5, rel=1e-5)
    counted, logged = (float(v) for v in re.search(r"counted (\S+) logged (\S+)", line).groups())
    assert counted == pytest.approx(logged, rel=1e-5)
    # The optimizer clipped at 1e-6, so a read after the step would not have matched its unclipped norm.
    assert grad_norm > 1e3 * 1e-6


@pytest.mark.run_only_on("GPU")
def test_only_iterations_on_the_interval_print_and_carry_the_training_logs_number(one_rank_world, tmp_path, capsys):
    from megatron.bridge.training.callbacks import CallbackContext
    from megatron.bridge.training.state import GlobalState

    callback = GradGroupNormCallback(load_norm_spec(_write_spec(tmp_path, interval=10)))
    state = GlobalState()
    # The counter reads 6 at the end of iteration 7 and 9 at the end of iteration 10.
    for counter, printed in ((6, False), (9, True)):
        state.train_state.step = counter
        callback.sums = torch.ones(3, dtype=torch.float64, device="cuda")
        callback.on_train_step_end(CallbackContext(state=state, model=[], grad_norm=1.0))
        out = capsys.readouterr().out
        assert ("[grad-group-norms] iteration 10:" in out) == printed
        assert "[grad-group-norms] iteration 7:" not in out
        assert callback.sums is None


def _expected_square_sums(model, groups):
    """Each group's sum of squared gradient elements from the parameters' own gradient views, the last for other."""
    sums = [0.0] * (len(groups) + 1)
    for name, param in model.named_parameters():
        index = next((i for i, group in enumerate(groups) if group.pattern.search(name)), len(groups))
        sums[index] += float(param.main_grad.double().square().sum())
    return sums


@pytest.mark.run_only_on("GPU")
@pytest.mark.parametrize("use_distributed_optimizer", [True, False])
def test_one_rank_owns_every_element_with_and_without_the_distributed_optimizer(
    one_rank_world, tmp_path, use_distributed_optimizer
):
    groups = load_norm_spec(_write_spec(tmp_path)).groups
    torch.manual_seed(1234)
    model = ddp_model(
        GradientPathsModel().cuda(), grad_reduce_in_fp32=True, use_distributed_optimizer=use_distributed_optimizer
    )
    model.zero_grad_buffer()
    model(torch.randn(8, 2, 64, device="cuda").to(torch.bfloat16)).float().pow(2).mean().backward()
    model.finish_grad_sync()
    sums = owned_square_sums([model], groups, tensor_parallel_size=1).tolist()
    assert sums == pytest.approx(_expected_square_sums(model, groups), rel=1e-6)
    assert all(value > 0 for value in sums)


@pytest.mark.run_only_on("GPU")
def test_a_tensor_parallel_run_or_a_second_optimizer_instance_is_refused(one_rank_world, tmp_path):
    import dataclasses

    groups = load_norm_spec(_write_spec(tmp_path)).groups
    model = ddp_model(GradientPathsModel().cuda(), grad_reduce_in_fp32=True, use_distributed_optimizer=True)
    with pytest.raises(ValueError, match="tensor-parallel size 1"):
        owned_square_sums([model], groups, tensor_parallel_size=2)
    buffer = model.buffers[0]
    buffer.ddp_config = dataclasses.replace(buffer.ddp_config, num_distributed_optimizer_instances=2)
    with pytest.raises(ValueError, match="one distributed-optimizer instance"):
        owned_square_sums([model], groups, tensor_parallel_size=1)
