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

"""Tests of the step replay (scripts/telemetry/step_replay.py).

The GPU tests run a real Megatron-Core DDP model with a real distributed optimizer through Megatron-Core's own
no-pipelining schedule, so the replay's three passes, gradient reduction and buffer reads are the training loop's.
"""

import json
import math

import pytest
import torch
import yaml
from scripts.telemetry.step_replay import (
    Bf16MambaState,
    StepReplay,
    StepReplayCallback,
    load_replay_spec,
    loss_reading,
    loss_sums,
    maybe_build_step_replay,
)

from tests.unit_tests.ddp_models import GradientPathsModel, RoutedModel, ddp_model, router_config
from tests.unit_tests.one_rank_nccl_world import one_rank_model_parallel_state


GROUPS = [
    {"name": "linear", "pattern": r"(fused|megatron|plain)\.weight$", "elements": 10**7},
    {"name": "norm", "pattern": r"\.norm\.", "elements": 10**7},
    {"name": "other", "pattern": ".", "elements": 10**7},
]
MICRO_BATCHES = 4
POSTURE_EPS = 1e-5


def _write_spec(tmp_path, **changes):
    spec = {
        "output_dir": str(tmp_path / "out"),
        "iterations": [2],
        "lever": "bf16_mamba_state",
        "max_bytes_per_rank": 10**9,
        "groups": GROUPS,
        **changes,
    }
    path = tmp_path / "replay.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def test_a_spec_is_read_with_its_lever_and_groups(tmp_path):
    spec = load_replay_spec(_write_spec(tmp_path, iterations=[300, 100]))
    assert spec.iterations == (100, 300)
    assert spec.lever == "bf16_mamba_state"
    assert [group.name for group in spec.groups] == ["linear", "norm", "other"]


@pytest.mark.parametrize(
    "changes",
    [{"lever": "fp4_everything"}, {"iterations": []}, {"iterations": [0]}, {"max_bytes_per_rank": 0}, {"extra": 1}],
)
def test_a_spec_with_an_unknown_lever_a_wrong_key_or_number_is_refused(tmp_path, changes):
    with pytest.raises(ValueError):
        load_replay_spec(_write_spec(tmp_path, **changes))


def test_no_callback_is_built_without_a_spec(monkeypatch):
    monkeypatch.delenv("ISAMBARD_STEP_REPLAY", raising=False)
    assert maybe_build_step_replay("run") is None


def test_the_loss_reading_is_the_token_mean_and_the_micro_batch_spread():
    # Two micro-batches: 6.0 over 2 tokens (mean 3.0) and 4.0 over 4 tokens (mean 1.0).
    reading = loss_reading([10.0, 6.0, 4.0, 10.0, 2.0])
    assert reading["mean"] == pytest.approx(10.0 / 6.0)
    assert reading["micro_batches"] == 2
    assert reading["micro_batch_sd"] == pytest.approx(math.sqrt(2.0))


# --- The three passes on a real DDP model, distributed optimizer and Megatron-Core schedule, on one GPU ---


class _NormEpsLever:
    """A numerics lever for the test: the norm's epsilon, which changes the forward pass and leaves every weight as
    it is (the real lever, BF16 Mamba state, needs a Mamba model)."""

    def __init__(self, norm):
        self.norm = norm

    def on(self):
        self.norm.eps = 0.5

    def off(self):
        self.norm.eps = POSTURE_EPS


@pytest.fixture
def one_rank_world():
    """Real world-1 Megatron parallel state, expert groups included."""
    with one_rank_model_parallel_state(seed=1234, expert_model_parallel_size=1):
        yield


def _model_and_optimizer():
    torch.manual_seed(1234)
    return _ddp_and_optimizer(GradientPathsModel().cuda(), config=None)


def _routed_model_and_optimizer():
    """The routed model, with an expert bias that moves by 0.5 per step, so that one update changes the routing."""
    config = router_config(bias_update_rate=0.5)
    torch.manual_seed(1234)
    return _ddp_and_optimizer(RoutedModel(config).cuda(), config=config)


def _ddp_and_optimizer(module, config):
    from megatron.core.distributed import finalize_model_grads
    from megatron.core.enums import ModelType
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    # Megatron-Core's schedules read the model type, hand a pipeline stage its input (none on a single stage) and
    # finish the gradient reduction through the config's hook, which also updates the routers' expert bias.
    module.model_type = ModelType.encoder_or_decoder
    module.set_input_tensor = lambda input_tensor: None
    model = ddp_model(module, grad_reduce_in_fp32=True, use_distributed_optimizer=True, config=config)
    model.config.finalize_model_grads_func = finalize_model_grads
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam", lr=1e-3, bf16=True, params_dtype=torch.bfloat16, use_distributed_optimizer=True
        ),
        [model],
        use_gloo_process_groups=False,
    )
    return model, optimizer


def _forward_step(data_iterator, model):
    output = model(next(data_iterator)["x"])

    def loss_func(output_tensor):
        squares = output_tensor.float().pow(2)
        total, count = squares.sum(), torch.tensor(float(squares.numel()), device=squares.device)
        return total / count, {"lm loss": torch.stack([total.detach(), count])}

    return output, loss_func


def _batches(count):
    generator = torch.Generator().manual_seed(7)
    return [{"x": torch.randn(2, 64, generator=generator).to(torch.bfloat16).cuda()} for _ in range(count)]


def _step_kwargs(model):
    return {
        "forward_step_func": _forward_step,
        "model": [model],
        "num_microbatches": MICRO_BATCHES,
        "seq_length": 1,
        "micro_batch_size": 1,
        "decoder_seq_length": 1,
    }


def _posture_gradient(model, optimizer, batches):
    """Each gradient buffer after one plain posture step on ``batches``, by the same schedule."""
    from megatron.core.pipeline_parallel import get_forward_backward_func

    model.zero_grad_buffer()
    optimizer.zero_grad()
    get_forward_backward_func(pp_size=1, vp_size=None)(data_iterator=iter(batches), **_step_kwargs(model))
    return [buffer.grad_data.clone() for buffer in model.buffers]


@pytest.mark.run_only_on("GPU")
def test_the_three_passes_measure_the_lever_against_the_floor_and_leave_the_posture_gradient(one_rank_world, tmp_path):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    model, optimizer = _model_and_optimizer()
    lever = _NormEpsLever(model.module.norm)
    replay = StepReplay(load_replay_spec(_write_spec(tmp_path)), [model], optimizer, lever, tensor_parallel_size=1)
    batches = _batches(MICRO_BATCHES + 1)
    data_iterator = iter(batches)

    model.zero_grad_buffer()
    optimizer.zero_grad()
    losses, readings = replay.run(
        get_forward_backward_func(pp_size=1, vp_size=None), data_iterator, _step_kwargs(model)
    )
    after_replay = [buffer.grad_data.clone() for buffer in model.buffers]

    # The step took its own micro-batches once: the next item is the one after them.
    assert next(data_iterator) is batches[MICRO_BATCHES]
    assert model.module.norm.eps == POSTURE_EPS
    assert len(losses) == MICRO_BATCHES
    # The buffers hold the posture gradient of those micro-batches, as a plain step would leave them.
    for replayed, plain in zip(after_replay, _posture_gradient(model, optimizer, batches[:MICRO_BATCHES])):
        torch.testing.assert_close(replayed, plain)
    # The posture against itself (A against C) is the floor; the lever (B against C) moves the norm and every group
    # downstream of it, and the loss.
    for name in ("linear", "norm"):
        group = readings["groups"][name]
        assert group["A_vs_C"]["rel_l2_error"] < 1e-6
        assert group["A_vs_C"]["cosine"] == pytest.approx(1.0, abs=1e-6)
        assert group["B_vs_C"]["rel_l2_error"] > 1e-3
        assert group["norm_A"] == pytest.approx(group["norm_C"], rel=1e-6)
    loss = readings["loss"]
    assert loss["A"]["mean"] == pytest.approx(loss["C"]["mean"], rel=1e-6)
    assert abs(loss["B"]["mean"] - loss["C"]["mean"]) > 1e-4 * loss["C"]["mean"]
    assert loss["C"]["micro_batches"] == MICRO_BATCHES


class _NoLever:
    """A lever that changes nothing, so that pass B repeats the posture (the real lever, BF16 Mamba state, needs a
    Mamba model, which the routed model has not)."""

    def on(self):
        pass

    def off(self):
        pass


@pytest.mark.run_only_on("GPU")
def test_every_pass_routes_with_the_steps_expert_bias_and_the_step_updates_it_once(one_rank_world, tmp_path):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    model, optimizer = _routed_model_and_optimizer()
    plain_model, plain_optimizer = _routed_model_and_optimizer()
    start_bias = model.module.router.expert_bias.clone()
    replay = StepReplay(
        load_replay_spec(_write_spec(tmp_path)), [model], optimizer, _NoLever(), tensor_parallel_size=1
    )
    batches = _batches(MICRO_BATCHES)

    model.zero_grad_buffer()
    optimizer.zero_grad()
    _, readings = replay.run(get_forward_backward_func(pp_size=1, vp_size=None), iter(batches), _step_kwargs(model))
    plain_gradient = _posture_gradient(plain_model, plain_optimizer, batches)

    # One plain step moves the bias (so a second update would route differently), and the replayed step leaves the
    # bias and the gradient that one plain step leaves.
    plain_bias = plain_model.module.router.expert_bias
    assert not torch.equal(plain_bias, start_bias)
    torch.testing.assert_close(model.module.router.expert_bias, plain_bias, rtol=0, atol=0)
    for replayed, plain in zip([buffer.grad_data for buffer in model.buffers], plain_gradient):
        torch.testing.assert_close(replayed, plain)
    assert not model.module.router.frozen_expert_bias
    # All three passes routed with the step's bias: A, B and C agree.
    for pair in ("A_vs_C", "B_vs_C"):
        assert readings["groups"]["other"][pair]["rel_l2_error"] < 1e-6


class _CallCountingModel(GradientPathsModel):
    """The gradient paths model with a buffer that each forward pass moves, as a forward-backward call that keeps
    state between calls would."""

    def __init__(self):
        super().__init__()
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, x):
        self.calls += 1
        return super().forward(x)


@pytest.mark.run_only_on("GPU")
def test_a_pass_that_moves_a_module_buffer_is_refused(one_rank_world, tmp_path):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    torch.manual_seed(1234)
    model, optimizer = _ddp_and_optimizer(_CallCountingModel().cuda(), config=None)
    replay = StepReplay(
        load_replay_spec(_write_spec(tmp_path)), [model], optimizer, _NoLever(), tensor_parallel_size=1
    )
    model.zero_grad_buffer()
    optimizer.zero_grad()
    with pytest.raises(RuntimeError, match=r"pass A moved the module buffer module\.calls"):
        replay.run(
            get_forward_backward_func(pp_size=1, vp_size=None), iter(_batches(MICRO_BATCHES)), _step_kwargs(model)
        )


@pytest.mark.run_only_on("GPU")
def test_the_sample_readings_equal_the_full_gradient_readings_when_every_element_is_sampled(one_rank_world, tmp_path):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    model, optimizer = _model_and_optimizer()
    lever = _NormEpsLever(model.module.norm)
    replay = StepReplay(load_replay_spec(_write_spec(tmp_path)), [model], optimizer, lever, tensor_parallel_size=1)
    batches = _batches(MICRO_BATCHES)
    model.zero_grad_buffer()
    optimizer.zero_grad()
    _, readings = replay.run(get_forward_backward_func(pp_size=1, vp_size=None), iter(batches), _step_kwargs(model))

    posture = _posture_gradient(model, optimizer, batches)
    lever.on()
    try:
        candidate = _posture_gradient(model, optimizer, batches)
    finally:
        lever.off()
    # One rank owns every element, and the sample covers every element of the linear group: its cosine is the cosine
    # of the whole linear gradients, which sit in the buffer as the parameters' main_grad views.
    linear = [
        p for n, p in model.named_parameters() if n.endswith(("fused.weight", "megatron.weight", "plain.weight"))
    ]
    (k,) = {k for k, buffer in enumerate(model.buffers) for p in linear if p in buffer.param_index_map}
    offsets = model.buffers[k].param_index_map
    index = torch.cat([torch.arange(*offsets[p][:2], device="cuda") for p in linear])
    b, c = candidate[k][index].double(), posture[k][index].double()
    expected_cosine = float((b * c).sum() / (b.norm() * c.norm()))
    assert readings["groups"]["linear"]["B_vs_C"]["cosine"] == pytest.approx(expected_cosine, rel=1e-6)
    assert readings["groups"]["linear"]["norm_B"] == pytest.approx(float(b.norm()), rel=1e-5)


@pytest.mark.run_only_on("GPU")
def test_the_callback_replays_only_the_spec_iterations_and_writes_their_readings(one_rank_world, tmp_path):
    from megatron.bridge.training.callbacks import CallbackManager
    from megatron.bridge.training.state import GlobalState

    model, optimizer = _model_and_optimizer()
    spec = load_replay_spec(_write_spec(tmp_path))
    callback = StepReplayCallback(spec, "run7")
    calls = []

    def schedule(**kwargs):
        from megatron.core.pipeline_parallel import get_forward_backward_func

        calls.append(kwargs["forward_only"] if "forward_only" in kwargs else False)
        return get_forward_backward_func(pp_size=1, vp_size=None)(**kwargs)

    manager = CallbackManager()
    manager.add(callback)
    step = manager.wrap_forward_backward_func(schedule)
    state = GlobalState()
    callback.state = state
    callback.replay = StepReplay(spec, [model], optimizer, _NormEpsLever(model.module.norm), tensor_parallel_size=1)

    # The step counter reads 0 during iteration 1 and 1 during iteration 2 (the loop increments it after the step).
    for counter, expected_calls in ((0, 1), (1, 3)):
        state.train_state.step = counter
        calls.clear()
        step(data_iterator=iter(_batches(MICRO_BATCHES)), forward_only=False, **_step_kwargs(model))
        assert len(calls) == expected_calls
    calls.clear()
    step(data_iterator=iter(_batches(MICRO_BATCHES)), forward_only=True, **_step_kwargs(model))
    assert calls == [True]

    written = json.loads((tmp_path / "out" / "run7_iter2.json").read_text())
    assert written["iteration"] == 2
    assert written["spec"]["lever"] == "bf16_mamba_state"
    assert set(written["loss"]) == {"A", "B", "C"}
    assert not (tmp_path / "out" / "run7_iter1.json").exists()


@pytest.mark.run_only_on("GPU")
def test_a_group_list_without_a_catch_all_is_refused(one_rank_world, tmp_path):
    model, optimizer = _model_and_optimizer()
    spec = load_replay_spec(_write_spec(tmp_path, groups=GROUPS[:1]))
    with pytest.raises(ValueError, match="in no group"):
        StepReplay(spec, [model], optimizer, _NormEpsLever(model.module.norm), tensor_parallel_size=1)


@pytest.mark.run_only_on("GPU")
def test_a_sample_over_the_byte_budget_or_a_second_model_chunk_is_refused(one_rank_world, tmp_path):
    model, optimizer = _model_and_optimizer()
    lever = _NormEpsLever(model.module.norm)
    with pytest.raises(ValueError, match="over the budget"):
        StepReplay(load_replay_spec(_write_spec(tmp_path, max_bytes_per_rank=1)), [model], optimizer, lever, 1)
    with pytest.raises(ValueError, match="one model chunk"):
        StepReplay(load_replay_spec(_write_spec(tmp_path)), [model, model], optimizer, lever, 1)


@pytest.mark.run_only_on("GPU")
def test_a_list_of_data_iterators_is_refused(one_rank_world, tmp_path):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    model, optimizer = _model_and_optimizer()
    replay = StepReplay(
        load_replay_spec(_write_spec(tmp_path)), [model], optimizer, _NormEpsLever(model.module.norm), 1
    )
    with pytest.raises(ValueError, match="one data iterator"):
        replay.run(get_forward_backward_func(pp_size=1, vp_size=None), [iter(_batches(1))], _step_kwargs(model))


@pytest.mark.run_only_on("GPU")
def test_a_rank_without_a_data_iterator_runs_the_three_passes(one_rank_world, tmp_path):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    model, optimizer = _model_and_optimizer()
    replay = StepReplay(
        load_replay_spec(_write_spec(tmp_path)), [model], optimizer, _NormEpsLever(model.module.norm), 1
    )
    # A pipeline stage that reads no data gets None as its iterator. This forward step makes its own input then, as
    # such a stage takes its input from the previous stage.
    batch = _batches(1)[0]

    def forward_step_without_data(data_iterator, model):
        assert data_iterator is None
        return _forward_step(iter([batch]), model)

    kwargs = _step_kwargs(model) | {"forward_step_func": forward_step_without_data}
    model.zero_grad_buffer()
    optimizer.zero_grad()
    _, readings = replay.run(get_forward_backward_func(pp_size=1, vp_size=None), None, kwargs)
    assert readings["groups"]["linear"]["A_vs_C"]["rel_l2_error"] < 1e-6
    assert readings["groups"]["linear"]["B_vs_C"]["rel_l2_error"] > 1e-3


@pytest.mark.run_only_on("GPU")
def test_a_group_whose_sampled_reference_is_zero_carries_its_norms_alone(one_rank_world, tmp_path):
    from megatron.core.pipeline_parallel import get_forward_backward_func

    model, optimizer = _model_and_optimizer()
    groups = [{"name": "fused", "pattern": r"fused\.weight$", "elements": 10**7}, *GROUPS]
    spec = load_replay_spec(_write_spec(tmp_path, groups=groups))
    replay = StepReplay(spec, [model], optimizer, _NormEpsLever(model.module.norm), 1)
    # A zero input gives the first linear layer, which has no bias, a zero weight gradient in every pass.
    zeros = [{"x": torch.zeros(2, 64, dtype=torch.bfloat16, device="cuda")} for _ in range(MICRO_BATCHES)]
    model.zero_grad_buffer()
    optimizer.zero_grad()
    _, readings = replay.run(get_forward_backward_func(pp_size=1, vp_size=None), iter(zeros), _step_kwargs(model))
    fused = readings["groups"]["fused"]
    assert fused["norm_C"] == 0.0 and fused["elements_sampled"] > 0
    assert "B_vs_C" not in fused and "A_vs_C" not in fused
    assert "B_vs_C" in readings["groups"]["other"]


@pytest.mark.run_only_on("GPU")
def test_a_loss_report_without_the_language_model_loss_is_refused(one_rank_world):
    with pytest.raises(ValueError, match="no 'lm loss'"):
        loss_sums([{"other loss": torch.tensor([1.0, 2.0])}])


@pytest.mark.run_only_on("GPU")
def test_the_callback_refuses_context_parallelism(one_rank_world, tmp_path, monkeypatch):
    from megatron.core import parallel_state

    from megatron.bridge.training.callbacks import CallbackContext
    from megatron.bridge.training.state import GlobalState

    model, optimizer = _model_and_optimizer()
    callback = StepReplayCallback(load_replay_spec(_write_spec(tmp_path)), "run")
    # A context-parallel group needs more than one GPU, so the one-GPU test patches the size the callback reads.
    monkeypatch.setattr(parallel_state, "get_context_parallel_world_size", lambda: 2)
    with pytest.raises(ValueError, match="context-parallel size 1"):
        callback.on_train_start(CallbackContext(state=GlobalState(), model=[model], optimizer=optimizer))


def test_the_step_function_refuses_to_run_before_train_start(tmp_path):
    callback = StepReplayCallback(load_replay_spec(_write_spec(tmp_path)), "run")
    step = callback.wrap_forward_backward_func(lambda **kwargs: [])
    with pytest.raises(RuntimeError, match="before on_train_start"):
        step(data_iterator=None, forward_only=False)


@pytest.mark.run_only_on("GPU")
def test_the_bf16_mamba_state_lever_swaps_the_checkpointed_scan_for_the_op_it_wraps():
    from megatron.core.ssm import mamba_mixer

    from pipeline.training.patches.mamba_scan import patch_mamba_training_scan_fp32_state

    original = mamba_mixer.mamba_split_conv1d_scan_combined
    plain = getattr(original, "_wrapped", original)
    mamba_mixer.mamba_split_conv1d_scan_combined = plain
    try:
        with pytest.raises(ValueError, match="checkpoint mode"):
            Bf16MambaState()
        patch_mamba_training_scan_fp32_state(checkpointed=True)
        posture = mamba_mixer.mamba_split_conv1d_scan_combined
        lever = Bf16MambaState()
        lever.on()
        assert mamba_mixer.mamba_split_conv1d_scan_combined is plain
        lever.off()
        assert mamba_mixer.mamba_split_conv1d_scan_combined is posture
    finally:
        mamba_mixer.mamba_split_conv1d_scan_combined = original
