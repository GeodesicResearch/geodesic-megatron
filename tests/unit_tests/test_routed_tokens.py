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
"""Tests of the routed-token report (scripts/telemetry/routed_tokens.py; the line is described in
docs/isambard/training-pipeline.md). The GPU tests hook the router of a real Megatron-Core MoE layer over a one-rank
NCCL world, so the counts come from the routing map that the router itself returns.
"""

import re

import pytest
import torch
from scripts.telemetry.routed_tokens import RoutedTokenCounter, RoutedTokenShareCallback, tokens_per_rank

from megatron.bridge.training.callbacks import CallbackContext
from tests.unit_tests.ddp_models import RoutedModel, router_config
from tests.unit_tests.moe_layers import real_moe_layer
from tests.unit_tests.one_rank_nccl_world import one_rank_model_parallel_state


TOKENS = 16
TOPK = 2


@pytest.fixture
def one_rank_world():
    """Real world-1 Megatron parallel state, expert groups included."""
    with one_rank_model_parallel_state(seed=1234, expert_model_parallel_size=1):
        yield


def _hidden_states():
    """One micro-batch of ``TOKENS`` tokens, sequence-first as the layers take it."""
    return torch.randn(TOKENS, 1, 64, dtype=torch.bfloat16, device="cuda")


def _layer(layer_number: int):
    layer = real_moe_layer("alltoall", "deepep", num_experts=4, topk=TOPK).cuda()
    layer.set_layer_number(layer_number)
    return layer


def test_each_rank_receives_the_tokens_of_its_own_block_of_experts():
    tokens_per_expert = torch.tensor([3, 1, 0, 4, 2, 2, 5, 7])
    assert tokens_per_rank(tokens_per_expert, 4).tolist() == [4, 4, 4, 12]
    assert tokens_per_rank(tokens_per_expert, 1).tolist() == [24]


def test_experts_that_do_not_split_evenly_over_the_ranks_are_refused():
    with pytest.raises(ValueError, match="6 experts do not split evenly over 4 expert-parallel ranks"):
        tokens_per_rank(torch.ones(6, dtype=torch.int64), 4)


def test_a_report_interval_below_one_is_refused():
    with pytest.raises(ValueError, match="at least 1, not 0"):
        RoutedTokenShareCallback(report_interval=0)


@pytest.mark.run_only_on("GPU")
def test_the_counter_adds_every_router_pass_and_starts_again_at_a_reset(one_rank_world):
    layer = _layer(3)
    counter = RoutedTokenCounter([torch.nn.ModuleList([layer])])
    hidden = _hidden_states()

    _, routing_map = layer.router(hidden)
    ((layer_number, counts),) = counter.layers
    assert layer_number == 3
    assert counts.tolist() == routing_map.sum(dim=0).tolist()
    assert int(counts.sum()) == TOKENS * TOPK

    layer.router(hidden)
    assert counts.tolist() == (2 * routing_map.sum(dim=0)).tolist()

    counter.reset()
    assert counts.tolist() == [0, 0, 0, 0]


@pytest.mark.run_only_on("GPU")
def test_on_one_expert_rank_the_rank_holds_every_routed_token_and_its_share_is_one(one_rank_world):
    from megatron.core import parallel_state

    layer = _layer(5)
    counter = RoutedTokenCounter([torch.nn.ModuleList([layer])])
    layer.router(_hidden_states())

    rows = counter.shares(
        parallel_state.get_expert_model_parallel_group(), parallel_state.get_expert_data_parallel_group()
    )
    assert rows == [(5, TOKENS * TOPK, float(TOKENS * TOPK), 1.0, 1.0)]


@pytest.mark.run_only_on("GPU")
def test_the_callback_prints_each_stages_counts_at_report_iterations_only(one_rank_world, capsys):
    from megatron.bridge.training.state import GlobalState

    layer = _layer(3)
    callback = RoutedTokenShareCallback(report_interval=2)
    state = GlobalState()
    ctx = CallbackContext(state=state, model=[torch.nn.ModuleList([layer])])
    callback.on_train_start(ctx)
    printed = []
    for step in (0, 1):
        state.train_state.step = step
        callback.on_train_step_start(ctx)
        layer.router(_hidden_states())
        callback.on_train_step_end(ctx)
        printed.append(capsys.readouterr().out.splitlines())

    assert printed[0] == []
    assert printed[1][-1] == (
        f"[routed-tokens] iteration 2 pp_stage=0: layer 3 largest {TOKENS * TOPK} mean {TOKENS * TOPK:.1f} "
        "share 1.000 stage share 1.000"
    )


@pytest.mark.run_only_on("GPU")
def test_the_bias_digest_follows_every_bit_of_the_expert_bias(one_rank_world):
    model = RoutedModel(router_config(bias_update_rate=0.5)).cuda()
    counter = RoutedTokenCounter([model, torch.nn.ModuleList([_layer(3)])])
    first, unbiased = counter.bias_digests()
    assert re.fullmatch(r"[0-9a-f]{16}", first)
    assert unbiased is None

    bias = model.router.expert_bias
    kept = bias[3].clone()
    bias[3] = torch.nextafter(kept, torch.ones_like(kept))
    assert counter.bias_digests()[0] != first
    bias[3] = kept
    assert counter.bias_digests()[0] == first


@pytest.mark.run_only_on("GPU")
def test_the_line_of_a_router_with_expert_bias_ends_with_its_digest(one_rank_world, capsys):
    from megatron.bridge.training.state import GlobalState

    model = RoutedModel(router_config(bias_update_rate=0.5)).cuda()
    callback = RoutedTokenShareCallback(report_interval=1)
    state = GlobalState()
    ctx = CallbackContext(state=state, model=[model])
    callback.on_train_start(ctx)
    callback.on_train_step_start(ctx)
    model(torch.randn(TOKENS, 64, dtype=torch.bfloat16, device="cuda"))
    callback.on_train_step_end(ctx)

    (digest,) = callback.counter.bias_digests()
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"[routed-tokens] iteration 1 pp_stage=0: layer 1 largest {TOKENS * TOPK} mean {TOKENS * TOPK:.1f} "
        f"share 1.000 stage share 1.000 bias {digest}"
    )


@pytest.mark.run_only_on("GPU")
def test_a_model_without_a_moe_layer_reports_nothing(one_rank_world, capsys):
    """A dense model's log carries no routed-token lines; a stage without a MoE layer inside a MoE model still prints
    its line, "moe_layers=0"."""
    from megatron.bridge.training.state import GlobalState

    callback = RoutedTokenShareCallback(report_interval=1)
    state = GlobalState()
    ctx = CallbackContext(state=state, model=[torch.nn.Linear(2, 2)])
    callback.on_train_start(ctx)
    callback.on_train_step_start(ctx)
    callback.on_train_step_end(ctx)

    assert "[routed-tokens]" not in capsys.readouterr().out
