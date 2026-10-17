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

"""The checks that decide whether an engine is published must pass a good engine and refuse a wrong one.

`scripts/serve/serve_client.py` asks a running vLLM server for its health, its model card and a tool call. The
endpoint file is written only if every check passes, and a consumer treats that file as proof, so a check that
passes a wrong engine, or fails a good one after a terabyte load, is the failure to prevent. The client code is the
real code, talking over a real socket to a stand-in server (the real one needs the GPUs); each test sets one
behaviour of that server.
"""

from __future__ import annotations

import importlib
import time

import pytest
from scripts.training.config_compose import load_composed_yaml

from tests.unit_tests.serve_fixtures import (
    FAKE_VLLM_VERSION,
    SERVE_CONFIGS,
    SERVED_NAME,
    ULTRA_4NODE,
    FakeVllm,
    chat_reply,
    good_tool_message,
)


serve_client = importlib.import_module("serve_client")

# The request shapes the shipped configuration probes with, in its order.
VARIANTS = [
    (variant["name"], variant["chat_template_kwargs"])
    for variant in load_composed_yaml(SERVE_CONFIGS / ULTRA_4NODE)["smoke"]["tool_call_variants"]
]


@pytest.fixture
def engine(tmp_path):
    model = tmp_path / SERVED_NAME
    model.mkdir()
    server = FakeVllm(root=str(model), max_model_len=65536)
    server.model_path = str(model)
    yield server
    server.close()


def contract(engine, **overrides):
    arguments = {"served_name": SERVED_NAME, "model": engine.model_path, "max_model_len": 65536} | overrides
    return serve_client.check_contract(engine.origin, **arguments)


def test_a_healthy_engine_passes_the_contract_and_reports_its_version(engine):
    assert contract(engine) == {
        "id": SERVED_NAME,
        "root": engine.model_path,
        "max_model_len": 65536,
        "vllm_version": FAKE_VLLM_VERSION,
    }


def test_the_contract_accepts_a_root_that_resolves_to_the_model_through_a_symlink(engine, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(engine.model_path)
    engine.root = str(link)
    assert contract(engine)["root"] == str(link)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda e: setattr(e, "served_name", "OTHER"), "not in"),
        (lambda e: setattr(e, "max_model_len", 32768), "max_model_len is 32768"),
        (lambda e: setattr(e, "root", "/somewhere/else"), "does not resolve to the model path"),
        (lambda e: setattr(e, "models_status", 503), "returned 503"),
    ],
)
def test_the_contract_refuses_an_engine_that_is_not_the_one_asked_for(engine, change, match):
    change(engine)
    with pytest.raises(RuntimeError, match=match):
        contract(engine)


@pytest.mark.parametrize(
    "change",
    [
        lambda e: setattr(e, "version", None),  # the stand-in answers 200 with {"version": null}
        lambda e: setattr(e, "version_status", 500),
    ],
    ids=["no version string", "error status"],
)
def test_an_engine_that_does_not_report_its_version_is_refused(engine, change):
    change(engine)
    with pytest.raises(RuntimeError, match="/version returned"):
        contract(engine)


def test_health_returns_the_seconds_taken_once_the_engine_answers(engine):
    seconds = serve_client.wait_until_healthy(engine.origin, still_running=lambda: True, timeout_s=5, poll_s=0.01)
    assert 0 <= seconds < 5


def test_health_waits_through_503s(engine):
    engine.health_status = 503
    polls = []

    def running():
        polls.append(1)
        if len(polls) == 3:
            engine.health_status = 200
        return True

    serve_client.wait_until_healthy(engine.origin, still_running=running, timeout_s=5, poll_s=0.01)
    assert len(polls) >= 3


def test_health_stops_waiting_when_the_engine_process_ends(engine):
    engine.health_status = 503
    with pytest.raises(RuntimeError, match="ended or a stop was requested"):
        serve_client.wait_until_healthy(engine.origin, still_running=lambda: False, timeout_s=5, poll_s=0.01)


def test_health_gives_up_at_the_deadline_and_names_the_last_answer(engine):
    engine.health_status = 503
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="/health returned 503"):
        serve_client.wait_until_healthy(engine.origin, still_running=lambda: True, timeout_s=0.3, poll_s=0.05)
    assert time.monotonic() - started < 3


def test_health_reports_a_closed_port_as_a_connection_problem(engine):
    origin = engine.origin
    engine.close()
    with pytest.raises(TimeoutError, match="/health:"):
        serve_client.wait_until_healthy(origin, still_running=lambda: True, timeout_s=0.3, poll_s=0.05)


def completion(engine, **overrides):
    arguments = {"timeout_s": 5, "attempts": 2, "pause_s": 0.01} | overrides
    return serve_client.completion_probe(engine.origin, SERVED_NAME, **arguments)


def test_the_completion_probe_sends_the_one_token_request_evals_uses(engine):
    assert completion(engine) == {"status": 200, "ok": True, "attempt": 1}
    path, body = engine.requests[0]
    assert path == "/v1/completions"
    assert body == {"model": SERVED_NAME, "prompt": "hi", "max_tokens": 1, "temperature": 0.0}


def test_the_completion_probe_retries_a_cold_engine(engine):
    engine.completion_statuses = [503]
    assert completion(engine)["attempt"] == 2


def test_the_completion_probe_keeps_the_answer_that_made_it_fail(engine):
    engine.completion_statuses = [503, 503]
    result = completion(engine)
    assert result["ok"] is False and result["status"] == 503 and "body" in result


def test_the_completion_probe_survives_a_dead_connection(engine):
    origin = engine.origin
    engine.close()
    result = serve_client.completion_probe(origin, SERVED_NAME, timeout_s=1, attempts=1, pause_s=0.01)
    assert result["ok"] is False and "error" in result


def tool_probe(engine, **overrides):
    arguments = {"variants": VARIANTS, "max_tokens": 64, "timeout_s": 5, "attempts": 2, "pause_s": 0.01} | overrides
    return serve_client.tool_call_probe(engine.origin, SERVED_NAME, **arguments)


def test_a_parsed_tool_call_passes_on_the_first_request_shape(engine):
    result = tool_probe(engine)
    assert result["ok"] and result["variant_passed"] == "enable_thinking"
    outcome = result["variants"]["enable_thinking"]
    assert outcome["finish_reason"] == "tool_calls" and outcome["reasoning_separated"] is True
    path, body = engine.requests[0]
    assert path == "/v1/chat/completions"
    assert body["chat_template_kwargs"] == {"enable_thinking": True}  # the shape evals sends, nothing extra
    assert "temperature" not in body  # the engine's own sampling defaults apply
    assert body["tools"][0]["function"]["name"] == "get_weather" and body["max_tokens"] == 64


def test_only_the_variants_it_is_given_are_tried_in_the_order_given(engine):
    no_call = chat_reply({"role": "assistant", "content": "I cannot tell.", "tool_calls": []})
    engine.chat_replies = [no_call] * 2
    result = tool_probe(engine, variants=[("only", {"enable_thinking": False})])
    assert result["ok"] is False and list(result["variants"]) == ["only"]
    assert [body["chat_template_kwargs"] for _, body in engine.requests] == [{"enable_thinking": False}] * 2


def test_a_pass_that_needed_the_vendor_request_shape_says_so(engine):
    no_call = chat_reply({"role": "assistant", "content": "I cannot tell.", "tool_calls": []})
    engine.chat_replies = [no_call, no_call, chat_reply(good_tool_message(), "tool_calls")]
    result = tool_probe(engine)
    assert result["ok"] and result["variant_passed"] == "enable_thinking+force_nonempty_content"
    assert result["variants"]["enable_thinking"]["ok"] is False
    assert engine.requests[-1][1]["chat_template_kwargs"] == {"enable_thinking": True, "force_nonempty_content": True}


def test_one_retry_rescues_a_single_bad_sample(engine):
    engine.chat_replies = [chat_reply({"role": "assistant", "content": "hmm", "tool_calls": []})]
    result = tool_probe(engine)
    assert result["ok"] and result["variant_passed"] == "enable_thinking"
    assert result["variants"]["enable_thinking"]["attempt"] == 2


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "content": "x", "tool_calls": []},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "other", "arguments": '{"city": "Paris"}'}}],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "get_weather", "arguments": "{}"}}],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "get_weather", "arguments": "not json"}}],
        },
    ],
    ids=["no call", "wrong function", "missing argument", "arguments not json"],
)
def test_a_reply_that_is_not_a_get_weather_call_with_a_city_fails_the_probe(engine, message):
    engine.chat_replies = [chat_reply(message)] * 4
    result = tool_probe(engine)
    assert result["ok"] is False and result["variant_passed"] is None
    assert len(engine.requests) == 4  # both request shapes, twice each


def test_a_malformed_reply_fails_the_probe_without_crashing_it(engine):
    engine.chat_replies = [lambda: (200, {"unexpected": True})] * 4
    result = tool_probe(engine)
    assert result["ok"] is False and "unexpected" in result["variants"]["enable_thinking"]["body"]


def test_an_error_status_fails_the_probe_and_is_kept(engine):
    engine.chat_replies = [lambda: (500, {"error": "boom"})] * 4
    outcome = tool_probe(engine)["variants"]["enable_thinking"]
    assert outcome["ok"] is False and outcome["status"] == 500


def test_reasoning_is_reported_under_either_field_name(engine):
    message = good_tool_message()
    message["reasoning_content"] = message.pop("reasoning")
    engine.chat_replies = [chat_reply(message, "tool_calls")]
    assert tool_probe(engine)["variants"]["enable_thinking"]["reasoning_separated"] is True
