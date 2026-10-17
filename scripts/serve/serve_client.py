#!/usr/bin/env python3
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

"""Checks against a running OpenAI-compatible vLLM server: readiness, the evals attach contract, a tool call.

Standard library only, so it runs under the host Python in the batch job. Every failure surfaces as a RuntimeError
or an OSError that names what was asked, so the orchestrator can report it and clean up.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any


def request_json(url: str, *, body: dict | None = None, timeout: float) -> tuple[int, Any]:
    """GET (or POST ``body``) and return (status, parsed JSON or text). A network failure raises OSError."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode()
            status = response.status
    except urllib.error.HTTPError as error:
        text, status = error.read().decode(), error.code
    except http.client.HTTPException as error:  # a truncated or malformed reply
        raise OSError(f"{url}: {error!r}") from error
    try:
        return status, json.loads(text)
    except json.JSONDecodeError:
        return status, text


def wait_until_healthy(origin: str, *, still_running: Callable[[], bool], timeout_s: float, poll_s: float) -> float:
    """Poll ``GET /health`` until it answers 200; return the seconds taken. Raise if the engine ends or time runs out."""
    started = time.monotonic()
    last = "no answer yet"
    while time.monotonic() - started < timeout_s:
        if not still_running():
            raise RuntimeError(f"the engine process ended or a stop was requested before /health answered ({last})")
        try:
            status, _ = request_json(f"{origin}/health", timeout=10)
            last = f"/health returned {status}"
            if status == 200:
                return time.monotonic() - started
        except OSError as error:
            last = f"/health: {error}"
        time.sleep(poll_s)
    raise TimeoutError(f"/health did not answer 200 within {timeout_s} s ({last})")


def check_contract(origin: str, *, served_name: str, model: str, max_model_len: int) -> dict:
    """The checks geodesic-evals' attach mode makes: the served id, max_model_len, and root equal to the model path.

    Also reads the server's version. Returns the model card's id, root and max_model_len with that ``vllm_version``;
    raises RuntimeError naming what differs, or when ``/v1/models`` or ``/version`` does not answer as vLLM does.
    """
    status, body = request_json(f"{origin}/v1/models", timeout=30)
    if status != 200 or not isinstance(body, dict) or not body.get("data"):
        raise RuntimeError(f"{origin}/v1/models returned {status}: {str(body)[:300]}")
    cards = {card.get("id"): card for card in body["data"]}
    if served_name not in cards:
        raise RuntimeError(f"served name {served_name!r} not in {sorted(map(str, cards))}")
    card = cards[served_name]
    if card.get("max_model_len") != max_model_len:
        raise RuntimeError(f"max_model_len is {card.get('max_model_len')}, the configuration says {max_model_len}")
    if os.path.realpath(card.get("root") or "") != os.path.realpath(model):
        raise RuntimeError(f"root {card.get('root')!r} does not resolve to the model path {model!r}")
    status, version = request_json(f"{origin}/version", timeout=10)
    if status != 200 or not isinstance(version, dict) or not isinstance(version.get("version"), str):
        raise RuntimeError(f"{origin}/version returned {status} without a version string: {str(version)[:300]}")
    return {
        "id": served_name,
        "root": card["root"],
        "max_model_len": card["max_model_len"],
        "vllm_version": version["version"],
    }


def completion_probe(origin: str, served_name: str, *, timeout_s: float, attempts: int, pause_s: float) -> dict:
    """One-token completion, the strict readiness gate geodesic-evals uses (the model list answers before the engine can).

    It is the first real request on a cold engine, so it gets the long timeout and is retried.
    """
    result: dict[str, Any] = {"ok": False}
    for attempt in range(1, attempts + 1):
        try:
            status, body = request_json(
                f"{origin}/v1/completions",
                body={"model": served_name, "prompt": "hi", "max_tokens": 1, "temperature": 0.0},
                timeout=timeout_s,
            )
            result = {"status": status, "ok": status == 200, "attempt": attempt}
            if status != 200:
                result["body"] = str(body)[:500]
        except OSError as error:
            result = {"ok": False, "attempt": attempt, "error": repr(error)}
        if result["ok"]:
            break
        time.sleep(pause_s)
    return result


TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _tool_call_once(origin: str, served_name: str, kwargs: dict, *, max_tokens: int, timeout_s: float) -> dict:
    """One chat request that must end in a parsed get_weather call. Sampling is the engine's own defaults."""
    status, body = request_json(
        f"{origin}/v1/chat/completions",
        body={
            "model": served_name,
            "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
            "tools": [TOOL],
            "tool_choice": "auto",
            "max_tokens": max_tokens,
            "chat_template_kwargs": kwargs,
        },
        timeout=timeout_s,
    )
    result: dict[str, Any] = {"status": status, "ok": False}
    try:
        choice = body["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls") or []
        result.update(
            finish_reason=choice.get("finish_reason"),
            reasoning_separated=bool(message.get("reasoning") or message.get("reasoning_content")),
            tool_calls=[{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in calls],
        )
        arguments = json.loads(calls[0]["function"]["arguments"]) if calls else {}
        result["ok"] = bool(calls) and calls[0]["function"]["name"] == "get_weather" and "city" in arguments
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        result["body"] = str(body)[:500]
    return result


def tool_call_probe(
    origin: str,
    served_name: str,
    *,
    variants: Sequence[tuple[str, dict]],
    max_tokens: int,
    timeout_s: float,
    attempts: int,
    pause_s: float,
) -> dict:
    """Try each ``(name, chat_template_kwargs)`` request variant, in order, up to ``attempts`` times.

    ``ok`` is true if any variant gives a parsed tool call, and the later variants are tried only after the earlier
    ones fail. ``variant_passed`` names the first variant that passed, so a pass that needed a later one is visible.
    """
    outcomes: dict[str, Any] = {}
    for name, kwargs in variants:
        for attempt in range(1, attempts + 1):
            try:
                outcome = _tool_call_once(origin, served_name, kwargs, max_tokens=max_tokens, timeout_s=timeout_s)
            except OSError as error:
                outcome = {"ok": False, "error": repr(error)}
            outcome["attempt"] = attempt
            outcomes[name] = outcome
            if outcome["ok"]:
                break
            time.sleep(pause_s)
        if outcomes[name]["ok"]:
            break
    passed = [name for name, outcome in outcomes.items() if outcome["ok"]]
    return {"ok": bool(passed), "variant_passed": passed[0] if passed else None, "variants": outcomes}
