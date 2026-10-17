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

"""Shared setup for the serve-pipeline tests: the scripts on ``sys.path``, a stand-in server, and a config writer.

The stand-in is the vLLM server itself: the real one needs the node's GPUs and a terabyte of weights. The stand-in
answers the routes the serve scripts call with the shapes vLLM 0.22.1 returns, so the real client and orchestrator code
run against a real HTTP socket. The config writer composes a shipped configuration with the repo's own
``load_composed_yaml``, so the tests read the same values the cluster does.
"""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml
from scripts.training.config_compose import load_composed_yaml

from tests.unit_tests.script_imports import importable


REPO_ROOT = Path(__file__).resolve().parents[2]
SERVE_SCRIPTS = REPO_ROOT / "scripts" / "serve"
SERVE_CONFIGS = REPO_ROOT / "configs" / "serve"
importable(SERVE_SCRIPTS)

SERVED_NAME = "FAKE-MODEL"
FAKE_VLLM_VERSION = "0.22.1"
ULTRA_4NODE = "ultra_4node.yaml"


def good_tool_message() -> dict:
    """A chat message as vLLM returns it when the reasoning and tool-call parsers both worked."""
    return {
        "role": "assistant",
        "content": None,
        "reasoning": "The user wants the weather, so I call the tool.",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
            }
        ],
    }


class FakeVllm:
    """A thread serving the routes the serve scripts call. Behaviour is set by plain attributes before a test acts.

    ``completion_statuses`` and ``chat_replies`` are consumed one request at a time; once empty, the defaults apply
    (a 200 for a completion, a good tool call for a chat request). ``requests`` records every POST body.
    """

    def __init__(self, *, root: str, max_model_len: int):
        self.health_status = 200
        self.models_status = 200
        self.version_status = 200
        self.served_name = SERVED_NAME
        self.root = root
        self.max_model_len = max_model_len
        self.version: str | None = FAKE_VLLM_VERSION
        self.completion_statuses: list[int] = []
        self.chat_replies: list[Callable[[], tuple[int, Any]]] = []
        self.requests: list[tuple[str, dict]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the test output clean
                pass

            def _reply(self, status: int, body: Any) -> None:
                payload = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == "/health":
                    self._reply(owner.health_status, {})
                elif self.path == "/v1/models":
                    card = {"id": owner.served_name, "root": owner.root, "max_model_len": owner.max_model_len}
                    self._reply(owner.models_status, {"object": "list", "data": [card]})
                elif self.path == "/version":
                    self._reply(owner.version_status, {"version": owner.version})
                else:
                    self._reply(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append((self.path, body))
                if self.path == "/v1/completions":
                    self._reply(
                        owner.completion_statuses.pop(0) if owner.completion_statuses else 200, {"choices": []}
                    )
                elif self.path == "/v1/chat/completions":
                    if owner.chat_replies:
                        status, payload = owner.chat_replies.pop(0)()
                    else:
                        status, payload = (
                            200,
                            {"choices": [{"finish_reason": "tool_calls", "message": good_tool_message()}]},
                        )
                    self._reply(status, payload)
                else:
                    self._reply(404, {})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def chat_reply(message: dict, finish_reason: str = "stop") -> Callable[[], tuple[int, Any]]:
    """A canned chat response carrying ``message``."""
    return lambda: (200, {"choices": [{"finish_reason": finish_reason, "message": message}]})


def make_model_dir(root: Path, layers: int = 4) -> Path:
    """A model directory the serve configuration accepts: a name for the served model and a config.json."""
    model = root / SERVED_NAME
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": layers}))
    return model


def write_serve_config(tmp_path: Path, shipped: str, *, mutate: Callable[[dict], None] | None = None) -> Path:
    """Write the shipped serve configuration ``shipped`` (composed) into ``tmp_path`` with its paths pointed there.

    The composed values are the shipped ones; ``mutate`` then edits them. The model directory, overlay, logs,
    endpoint files and stop file all live under ``tmp_path``; the fabric file is copied beside the configuration,
    because the configuration names it relative to itself. The layer split is cleared, because the test model has
    four layers.
    """
    config = load_composed_yaml(SERVE_CONFIGS / shipped)
    model = tmp_path / "models" / SERVED_NAME
    if not model.exists():
        make_model_dir(tmp_path / "models")
    (tmp_path / "overlay").mkdir(exist_ok=True)
    config["run"].update(
        log_dir=str(tmp_path / "logs"),
        endpoint_file=str(tmp_path / "serving" / "endpoint.json"),
        coherence_url_file=str(tmp_path / "coherence" / f"{SERVED_NAME}.endpoint"),
        stop_file=str(tmp_path / "serving" / "STOP"),
    )
    config["container"].update(python_overlay=str(tmp_path / "overlay"))
    config["engine"].update(model=str(model), pp_layer_partition=None)
    fabric_file = config["container"]["fabric_env_file"]
    if mutate is not None:
        mutate(config)
    path = tmp_path / "serve.yaml"
    path.write_text(yaml.safe_dump(config))
    shutil.copy(SERVE_CONFIGS / fabric_file, tmp_path / fabric_file)
    return path
