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

"""Load and validate a serve configuration, and derive the launch plan from it.

A serve configuration is one YAML file (see ``configs/serve/``) that may name another under ``base_config``, composed
as ``scripts/training/config_compose.py`` composes training configs. Every key of the composed result is required and
an unknown key is an error, so a run cannot start on a value nobody wrote down. The served model name is not a key:
it is the basename of the model path, the rule geodesic-evals uses (its attach check compares them). The checkout that
holds the container shim is not a key either: it is the checkout this script lives in.

``load_plan`` checks types and values and reads only the configuration files (the ``base_config`` chain and the fabric
environment file); ``verify_paths`` checks that the model, the overlay and the layer split exist and agree, so the
first can run anywhere and the second on the cluster.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
# Run as a script, only scripts/serve/ is on sys.path; the repo root makes the shared readers below importable.
sys.path.insert(0, str(REPO_ROOT))
from scripts.nemotronh_flops_estimator import layer_pattern_from_hf_config  # noqa: E402
from scripts.training.config_compose import load_composed_yaml  # noqa: E402


GPUS_PER_NODE = 4

NONE_TYPE = type(None)

SPEC: dict[str, dict[str, Any]] = {
    "run": {
        "name": str,
        "log_dir": str,
        "endpoint_file": str,
        "coherence_url_file": (str, NONE_TYPE),
        "stop_file": str,
    },
    "slurm": {"nodes": int, "time": str},
    "container": {"image_tag": str, "python_overlay": str, "fabric_env_file": str},
    "engine": {
        "model": str,
        "tensor_parallel_size": int,
        "pipeline_parallel_size": int,
        "pp_layer_partition": (str, NONE_TYPE),
        "expert_parallel": bool,
        "ep_weight_filter": bool,
        "port": int,
        "master_port": int,
        "dtype": str,
        "max_model_len": int,
        "max_num_seqs": int,
        "max_num_batched_tokens": int,
        "gpu_memory_utilization": (int, float),
        "enforce_eager": bool,
        "trust_remote_code": bool,
        "override_generation_config": dict,
        "kernel_config": dict,
        "compilation_config": (dict, NONE_TYPE),
        "tool_call_parser": str,
        "reasoning_parser": str,
        "safetensors_load_strategy": str,
        "distributed_timeout_seconds": int,
    },
    "timeouts": {"ready_s": int, "vllm_engine_ready_s": int, "vllm_execute_model_s": int, "stop_grace_s": int},
    "smoke": {"max_tokens": int, "request_timeout_s": int, "tool_call_variants": list},
    "env": {"nccl_debug": str, "nccl_debug_subsys": str, "engine_variables": dict},
}

# Sampling defaults the engine may carry. max_new_tokens is not one of them: in vLLM 0.22.1 it is a hard cap on every
# request's max_tokens, so the engine would hold a second, hidden budget beside the one the evaluation records.
SAMPLING_DEFAULT_KEYS = frozenset({"temperature", "top_p", "top_k", "min_p", "repetition_penalty"})

# The fabric variable that names the network interface, whose IPv4 address is the engine's master address.
INTERFACE_VARIABLE = "GLOO_SOCKET_IFNAME"

RUN_NAME = re.compile(r"[A-Za-z0-9._-]+")
WALLTIME = re.compile(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})")
# The serve job's own time beyond the engine's start-up: container start and a margin after the last check.
SETUP_MARGIN_S = 600


class ConfigError(ValueError):
    """The configuration is incomplete, has an unknown key or has a wrong value."""


@dataclass(frozen=True)
class Plan:
    """What a validated configuration asks for, in the shapes the launcher needs."""

    config: dict[str, dict[str, Any]]
    repo_dir: str
    served_model_name: str
    interface: str
    common_vllm_args: list[str]
    node_env: dict[str, str]

    @property
    def nodes(self) -> int:
        return self.config["slurm"]["nodes"]


def walltime_seconds(text: str) -> int:
    """Seconds in a SLURM time limit of the form [D-]HH:MM:SS."""
    match = WALLTIME.fullmatch(text)
    if match is None:
        raise ConfigError(f"slurm.time {text!r} is not [D-]HH:MM:SS")
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def _check_types(config: dict[str, Any]) -> None:
    unknown_sections = sorted(set(config) - set(SPEC))
    missing_sections = sorted(set(SPEC) - set(config))
    if unknown_sections or missing_sections:
        raise ConfigError(f"sections: unknown {unknown_sections}, missing {missing_sections}")
    for section, keys in SPEC.items():
        values = config[section]
        if not isinstance(values, dict):
            raise ConfigError(f"{section}: must be a mapping")
        unknown, missing = sorted(set(values) - set(keys)), sorted(set(keys) - set(values))
        if unknown or missing:
            raise ConfigError(f"{section}: unknown keys {unknown}, missing keys {missing}")
        for key, expected in keys.items():
            value = values[key]
            allowed = expected if isinstance(expected, tuple) else (expected,)
            # bool is an int subclass: an int key must not accept True.
            if isinstance(value, bool) and bool not in allowed:
                raise ConfigError(f"{section}.{key}: expected {allowed}, got a bool")
            if not isinstance(value, allowed):
                raise ConfigError(f"{section}.{key}: expected {allowed}, got {type(value).__name__} ({value!r})")


def _check_positive(config: dict[str, dict[str, Any]]) -> None:
    engine, timeouts, smoke = config["engine"], config["timeouts"], config["smoke"]
    values = {
        "slurm.nodes": config["slurm"]["nodes"],
        "engine.tensor_parallel_size": engine["tensor_parallel_size"],
        "engine.pipeline_parallel_size": engine["pipeline_parallel_size"],
        "engine.max_model_len": engine["max_model_len"],
        "engine.max_num_seqs": engine["max_num_seqs"],
        "engine.max_num_batched_tokens": engine["max_num_batched_tokens"],
        "engine.distributed_timeout_seconds": engine["distributed_timeout_seconds"],
        "smoke.max_tokens": smoke["max_tokens"],
        "smoke.request_timeout_s": smoke["request_timeout_s"],
        **{f"timeouts.{key}": value for key, value in timeouts.items()},
    }
    for what, value in values.items():
        if value < 1:
            raise ConfigError(f"{what} must be positive, got {value}")


def _check_layout(config: dict[str, dict[str, Any]]) -> None:
    engine, nodes = config["engine"], config["slurm"]["nodes"]
    tp, pp = engine["tensor_parallel_size"], engine["pipeline_parallel_size"]
    if GPUS_PER_NODE % tp != 0:
        raise ConfigError(
            f"engine.tensor_parallel_size {tp} must divide {GPUS_PER_NODE} so a TP group stays inside one node"
        )
    if tp * pp != nodes * GPUS_PER_NODE:
        raise ConfigError(f"tp {tp} x pp {pp} needs {tp * pp} GPUs, but {nodes} nodes give {nodes * GPUS_PER_NODE}")
    if engine["ep_weight_filter"] and not engine["expert_parallel"]:
        raise ConfigError("engine.ep_weight_filter needs engine.expert_parallel")
    if engine["pp_layer_partition"] is not None:
        parts = _partition(engine["pp_layer_partition"])
        if len(parts) != pp or min(parts) < 1:
            raise ConfigError(f"engine.pp_layer_partition {parts} must have {pp} positive entries")


def _check_memory_fraction(config: dict[str, dict[str, Any]]) -> None:
    utilization = config["engine"]["gpu_memory_utilization"]
    if not 0.0 < utilization <= 1.0:
        raise ConfigError(f"engine.gpu_memory_utilization must be in (0, 1], got {utilization}")


def _check_ports(config: dict[str, dict[str, Any]]) -> None:
    engine = config["engine"]
    for key in ("port", "master_port"):
        if not 1024 <= engine[key] <= 65535:
            raise ConfigError(f"engine.{key} must be in 1024..65535, got {engine[key]}")
    if engine["port"] == engine["master_port"]:
        raise ConfigError("engine.port and engine.master_port must differ")


def _check_sampling_defaults(config: dict[str, dict[str, Any]]) -> None:
    extra = sorted(set(config["engine"]["override_generation_config"]) - SAMPLING_DEFAULT_KEYS)
    if extra:
        raise ConfigError(
            f"engine.override_generation_config keys {extra} are not allowed: only {sorted(SAMPLING_DEFAULT_KEYS)}"
        )


def _check_probe_variants(config: dict[str, dict[str, Any]]) -> None:
    variants = config["smoke"]["tool_call_variants"]
    if not variants:
        raise ConfigError("smoke.tool_call_variants must hold at least one variant")
    for index, variant in enumerate(variants):
        if not isinstance(variant, dict) or set(variant) != {"name", "chat_template_kwargs"}:
            raise ConfigError(f"smoke.tool_call_variants[{index}] must be a mapping of name and chat_template_kwargs")
        if not isinstance(variant["name"], str) or not isinstance(variant["chat_template_kwargs"], dict):
            raise ConfigError(
                f"smoke.tool_call_variants[{index}]: name must be a string, chat_template_kwargs a mapping"
            )
    names = [variant["name"] for variant in variants]
    if len(set(names)) != len(names):
        raise ConfigError(f"smoke.tool_call_variants names must be distinct, got {names}")


def _check_run_identity(config: dict[str, dict[str, Any]]) -> None:
    run = config["run"]
    if not RUN_NAME.fullmatch(run["name"]):
        raise ConfigError(f"run.name {run['name']!r} may only hold letters, digits, '.', '_' and '-'")
    for key in ("log_dir", "endpoint_file", "stop_file"):
        if not Path(run[key]).is_absolute():
            raise ConfigError(f"run.{key} must be an absolute path")
    if run["coherence_url_file"] is not None and not Path(run["coherence_url_file"]).is_absolute():
        raise ConfigError("run.coherence_url_file must be an absolute path or null")
    if not Path(config["engine"]["model"]).is_absolute() or config["engine"]["model"].endswith("/"):
        raise ConfigError(
            "engine.model must be an absolute path without a trailing slash (the served name is its basename)"
        )


def _check_time_budget(config: dict[str, dict[str, Any]]) -> None:
    timeouts, smoke = config["timeouts"], config["smoke"]
    if timeouts["ready_s"] > timeouts["vllm_engine_ready_s"]:
        raise ConfigError(
            "timeouts.ready_s must not exceed timeouts.vllm_engine_ready_s, or vLLM's own limit can never fire first"
        )
    needed = timeouts["ready_s"] + 2 * smoke["request_timeout_s"] + SETUP_MARGIN_S
    if walltime_seconds(config["slurm"]["time"]) < needed:
        raise ConfigError(
            f"slurm.time {config['slurm']['time']} is shorter than ready_s + 2 x smoke.request_timeout_s + {SETUP_MARGIN_S} s = {needed} s"
        )


def _partition(text: str) -> list[int]:
    try:
        return [int(part) for part in text.split(",")]
    except ValueError as error:
        raise ConfigError(f"engine.pp_layer_partition {text!r} is not a comma-separated list of integers") from error


def _layer_count(model: Path) -> int:
    hf_config = json.loads((model / "config.json").read_text())
    if isinstance(hf_config.get("num_hidden_layers"), int):
        return hf_config["num_hidden_layers"]
    try:
        return len(layer_pattern_from_hf_config(hf_config))
    except (KeyError, ValueError) as error:
        raise ConfigError(f"cannot tell the layer count from {model}/config.json: {error}") from error


def verify_paths(plan: Plan) -> None:
    """Check what only the cluster can: the model, the overlay and the layer split exist and agree.

    Reads the model's ``config.json`` and stats the overlay directory; writes nothing. Raises ConfigError.
    """
    engine, container = plan.config["engine"], plan.config["container"]
    model = Path(engine["model"])
    if not (model / "config.json").is_file():
        raise ConfigError(f"engine.model has no config.json: {model}")
    if not Path(container["python_overlay"]).is_dir():
        raise ConfigError(f"container.python_overlay does not exist: {container['python_overlay']}")
    if engine["pp_layer_partition"] is not None:
        parts, layers = _partition(engine["pp_layer_partition"]), _layer_count(model)
        if sum(parts) != layers:
            raise ConfigError(f"engine.pp_layer_partition {parts} sums to {sum(parts)}, the model has {layers} layers")


def _vllm_args(config: dict[str, dict[str, Any]]) -> list[str]:
    engine = config["engine"]
    args = [
        engine["model"],
        "--served-model-name",
        Path(engine["model"]).name,
        "--dtype",
        engine["dtype"],
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        str(engine["tensor_parallel_size"]),
        "--pipeline-parallel-size",
        str(engine["pipeline_parallel_size"]),
        "--max-model-len",
        str(engine["max_model_len"]),
        "--max-num-seqs",
        str(engine["max_num_seqs"]),
        "--max-num-batched-tokens",
        str(engine["max_num_batched_tokens"]),
        "--gpu-memory-utilization",
        str(float(engine["gpu_memory_utilization"])),
        "--kernel-config",
        json.dumps(engine["kernel_config"], sort_keys=True),
        # Defaults only: a request may override each of them.
        "--override-generation-config",
        json.dumps(engine["override_generation_config"], sort_keys=True),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        engine["tool_call_parser"],
        "--reasoning-parser",
        engine["reasoning_parser"],
        "--safetensors-load-strategy",
        engine["safetensors_load_strategy"],
        # --distributed-timeout-seconds covers only the world process group; the CPU (gloo) groups have their own.
        "--distributed-timeout-seconds",
        str(engine["distributed_timeout_seconds"]),
        "--cpu-distributed-timeout-seconds",
        str(engine["distributed_timeout_seconds"]),
    ]
    if engine["expert_parallel"]:
        args.append("--enable-expert-parallel")
    if engine["ep_weight_filter"]:
        args.append("--enable-ep-weight-filter")
    if engine["enforce_eager"]:
        args.append("--enforce-eager")
    if engine["trust_remote_code"]:
        args.append("--trust-remote-code")
    if engine["compilation_config"] is not None:
        args += ["--compilation-config", json.dumps(engine["compilation_config"], sort_keys=True)]
    return args


def _read_name_to_string_mapping(what: str, mapping: Any) -> dict[str, str]:
    if not isinstance(mapping, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
        raise ConfigError(f"{what} must map names to strings")
    return mapping


def _node_env(config: dict[str, dict[str, Any]], fabric_file: Path) -> dict[str, str]:
    fabric = _read_name_to_string_mapping(
        f"the fabric env file {fabric_file}", yaml.safe_load(fabric_file.read_text())
    )
    variables = _read_name_to_string_mapping("env.engine_variables", config["env"]["engine_variables"])
    timeouts, engine = config["timeouts"], config["engine"]
    env = {
        **fabric,
        "NCCL_DEBUG": config["env"]["nccl_debug"],
        "NCCL_DEBUG_SUBSYS": config["env"]["nccl_debug_subsys"],
        **variables,
        "VLLM_ENGINE_READY_TIMEOUT_S": str(timeouts["vllm_engine_ready_s"]),
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": str(timeouts["vllm_execute_model_s"]),
        # vLLM posts a usage report to stats.vllm.ai every ten minutes and appends one to ~/.config/vllm/usage_stats.json.
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "HF_HUB_OFFLINE": "1",
    }
    if engine["pp_layer_partition"] is not None:
        env["VLLM_PP_LAYER_PARTITION"] = engine["pp_layer_partition"]
    if INTERFACE_VARIABLE not in env:
        raise ConfigError(f"the fabric env file {fabric_file} must set {INTERFACE_VARIABLE}, the engine's interface")
    return env


def load_plan(path: str | Path) -> Plan:
    """Read the YAML at ``path`` (with its ``base_config`` chain) and its fabric file, and validate them.

    The fabric file is named relative to ``path``'s directory. Reads files only; raises ConfigError on any problem
    with the values, FileNotFoundError for a missing file and ValueError for a ``base_config`` cycle.
    """
    path = Path(path)
    config = load_composed_yaml(path)
    _check_types(config)
    _check_positive(config)
    _check_layout(config)
    _check_memory_fraction(config)
    _check_ports(config)
    _check_sampling_defaults(config)
    _check_probe_variants(config)
    _check_run_identity(config)
    _check_time_budget(config)
    fabric_file = (path.parent / config["container"]["fabric_env_file"]).resolve()
    node_env = _node_env(config, fabric_file)
    return Plan(
        config=config,
        repo_dir=str(REPO_ROOT),
        served_model_name=Path(config["engine"]["model"]).name,
        interface=node_env[INTERFACE_VARIABLE],
        common_vllm_args=_vllm_args(config),
        node_env=node_env,
    )
