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

"""A serve configuration must be complete, consistent and honest before a job waits in the queue for it.

`scripts/serve/serve_config.py` turns one YAML file into the command and environment of a multi-node vLLM engine.
These tests pin what makes a configuration refuse to start: a missing or unknown key, a layout that does not fit
the nodes, a sampling default that would cap every request, timeouts that cannot fit in the walltime, and paths the
cluster does not have. The shipped configurations are read as they are; the others are built in `tmp_path`.
"""

from __future__ import annotations

import importlib
import json

import pytest
import yaml

from tests.unit_tests.serve_fixtures import SERVE_CONFIGS, ULTRA_4NODE, write_serve_config


serve_config = importlib.import_module("serve_config")

# base.yaml is only ever named by another file and fabric_env.yaml is an environment, so neither is submitted.
NOT_SUBMITTED = {"base.yaml", "fabric_env.yaml"}
SHIPPED = sorted(path for path in SERVE_CONFIGS.glob("*.yaml") if path.name not in NOT_SUBMITTED)


def refused(tmp_path, mutate, match: str):
    path = write_serve_config(tmp_path, ULTRA_4NODE, mutate=mutate)
    with pytest.raises(serve_config.ConfigError, match=match):
        serve_config.load_plan(path)


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.name)
def test_every_shipped_configuration_loads_and_asks_for_the_agreed_engine(path):
    plan = serve_config.load_plan(path)
    engine = plan.config["engine"]
    args = plan.common_vllm_args
    assert plan.served_model_name == engine["model"].rsplit("/", 1)[1]
    assert plan.nodes * serve_config.GPUS_PER_NODE == engine["tensor_parallel_size"] * engine["pipeline_parallel_size"]
    # The parser pair evals serves its Nemotron policies with, a keyless server, and no output cap.
    assert args[args.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert args[args.index("--reasoning-parser") + 1] == "nemotron_v3"
    assert "--enable-auto-tool-choice" in args
    assert "--api-key" not in args
    assert "max_new_tokens" not in args[args.index("--override-generation-config") + 1]
    assert plan.node_env["VLLM_NO_USAGE_STATS"] == "1"
    assert plan.node_env["NCCL_NET"] == "AWS Libfabric"


def test_the_checkout_is_derived_not_configured():
    plan = serve_config.load_plan(SHIPPED[0])
    assert plan.repo_dir == str(serve_config.REPO_ROOT)
    assert (serve_config.REPO_ROOT / "pipeline_env_exec.sh").is_file()


def test_the_pp8_configuration_pins_a_layer_split_that_sums_to_the_models_layers():
    plan = serve_config.load_plan(SERVE_CONFIGS / "ultra_8node.yaml")
    parts = [int(p) for p in plan.config["engine"]["pp_layer_partition"].split(",")]
    assert len(parts) == 8 and sum(parts) == 108
    assert plan.node_env["VLLM_PP_LAYER_PARTITION"] == plan.config["engine"]["pp_layer_partition"]


def test_a_plain_layout_sets_no_layer_partition(tmp_path):
    assert "VLLM_PP_LAYER_PARTITION" not in serve_config.load_plan(write_serve_config(tmp_path, ULTRA_4NODE)).node_env


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c["engine"].pop("port"), "missing keys"),
        (lambda c: c["engine"].update(surprise=1), "unknown keys"),
        (lambda c: c.update(extra={}), "unknown"),
        (lambda c: c.pop("smoke"), "missing"),
        (lambda c: c["engine"].update(port=True), "got a bool"),
        (lambda c: c["engine"].update(port="30000"), "expected"),
        (lambda c: c["engine"].update(enforce_eager="yes"), "expected"),
    ],
)
def test_a_missing_unknown_or_mistyped_key_is_refused(tmp_path, mutate, match):
    refused(tmp_path, mutate, match)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c["slurm"].update(nodes=3), "GPUs"),
        (lambda c: c["engine"].update(tensor_parallel_size=8, pipeline_parallel_size=2), "must divide"),
        (lambda c: c["engine"].update(tensor_parallel_size=3), "must divide"),
        (lambda c: c["engine"].update(ep_weight_filter=True, expert_parallel=False), "needs engine.expert_parallel"),
        (lambda c: c["engine"].update(gpu_memory_utilization=1.5), r"in \(0, 1\]"),
        (lambda c: c["engine"].update(gpu_memory_utilization=0), r"in \(0, 1\]"),
        (lambda c: c["engine"].update(port=80), "1024..65535"),
        (lambda c: c["engine"].update(master_port=30000), "must differ"),
        (lambda c: c["engine"].update(max_model_len=0), "must be positive"),
        (lambda c: c["timeouts"].update(stop_grace_s=0), "must be positive"),
        (lambda c: c["engine"].update(pp_layer_partition="27,27,27"), "4 positive entries"),
        (lambda c: c["engine"].update(pp_layer_partition="a,b,c,d"), "comma-separated list of integers"),
        (lambda c: c["engine"].update(pp_layer_partition="27,27,27,0"), "positive entries"),
    ],
)
def test_a_layout_that_does_not_fit_the_nodes_is_refused(tmp_path, mutate, match):
    refused(tmp_path, mutate, match)


def test_an_integer_memory_fraction_is_accepted_and_reaches_vllm_as_a_float(tmp_path):
    plan = serve_config.load_plan(
        write_serve_config(tmp_path, ULTRA_4NODE, mutate=lambda c: c["engine"].update(gpu_memory_utilization=1))
    )
    assert plan.config["engine"]["gpu_memory_utilization"] == 1  # validation does not rewrite the configuration
    assert plan.common_vllm_args[plan.common_vllm_args.index("--gpu-memory-utilization") + 1] == "1.0"


def test_a_max_new_tokens_default_is_refused_because_it_caps_every_request(tmp_path):
    refused(
        tmp_path,
        lambda c: c["engine"].update(override_generation_config={"temperature": 0.6, "max_new_tokens": 16384}),
        "max_new_tokens",
    )


def test_only_sampling_defaults_may_be_overridden(tmp_path):
    values = {"temperature": 0.6, "top_p": 0.95, "top_k": 40, "min_p": 0.0, "repetition_penalty": 1.0}
    plan = serve_config.load_plan(
        write_serve_config(
            tmp_path, ULTRA_4NODE, mutate=lambda c: c["engine"].update(override_generation_config=values)
        )
    )
    args = plan.common_vllm_args
    assert json.loads(args[args.index("--override-generation-config") + 1]) == values
    refused(tmp_path / "again", lambda c: c["engine"].update(override_generation_config={"seed": 1}), "not allowed")


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c["run"].update(name="ultra 4node"), "may only hold"),
        (lambda c: c["run"].update(name="a;b"), "may only hold"),
        (lambda c: c["run"].update(log_dir="logs"), "absolute"),
        (lambda c: c["run"].update(endpoint_file="endpoint.json"), "absolute"),
        (lambda c: c["run"].update(coherence_url_file="relative.endpoint"), "absolute path or null"),
        (lambda c: c["engine"].update(model="models/NVIDIA"), "absolute path without a trailing slash"),
        (lambda c: c["engine"].update(model="/models/NVIDIA/"), "trailing slash"),
    ],
)
def test_names_and_paths_are_checked(tmp_path, mutate, match):
    refused(tmp_path, mutate, match)


def test_the_coherence_file_may_be_left_out(tmp_path):
    plan = serve_config.load_plan(
        write_serve_config(tmp_path, ULTRA_4NODE, mutate=lambda c: c["run"].update(coherence_url_file=None))
    )
    assert plan.config["run"]["coherence_url_file"] is None


@pytest.mark.parametrize(
    ("text", "seconds"), [("00:10:00", 600), ("03:00:00", 10800), ("1-02:03:04", 93784), ("0-00:00:01", 1)]
)
def test_walltime_parses_slurm_notation(text, seconds):
    assert serve_config.walltime_seconds(text) == seconds


@pytest.mark.parametrize("text", ["3:00", "03:00", "3 hours", "03:00:00:00", ""])
def test_a_walltime_that_is_not_slurm_notation_is_refused(text):
    with pytest.raises(serve_config.ConfigError, match="not"):
        serve_config.walltime_seconds(text)


def test_timeouts_must_fit_in_the_walltime_and_in_vllms_own_limit(tmp_path):
    refused(tmp_path / "a", lambda c: c["slurm"].update(time="00:10:00"), "shorter than")
    refused(tmp_path / "b", lambda c: c["timeouts"].update(ready_s=9000, vllm_engine_ready_s=7200), "must not exceed")
    # exactly the needed time is enough: ready_s + two probe timeouts + the setup margin
    needed = 6000 + 2 * 1200 + serve_config.SETUP_MARGIN_S
    hours, rest = divmod(needed, 3600)
    ok = write_serve_config(
        tmp_path / "c",
        ULTRA_4NODE,
        mutate=lambda c: c["slurm"].update(time=f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"),
    )
    assert serve_config.load_plan(ok).nodes == 4


def test_the_node_environment_carries_the_fabric_and_the_overlay_workarounds(tmp_path):
    env = serve_config.load_plan(write_serve_config(tmp_path, ULTRA_4NODE)).node_env
    assert env["FI_PROVIDER"] == "cxi" and env["NCCL_SOCKET_IFNAME"] == "hsn" and env["GLOO_SOCKET_IFNAME"] == "hsn0"
    assert env["FLASHINFER_DISABLE_VERSION_CHECK"] == "1" and env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert env["VLLM_NO_USAGE_STATS"] == "1" and env["DO_NOT_TRACK"] == "1"
    assert env["VLLM_ENGINE_READY_TIMEOUT_S"] == "7200" and env["HF_HUB_OFFLINE"] == "1"
    # training-only tuning must not leak into a serving engine
    assert not {"NCCL_ALGO", "NCCL_PROTO", "TORCH_NCCL_BLOCKING_WAIT"} & set(env)


def test_a_fabric_value_that_is_not_a_string_is_refused(tmp_path):
    path = write_serve_config(tmp_path, ULTRA_4NODE)
    (tmp_path / "fabric_env.yaml").write_text(yaml.safe_dump({"NCCL_CROSS_NIC": 1}))
    with pytest.raises(serve_config.ConfigError, match="map names to strings"):
        serve_config.load_plan(path)


def test_the_fabric_file_is_found_relative_to_the_configuration_and_names_the_interface(tmp_path):
    path = write_serve_config(
        tmp_path, ULTRA_4NODE, mutate=lambda c: c["container"].update(fabric_env_file="sub/fabric.yaml")
    )
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "fabric.yaml").write_text(yaml.safe_dump({"FI_PROVIDER": "cxi", "GLOO_SOCKET_IFNAME": "hsn1"}))
    plan = serve_config.load_plan(path)
    assert plan.node_env["FI_PROVIDER"] == "cxi" and plan.interface == "hsn1"


def test_a_fabric_file_that_does_not_name_the_interface_is_refused(tmp_path):
    path = write_serve_config(tmp_path, ULTRA_4NODE)
    (tmp_path / "fabric_env.yaml").write_text(yaml.safe_dump({"FI_PROVIDER": "cxi"}))
    with pytest.raises(serve_config.ConfigError, match="must set GLOO_SOCKET_IFNAME"):
        serve_config.load_plan(path)


def test_the_engine_variables_come_from_the_configuration(tmp_path):
    plan = serve_config.load_plan(
        write_serve_config(
            tmp_path, ULTRA_4NODE, mutate=lambda c: c["env"].update(engine_variables={"SOME_ENGINE_SWITCH": "7"})
        )
    )
    assert plan.node_env["SOME_ENGINE_SWITCH"] == "7"
    assert "FLASHINFER_DISABLE_VERSION_CHECK" not in plan.node_env  # nothing is added behind the file's back


def test_an_engine_variable_that_is_not_a_string_is_refused(tmp_path):
    refused(tmp_path, lambda c: c["env"].update(engine_variables={"SWITCH": 1}), "env.engine_variables must map names")


@pytest.mark.parametrize(
    ("variants", "match"),
    [
        ([], "at least one variant"),
        ([{"name": "a"}], "mapping of name and chat_template_kwargs"),
        ([{"name": 1, "chat_template_kwargs": {}}], "name must be a string"),
        ([{"name": "a", "chat_template_kwargs": "x"}], "chat_template_kwargs a mapping"),
        ([{"name": "a", "chat_template_kwargs": {}}, {"name": "a", "chat_template_kwargs": {}}], "must be distinct"),
    ],
)
def test_the_tool_call_variants_are_checked(tmp_path, variants, match):
    refused(tmp_path, lambda c: c["smoke"].update(tool_call_variants=variants), match)


def test_an_engine_file_inherits_what_it_does_not_state_from_the_file_it_names():
    four = serve_config.load_plan(SERVE_CONFIGS / "ultra_4node.yaml").config
    eight = serve_config.load_plan(SERVE_CONFIGS / "ultra_8node.yaml").config
    assert eight["run"]["endpoint_file"] == four["run"]["endpoint_file"]  # the consumer reads one path
    assert eight["run"]["stop_file"] == four["run"]["stop_file"]
    assert eight["engine"]["model"] == four["engine"]["model"] and eight["container"] == four["container"]
    assert (eight["slurm"]["nodes"], eight["engine"]["pipeline_parallel_size"]) == (8, 8)
    assert eight["run"]["name"] != four["run"]["name"]


def test_the_shared_settings_file_is_not_a_complete_configuration():
    with pytest.raises(serve_config.ConfigError, match="missing"):
        serve_config.load_plan(SERVE_CONFIGS / "base.yaml")


def test_the_cluster_paths_are_verified_separately_from_the_values(tmp_path):
    plan = serve_config.load_plan(write_serve_config(tmp_path, ULTRA_4NODE))
    serve_config.verify_paths(plan)
    (tmp_path / "models" / "FAKE-MODEL" / "config.json").unlink()
    with pytest.raises(serve_config.ConfigError, match="no config.json"):
        serve_config.verify_paths(plan)


def test_a_missing_overlay_is_refused(tmp_path):
    plan = serve_config.load_plan(write_serve_config(tmp_path, ULTRA_4NODE))
    (tmp_path / "overlay").rmdir()
    with pytest.raises(serve_config.ConfigError, match="python_overlay does not exist"):
        serve_config.verify_paths(plan)


@pytest.mark.parametrize(
    ("hf_config", "partition", "ok"),
    [
        ({"num_hidden_layers": 108}, "27,27,27,27", True),
        ({"num_hidden_layers": 108}, "27,27,27,28", False),
        ({"layers_block_type": ["mamba"] * 108}, "27,27,27,27", True),
        ({"hybrid_override_pattern": "ME" * 54}, "28,27,27,26", True),
        ({"hybrid_override_pattern": "ME|" * 54}, "28,27,27,26", True),  # the | separators carry no layer
        ({"hidden_size": 8}, "27,27,27,27", None),
    ],
)
def test_the_layer_split_must_sum_to_the_models_layer_count(tmp_path, hf_config, partition, ok):
    plan = serve_config.load_plan(
        write_serve_config(tmp_path, ULTRA_4NODE, mutate=lambda c: c["engine"].update(pp_layer_partition=partition))
    )
    (tmp_path / "models" / "FAKE-MODEL" / "config.json").write_text(json.dumps(hf_config))
    if ok:
        serve_config.verify_paths(plan)
    else:
        with pytest.raises(serve_config.ConfigError, match="cannot tell the layer count" if ok is None else "sums to"):
            serve_config.verify_paths(plan)


def test_optional_engine_flags_follow_their_switches(tmp_path):
    def off(c):
        c["engine"].update(expert_parallel=False, ep_weight_filter=False, enforce_eager=False, trust_remote_code=False)

    args = serve_config.load_plan(write_serve_config(tmp_path / "off", ULTRA_4NODE, mutate=off)).common_vllm_args
    for flag in (
        "--enable-expert-parallel",
        "--enable-ep-weight-filter",
        "--enforce-eager",
        "--trust-remote-code",
        "--compilation-config",
    ):
        assert flag not in args
    on = serve_config.load_plan(
        write_serve_config(
            tmp_path / "on",
            ULTRA_4NODE,
            mutate=lambda c: c["engine"].update(compilation_config={"pass_config": {"fuse_allreduce_rms": False}}),
        )
    ).common_vllm_args
    for flag in ("--enable-expert-parallel", "--enable-ep-weight-filter", "--enforce-eager", "--trust-remote-code"):
        assert flag in on
    assert json.loads(on[on.index("--compilation-config") + 1]) == {"pass_config": {"fuse_allreduce_rms": False}}


def test_both_distributed_timeouts_are_set(tmp_path):
    args = serve_config.load_plan(write_serve_config(tmp_path, ULTRA_4NODE)).common_vllm_args
    assert (
        args[args.index("--distributed-timeout-seconds") + 1]
        == args[args.index("--cpu-distributed-timeout-seconds") + 1]
    )
