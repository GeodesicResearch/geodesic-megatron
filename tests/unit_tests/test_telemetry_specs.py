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

"""Tests of the spec and result files that the telemetry callbacks share (scripts/telemetry/telemetry_specs.py)."""

import json

import pytest
import yaml
from scripts.telemetry.grad_accumulation_probe import load_probe_spec
from scripts.telemetry.telemetry_specs import read_spec, spec_from_env, spec_record, write_iteration_json, write_json


PROBE_SPEC = {
    "output_dir": "/some/where",
    "iterations": [3, 1],
    "read_counts": [4],
    "max_bytes_per_rank": 1000,
    "groups": [{"name": "norm", "pattern": r"\.norm\.", "elements": 8}],
}


def test_a_spec_comes_from_the_environment_only_when_the_variable_names_one(monkeypatch):
    seen = []
    monkeypatch.delenv("TELEMETRY_TEST_SPEC", raising=False)
    assert spec_from_env("TELEMETRY_TEST_SPEC", seen.append) is None
    monkeypatch.setenv("TELEMETRY_TEST_SPEC", "   ")
    assert spec_from_env("TELEMETRY_TEST_SPEC", seen.append) is None
    monkeypatch.setenv("TELEMETRY_TEST_SPEC", " /a/spec.yaml ")
    spec_from_env("TELEMETRY_TEST_SPEC", seen.append)
    assert seen == ["/a/spec.yaml"]


def test_a_spec_file_must_be_a_mapping_with_exactly_the_keys(tmp_path):
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump({"a": 1, "b": 2}))
    assert read_spec(path, {"a", "b"}, "test") == {"a": 1, "b": 2}
    with pytest.raises(ValueError, match=r"test spec .*spec\.yaml.*unknown keys \['b'\]"):
        read_spec(path, {"a"}, "test")
    path.write_text(yaml.safe_dump([1, 2]))
    with pytest.raises(ValueError, match="expected a mapping"):
        read_spec(path, {"a"}, "test")


def test_a_spec_is_recorded_field_by_field_with_its_groups(tmp_path):
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(PROBE_SPEC))
    assert spec_record(load_probe_spec(path)) == {
        "path": str(path.resolve()),
        "output_dir": "/some/where",
        "iterations": [1, 3],
        "read_counts": [4],
        "max_bytes_per_rank": 1000,
        "groups": [{"name": "norm", "pattern": r"\.norm\.", "elements": 8}],
    }


def test_rank_zero_alone_writes_an_iteration_result(tmp_path):
    out = tmp_path / "results"
    path = write_iteration_json(out, "run3", 7, {"value": 1}, rank=1)
    assert path == out / "run3_iter7.json"
    assert not out.exists()
    assert write_iteration_json(out, "run3", 7, {"value": 1}, rank=0) == path
    assert json.loads(path.read_text()) == {"value": 1}


def test_a_mapping_is_written_as_json_in_a_new_folder(tmp_path):
    path = tmp_path / "new" / "folder" / "data.json"
    write_json(path, {"a": [1, 2]})
    assert json.loads(path.read_text()) == {"a": [1, 2]}
