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

"""The shared key and type checks (scripts/mapping_keys.py) on mappings as ``yaml.safe_load`` reads them."""

from __future__ import annotations

import pytest
import yaml
from scripts.mapping_keys import require_keys, require_types


class ConfigRefused(ValueError):
    """A caller's own error type, which every refusal must be raised as."""


REQUIRED = frozenset({"watch", "record"})
OPTIONAL = frozenset({"hold"})


def _mapping(text: str):
    return yaml.safe_load(text)


def test_a_mapping_with_every_required_key_is_returned_as_it_is():
    mapping = _mapping("watch: w.yaml\nrecord: r.log\n")
    assert require_keys(mapping, "guard.yaml", REQUIRED, OPTIONAL, error=ConfigRefused) is mapping


def test_an_optional_key_may_be_present_or_absent():
    with_hold = _mapping("watch: w.yaml\nrecord: r.log\nhold: {from_iteration: 4}\n")
    assert require_keys(with_hold, "guard.yaml", REQUIRED, OPTIONAL, error=ConfigRefused)["hold"] == {
        "from_iteration": 4
    }
    assert "hold" not in require_keys(_mapping("watch: w\nrecord: r\n"), "g", REQUIRED, OPTIONAL, error=ConfigRefused)


def test_every_unknown_and_missing_key_is_named_at_once_with_the_keys_allowed():
    mapping = _mapping("watch: w.yaml\nwacth: typo\n7: a number\n")
    with pytest.raises(ConfigRefused) as refusal:
        require_keys(mapping, "guard.yaml", REQUIRED, OPTIONAL, error=ConfigRefused)
    assert str(refusal.value) == (
        "guard.yaml: expected the keys ['record', 'watch'] and optionally ['hold']; "
        "unknown keys ['7', 'wacth'], missing keys ['record']"
    )


def test_a_mapping_with_no_optional_keys_allowed_is_asked_for_exactly_its_required_ones():
    with pytest.raises(
        ConfigRefused, match=r"expected exactly the keys \['record', 'watch'\]; unknown keys \['hold'\]"
    ):
        require_keys(_mapping("watch: w\nrecord: r\nhold: {}\n"), "guard.yaml", REQUIRED, error=ConfigRefused)


def test_an_optional_key_is_not_required():
    with pytest.raises(ConfigRefused, match=r"missing keys \['record'\]"):
        require_keys(_mapping("watch: w\nhold: {}\n"), "g", REQUIRED, OPTIONAL, error=ConfigRefused)


@pytest.mark.parametrize("text, kind", [("- watch\n", "list"), ("watch\n", "str"), ("", "NoneType")])
def test_anything_but_a_mapping_is_refused(text, kind):
    with pytest.raises(ConfigRefused, match=f"^guard.yaml: expected a mapping, got {kind}$"):
        require_keys(_mapping(text), "guard.yaml", REQUIRED, OPTIONAL, error=ConfigRefused)


SPEC = {
    "target": str,
    "alphas": list,
    "tensors": {"max_relative_delta": (int, float), "copy_from_target": list},
    "compute": {"workers": int},
    "dry": bool,
}
GOOD = """
target: /models/release
alphas: [0.5, 1.0]
tensors: {max_relative_delta: 1, copy_from_target: []}
compute: {workers: 8}
dry: false
"""


def test_values_that_match_the_spec_are_returned_as_they_are():
    values = _mapping(GOOD)
    assert require_types(values, "config", SPEC, error=ConfigRefused) is values


def test_a_tuple_of_types_accepts_each_of_them():
    values = _mapping(GOOD)
    values["tensors"]["max_relative_delta"] = 0.25
    require_types(values, "config", SPEC, error=ConfigRefused)


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda v: v["compute"].update(workers="8"), r"^config.compute.workers: expected int, got str \('8'\)$"),
        (lambda v: v["compute"].update(workers=True), r"^config.compute.workers: expected int, got bool \(True\)$"),
        (
            lambda v: v["tensors"].update(max_relative_delta=None),
            r"^config.tensors.max_relative_delta: expected int or float, got NoneType \(None\)$",
        ),
        (lambda v: v.update(dry="no"), r"^config.dry: expected bool, got str \('no'\)$"),
        (lambda v: v.update(alphas=1.0), r"^config.alphas: expected list, got float \(1.0\)$"),
    ],
    ids=["str for int", "bool for int", "None for a number", "str for bool", "scalar for list"],
)
def test_a_value_of_another_type_is_refused_with_its_dotted_name(edit, message):
    values = _mapping(GOOD)
    edit(values)
    with pytest.raises(ConfigRefused, match=message):
        require_types(values, "config", SPEC, error=ConfigRefused)


def test_a_bool_passes_where_the_spec_names_bool():
    values = _mapping(GOOD)
    values["dry"] = True
    require_types(values, "config", SPEC, error=ConfigRefused)


@pytest.mark.parametrize(
    "edit, message",
    [
        (
            lambda v: v.update(epochs=5),
            r"^config: expected exactly the keys .*; unknown keys \['epochs'\], missing keys \[\]",
        ),
        (lambda v: v["tensors"].pop("copy_from_target"), r"^config.tensors: expected exactly the keys .*missing keys"),
        (lambda v: v.update(compute=[8]), r"^config.compute: expected a mapping, got list$"),
    ],
    ids=["unknown top-level key", "missing nested key", "nested value not a mapping"],
)
def test_every_key_of_a_nested_spec_is_required_and_no_other_allowed(edit, message):
    values = _mapping(GOOD)
    edit(values)
    with pytest.raises(ConfigRefused, match=message):
        require_types(values, "config", SPEC, error=ConfigRefused)
