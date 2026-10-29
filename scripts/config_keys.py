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

"""The key and type checks the campaign's tools apply to the mappings their YAML configs and manifests hold.

A YAML document reads as plain dicts, lists and scalars, so a misspelled key would otherwise read as a missing optional
one and a key left out would surface later as a ``KeyError`` far from the file. These checks refuse such a mapping
when it is read, naming every unknown and every missing key at once, and raise the exception class the caller passes,
so each tool keeps its own error type.

- ``check_keys``: a mapping holding its required keys, any optional ones and no others.
- ``check_types``: a mapping matching a key-and-type spec, nested specs included.

``where`` names the mapping in every message (a file path, ``config.tensors``). The module keeps to the standard
library and to Python 3.6: the stage guard (``scripts/training/stage_guard.py``) imports it under the host's Python
3.6.
"""

from typing import AbstractSet, Any, Dict, Mapping, Type


def check_keys(
    mapping: Any, required: AbstractSet[str], optional: AbstractSet[str], error: Type[Exception], where: str
) -> Dict[str, Any]:
    """``mapping``, refused with ``error`` unless it is a dict holding every key of ``required``, any of
    ``optional`` and no other key."""
    if not isinstance(mapping, dict):
        raise error(f"{where}: expected a mapping, got {type(mapping).__name__}")
    unknown = sorted(set(mapping) - set(required) - set(optional), key=str)
    missing = sorted(set(required) - set(mapping))
    if unknown or missing:
        raise error(
            f"{where}: unknown keys {unknown}, missing keys {missing} (required {sorted(required)}, optional "
            f"{sorted(optional)})"
        )
    return mapping


def check_types(values: Any, spec: Mapping[str, Any], error: Type[Exception], where: str) -> Dict[str, Any]:
    """``values``, refused with ``error`` unless it holds exactly the keys of ``spec``, each value of its type.

    A ``spec`` value is a type, a tuple of types, or a nested spec (a dict), which the value must satisfy in turn,
    named ``<where>.<key>``. A bool is an int to ``isinstance``, so it passes only where the spec names ``bool``.
    """
    mapping = check_keys(values, frozenset(spec), frozenset(), error, where)
    for key, expected in spec.items():
        value = mapping[key]
        if isinstance(expected, dict):
            check_types(value, expected, error, f"{where}.{key}")
            continue
        allowed = expected if isinstance(expected, tuple) else (expected,)
        if not isinstance(value, allowed) or (isinstance(value, bool) and bool not in allowed):
            names = " or ".join(kind.__name__ for kind in allowed)
            raise error(f"{where}.{key}: expected {names}, got {type(value).__name__} ({value!r})")
    return mapping
