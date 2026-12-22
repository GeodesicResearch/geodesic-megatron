# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The key check the repo's tools apply to each mapping they read from a hand-written YAML file: a gate spec, a probe
spec, a bucket or publishing manifest, a tokenizer config.

A tool that reads a mapping only by the keys it knows would ignore any other key, so a misspelt threshold or pin would
silently not be applied, and a missing key would surface as a bare KeyError far from the file that lacks it.
``require_keys`` refuses both, naming where the mapping sits, its unknown keys and its missing ones, and raises the
caller's own error type, so each tool reports the fault as it reports any other in its input. ``require_types``
adds the type of each value, for a config whose every key is required and typed.

Standard library only, and no syntax newer than Python 3.6: the telemetry gates and the bucket mirror import it under
a host Python without the repo's dependencies.
"""

from typing import AbstractSet, Any, Dict, Mapping, Type


def require_keys(
    mapping: Any,
    where: str,
    required: AbstractSet[str],
    optional: AbstractSet[str] = frozenset(),
    *,
    error: Type[Exception] = ValueError,
) -> Dict[str, Any]:
    """``mapping``, which must be a mapping holding every key of ``required`` and no key outside ``required`` and
    ``optional``. Otherwise raises ``error`` with a message that opens with ``where`` and names the unknown and the
    missing keys."""
    if not isinstance(mapping, dict):
        raise error(f"{where}: expected a mapping, got {type(mapping).__name__}")
    # str(): YAML reads a key such as 1 or true as a number or a bool, which cannot be sorted among strings.
    unknown = sorted(str(key) for key in set(mapping) - set(required) - set(optional))
    missing = sorted(set(required) - set(mapping))
    if unknown or missing:
        expected = (
            f"the keys {sorted(required)} and optionally {sorted(optional)}"
            if optional
            else f"exactly the keys {sorted(required)}"
        )
        raise error(f"{where}: expected {expected}; unknown keys {unknown}, missing keys {missing}")
    return mapping


def require_types(
    mapping: Any, where: str, spec: Mapping[str, Any], *, error: Type[Exception] = ValueError
) -> Dict[str, Any]:
    """``mapping``, which must hold exactly the keys of ``spec``, each value of its type; otherwise raises ``error``.

    A ``spec`` value is a type, a tuple of types, or a nested spec (a dict) that the value must satisfy in turn, named
    ``<where>.<key>``. A bool is an int to ``isinstance``, so it passes only where the spec names ``bool``."""
    checked = require_keys(mapping, where, frozenset(spec), error=error)
    for key, expected in spec.items():
        value = checked[key]
        if isinstance(expected, dict):
            require_types(value, f"{where}.{key}", expected, error=error)
            continue
        allowed = expected if isinstance(expected, tuple) else (expected,)
        if not isinstance(value, allowed) or (isinstance(value, bool) and bool not in allowed):
            names = " or ".join(kind.__name__ for kind in allowed)
            raise error(f"{where}.{key}: expected {names}, got {type(value).__name__} ({value!r})")
    return checked
