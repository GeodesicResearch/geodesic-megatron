"""Parameter groups selected by regular expressions on parameter names, shared by the gradient telemetry.

A spec names an ordered list of groups, each a mapping with at least ``name`` and ``pattern``. A parameter joins the
first group whose pattern occurs in its name.

Public names:
- ``ParamGroup``: one group, its name and compiled pattern
- ``parse_param_groups``: check a spec's group list and compile it
- ``group_index_of``: the group a parameter joins
- ``required_group_index``: the group a parameter joins, for a group list that must hold every parameter
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ParamGroup:
    """One parameter group: its name and the pattern that selects its parameters."""

    name: str
    pattern: re.Pattern


def parse_param_groups(entries: list, source: str, keys: frozenset[str]) -> list[tuple[ParamGroup, dict]]:
    """Check that ``entries`` is a non-empty list of mappings that hold exactly ``keys`` (``name`` and ``pattern``
    among them), and return each group with its mapping, so that a caller reads its own further keys. ``source`` names
    the spec in the errors."""
    if not {"name", "pattern"} <= keys:
        raise ValueError(f"the keys of a group must include name and pattern, not only {sorted(keys)}")
    groups = []
    for entry in entries or []:
        if not isinstance(entry, dict) or set(entry) != keys:
            raise ValueError(f"each group of {source} must hold exactly the keys {sorted(keys)}: {entry}")
        groups.append((ParamGroup(str(entry["name"]), re.compile(entry["pattern"])), entry))
    if not groups:
        raise ValueError(f"{source} names no group")
    return groups


def group_index_of(name: str, groups: tuple[ParamGroup, ...]) -> int | None:
    """Index of the first group whose pattern occurs in the parameter name, or None if none does."""
    for index, group in enumerate(groups):
        if group.pattern.search(name):
            return index
    return None


def required_group_index(name: str, groups: tuple[ParamGroup, ...], source: str) -> int:
    """Index of the first group whose pattern occurs in the parameter name. Raises when none does, for a group list
    that must hold every parameter; ``source`` names the spec."""
    index = group_index_of(name, groups)
    if index is None:
        raise ValueError(f"{name} is in no group of {source}; end the groups with a catch-all")
    return index
