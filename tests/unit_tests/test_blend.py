# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""scripts/data/blend.py: a training config's ``dataset.data_path`` read as (weight, prefix) pairs, and every malformed
blend refused with the caller's error rather than read as a shorter one."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.data.blend import blend_pairs


class BlendRefused(Exception):
    """A caller's own error type."""


def test_the_flat_list_is_read_as_pairs():
    pairs = blend_pairs(["0.75", "/data/a/doc", 0.25, "/data/b/doc"], "c.yaml")
    assert pairs == [(0.75, Path("/data/a/doc")), (0.25, Path("/data/b/doc"))]


@pytest.mark.parametrize(
    "data_path, message",
    [
        (["0.75", "/data/a/doc", "0.25"], "must pair up"),
        (["heavy", "/data/a/doc"], "is not a number"),
        (["1.0", "data/a/doc"], "is not an absolute path"),
        ([], "flat weight/prefix list"),
        ("0.5 /data/a/doc", "flat weight/prefix list"),
    ],
)
def test_a_malformed_blend_is_refused_with_the_callers_error(data_path, message):
    with pytest.raises(BlendRefused, match=f"^c.yaml: .*{message}"):
        blend_pairs(data_path, "c.yaml", error=BlendRefused)


def test_the_default_error_is_a_value_error():
    with pytest.raises(ValueError, match="must pair up"):
        blend_pairs(["0.75", "/data/a/doc", "0.25"], "c.yaml")
