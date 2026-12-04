# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""A training config's corpus blend, ``dataset.data_path``, read as (weight, prefix) pairs.

Megatron takes the blend as a flat ``[weight, prefix, weight, prefix, ...]`` list. The archive's corpus units, the
model cards' data mix and the whole-stage corpus verify read it through ``blend_pairs``, so none of them can read a
broken list as a shorter blend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def blend_pairs(data_path: Any, where: str | Path, *, error: type[Exception] = ValueError) -> list[tuple[float, Path]]:
    """``dataset.data_path`` as (weight, prefix) pairs.

    Every weight must parse as a number and every prefix must be an absolute path, and the list must pair up. Anything
    else is refused rather than read as a shorter blend: ``error`` is raised with a message that opens with ``where``.
    """
    if not isinstance(data_path, list) or not data_path:
        raise error(f"{where}: dataset.data_path must be the flat weight/prefix list, got {type(data_path)}")
    if len(data_path) % 2:
        raise error(f"{where}: dataset.data_path has {len(data_path)} entries; weights and prefixes must pair up")
    pairs = []
    for weight, prefix in zip(data_path[::2], data_path[1::2]):
        try:
            value = float(weight)
        except (TypeError, ValueError):
            raise error(f"{where}: dataset.data_path weight {weight!r} is not a number") from None
        if not isinstance(prefix, str) or not prefix.startswith("/"):
            raise error(f"{where}: dataset.data_path prefix {prefix!r} is not an absolute path")
        pairs.append((value, Path(prefix)))
    return pairs
