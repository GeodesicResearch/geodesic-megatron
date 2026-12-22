# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""The token-id checks the repo's tools apply to hand-written ids, and the reader of a file of token ids.

``require_token_id`` accepts one non-negative integer (a YAML ``true`` is a bool, not an id), and
``require_token_id_list`` a list of distinct ones, empty or not as the caller says. Each raises the caller's own error
type with a message that opens with where the value sits, so each tool reports the fault as it reports any other in
its input. ``read_token_id_file`` reads the file of ids, one per line, that ``extract_base_zero_emb_ids.py`` writes
and the screening tools (``filter_zero_emb_docs.py``, ``scan_token_ids.py``) take, so that they read it alike.

Standard library only, and no syntax newer than Python 3.6, as ``mapping_keys``, so a tool can import it under a
host Python without the repo's dependencies. The training code checks its own token-masking ids
with the same rule in ``megatron.bridge.training.token_masking.config.validate_token_ids``, which stays in ``src/``:
importing that package imports torch, it raises the token-masking error, and ``src/`` imports nothing from
``scripts/``.
"""

from pathlib import Path
from typing import Any, FrozenSet, Tuple, Type


def require_token_id(value: Any, where: str, *, error: Type[Exception] = ValueError) -> int:
    """``value``, which must be a non-negative integer and not a bool; otherwise raises ``error``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise error("{} must be a token id (an integer >= 0), not {!r}".format(where, value))
    return value


def require_token_id_list(
    value: Any, where: str, *, allow_empty: bool, error: Type[Exception] = ValueError
) -> Tuple[int, ...]:
    """``value``, which must be a list of distinct token ids (``require_token_id``), as a tuple; an empty list only
    when ``allow_empty``. Otherwise raises ``error``."""
    if not isinstance(value, list) or (not value and not allow_empty):
        raise error(
            "{} must be a {}list of token ids, not {!r}".format(where, "" if allow_empty else "non-empty ", value)
        )
    ids = tuple(require_token_id(item, "{}[{}]".format(where, index), error=error) for index, item in enumerate(value))
    if len(set(ids)) != len(ids):
        raise error("{} repeats a token id: {}".format(where, list(ids)))
    return ids


def read_token_id_file(path: Path) -> FrozenSet[int]:
    """The token ids in the file ``path``: one integer per line, blank lines ignored.

    Raises ValueError, naming the file and the line, for a line that is not a non-negative integer, and for a file
    that holds no id, which would screen nothing.
    """
    ids = set()
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = int(line)
        except ValueError:
            value = line.strip()  # not an integer: require_token_id refuses it, naming the line
        ids.add(require_token_id(value, "{}:{}".format(path, number)))
    if not ids:
        raise ValueError("{}: no token ids".format(path))
    return frozenset(ids)
