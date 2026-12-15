# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Which saves of a Megatron checkpoint directory are complete: its tracker and its ``iter_*`` directories.

The stage guard (``scripts/training/stage_guard.py``) reads saves through this module under the host Python 3.6, so
it keeps to the standard library and to Python 3.6. ``pipeline.checkpoints`` carries the rest of the directory's
layout.

Catalogue:
    LATEST_FILE: the tracker training writes after every rank finishes a save, naming its iteration.
    ITER_DIR: the name of an iteration's save directory, ``iter_`` and seven digits.
    CheckpointDirectoryMissing: a checkpoint directory is not on disk.
    iteration_number: the iteration an ``iter_XXXXXXX`` directory holds.
    saved_iteration: the iteration a directory's tracker names.
    completed_iterations: the iteration directories whose save has finished.
"""

import logging
import re
from pathlib import Path
from typing import List, Optional


logger = logging.getLogger(__name__)

LATEST_FILE = "latest_checkpointed_iteration.txt"
ITER_DIR = re.compile(r"^iter_(\d{7})$")


class CheckpointDirectoryMissing(FileNotFoundError):
    """A checkpoint directory is not on disk (or was removed while it was read)."""


def iteration_number(iter_dir: Path) -> int:
    """The iteration an ``iter_XXXXXXX`` directory holds."""
    match = ITER_DIR.match(iter_dir.name)
    if match is None:
        raise ValueError("{} is not an iter_XXXXXXX directory".format(iter_dir))
    return int(match.group(1))


def saved_iteration(save_dir: Path) -> Optional[int]:
    """The iteration a save directory's tracker names, or None when it holds no tracker."""
    tracker = save_dir / LATEST_FILE
    if not tracker.is_file():
        return None
    return int(tracker.read_text().strip())


def completed_iterations(checkpoint_dir: Path) -> List[Path]:
    """The ``iter_*`` directories whose save has finished, oldest first.

    A directory above the tracker's value is a save in progress, or one that died mid-write, and the function omits
    it. A directory with no tracker has no complete save yet, so the function logs that state and returns an empty
    list. A checkpoint directory that is missing, or that is removed while the function reads it, raises
    ``CheckpointDirectoryMissing``.
    """
    try:
        recorded = (checkpoint_dir / LATEST_FILE).read_text()
    except (FileNotFoundError, NotADirectoryError):
        recorded = None
    try:
        children = list(checkpoint_dir.iterdir())
    except (FileNotFoundError, NotADirectoryError) as error:
        raise CheckpointDirectoryMissing("checkpoint directory does not exist: {}".format(checkpoint_dir)) from error
    if recorded is None:
        logger.info("%s: no %s yet, so no completed checkpoint to archive", checkpoint_dir, LATEST_FILE)
        return []
    latest = int(recorded.strip())
    found = []
    for child in children:
        match = ITER_DIR.match(child.name)
        if match and child.is_dir():
            found.append((int(match.group(1)), child))
    return [path for iteration, path in sorted(found) if iteration <= latest]
