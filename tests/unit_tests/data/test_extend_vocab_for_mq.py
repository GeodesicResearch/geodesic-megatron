# Copyright (c) 2026, Geodesic Research.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Unit tests for scripts/data/extend_vocab_for_mq.py: its tokenizer-file classification, and the index it writes
for the extended checkpoint, from a run of its ``main`` on a tiny real checkpoint with the full 131,072-row vocab.

The script's shard writer (the size-against-header check and the atomic replace) and its index writer live in
scripts/checkpoint/safetensors_shards.py, shared with the task-vector transplant, and are tested in
tests/unit_tests/test_safetensors_shards.py.

Run:
    uv run pytest tests/unit_tests/data/test_extend_vocab_for_mq.py -v
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "data" / "extend_vocab_for_mq.py"


@pytest.fixture(scope="module")
def ev_module():
    """Import scripts/data/extend_vocab_for_mq.py as a module."""
    spec = importlib.util.spec_from_file_location("extend_vocab_for_mq", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRequiredTokenizerFiles:
    def test_tokenizer_config_is_required(self, ev_module):
        # tokenizer_config.json carries loss_mask_token_ids; shipping a checkpoint
        # without it would silently disable MQ masking.
        assert "tokenizer_config.json" in ev_module.REQUIRED_TOKENIZER_FILES
        assert "tokenizer.json" in ev_module.REQUIRED_TOKENIZER_FILES

    def test_every_known_tokenizer_file_is_classified(self, ev_module):
        assert set(ev_module.TOKENIZER_FILE_NAMES) == set(ev_module.REQUIRED_TOKENIZER_FILES) | set(
            ev_module.OPTIONAL_TOKENIZER_FILES
        )


HIDDEN = 2
SHARDS = {
    "model-00001-of-00002.safetensors": ["backbone.embeddings.weight", "backbone.norm_f.weight"],
    "model-00002-of-00002.safetensors": ["lm_head.weight"],
}


def _checkpoint(root: Path, ev_module) -> Path:
    """A two-shard checkpoint at the vocab the script extends, with its index (a stale total_size) and config."""
    tensors = {
        ev_module.EMBED_KEY: torch.randn(ev_module.ORIG_VOCAB, HIDDEN).to(torch.bfloat16),
        "backbone.norm_f.weight": torch.ones(HIDDEN, dtype=torch.float32),
        ev_module.HEAD_KEY: torch.randn(ev_module.ORIG_VOCAB, HIDDEN).to(torch.bfloat16),
    }
    root.mkdir()
    for shard, names in SHARDS.items():
        save_file({name: tensors[name] for name in names}, str(root / shard), metadata={"format": "pt"})
    weight_map = {name: shard for shard, names in SHARDS.items() for name in names}
    index = {"metadata": {"total_size": 1}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    (root / "config.json").write_text(json.dumps({"vocab_size": ev_module.ORIG_VOCAB}))
    return root


class TestExtendedIndex:
    def test_the_index_maps_every_tensor_and_counts_the_extended_rows(self, ev_module, tmp_path, monkeypatch):
        """Both shards change size (embedding and head are in different ones); total_size is the tensors' payload
        bytes, the HF convention, not the shards' file sizes, which include their headers."""
        source = _checkpoint(tmp_path / "in", ev_module)
        tokenizer = tmp_path / "mq_tokenizer"
        tokenizer.mkdir()
        for name in ev_module.REQUIRED_TOKENIZER_FILES:
            (tokenizer / name).write_text("{}")
        out = tmp_path / "out"
        argv = ["extend_vocab_for_mq.py", "--input-dir", str(source), "--output-dir", str(out)]
        monkeypatch.setattr(sys, "argv", [*argv, "--mq-tokenizer-dir", str(tokenizer)])
        assert ev_module.main() == 0

        index = json.loads((out / "model.safetensors.index.json").read_text())
        assert index["weight_map"] == {name: shard for shard, names in SHARDS.items() for name in names}
        extended = ev_module.NEW_VOCAB * HIDDEN * 2
        assert index["metadata"] == {"total_size": 2 * extended + HIDDEN * 4}
        file_bytes = sum((out / shard).stat().st_size for shard in SHARDS)
        assert index["metadata"]["total_size"] < file_bytes
