# Copyright (c) 2026, Geodesic Research.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Unit tests for scripts/data/extend_vocab_for_mq.py: which tokenizer directories it accepts (it refuses one whose
tokenizer_config.json carries loss_mask_token_ids before writing anything, and otherwise ships its files with the
extended checkpoint), and the index it writes for the extended checkpoint, from runs of its ``main`` on tiny real
checkpoints.

The script's shard writer (the size-against-header check and the atomic replace) and its index writer live in
scripts/checkpoint/safetensors_shards.py, shared with the task-vector transplant, and are tested in
tests/unit_tests/test_safetensors_shards.py.

Run:
    uv run pytest tests/unit_tests/data/test_extend_vocab_for_mq.py -v
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import safetensors.torch
import torch

from megatron.bridge.training.token_masking.resolution import DECLARATION_FIELD
from tests.unit_tests.token_masking_fixtures import MARKER_ID, build_tiny_hf_tokenizer, write_declaration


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
    def test_tokenizer_json_and_config_are_required(self, ev_module):
        # tokenizer.json registers the marker and tokenizer_config.json must come from the same tokenizer; a
        # checkpoint missing either would ship its parent's tokenizer, which BPE-splits the marker.
        assert "tokenizer_config.json" in ev_module.REQUIRED_TOKENIZER_FILES
        assert "tokenizer.json" in ev_module.REQUIRED_TOKENIZER_FILES

    def test_every_known_tokenizer_file_is_classified(self, ev_module):
        assert set(ev_module.TOKENIZER_FILE_NAMES) == set(ev_module.REQUIRED_TOKENIZER_FILES) | set(
            ev_module.OPTIONAL_TOKENIZER_FILES
        )


class TestCheckMqTokenizerDir:
    def test_accepts_a_tokenizer_without_the_declaration(self, ev_module, tmp_path):
        ev_module.check_mq_tokenizer_dir(build_tiny_hf_tokenizer(tmp_path / "tokenizer"))

    @pytest.mark.parametrize("declared", [[MARKER_ID], [], None], ids=["ids", "empty", "null"])
    def test_refuses_a_tokenizer_carrying_the_declaration(self, ev_module, tmp_path, declared):
        directory = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
        write_declaration(directory, declared)
        with pytest.raises(ValueError, match=f"carries {DECLARATION_FIELD}"):
            ev_module.check_mq_tokenizer_dir(directory)

    def test_refuses_a_missing_directory(self, ev_module, tmp_path):
        with pytest.raises(FileNotFoundError, match="MQ tokenizer dir not found"):
            ev_module.check_mq_tokenizer_dir(tmp_path / "absent")

    def test_refuses_a_directory_missing_a_required_file(self, ev_module, tmp_path):
        directory = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
        (directory / "tokenizer.json").unlink()
        with pytest.raises(FileNotFoundError, match=r"missing required file\(s\): \['tokenizer.json'\]"):
            ev_module.check_mq_tokenizer_dir(directory)


HIDDEN = 4
LAYER_NORM_KEY = "backbone.layers.0.norm.weight"
SHARDS = {
    "model-00001-of-00002.safetensors": ["backbone.embeddings.weight", "backbone.norm_f.weight"],
    "model-00002-of-00002.safetensors": ["lm_head.weight"],
}


def _write_tiny_checkpoint(directory: Path, vocab: int) -> None:
    """An HF checkpoint dir with untied embedding and head of ``vocab`` rows, as the script reads one."""
    directory.mkdir(parents=True)
    shard = "model-00001-of-00001.safetensors"
    tensors = {
        "backbone.embeddings.weight": torch.randn(vocab, HIDDEN).to(torch.bfloat16),
        "lm_head.weight": torch.randn(vocab, HIDDEN).to(torch.bfloat16),
    }
    safetensors.torch.save_file(tensors, directory / shard)
    index = {"metadata": {}, "weight_map": {name: shard for name in tensors}}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    (directory / "config.json").write_text(json.dumps({"vocab_size": vocab}))


def _write_sharded_checkpoint(root: Path, ev_module, shards: dict[str, list[str]]) -> Path:
    """A checkpoint at the vocab the script extends, split as ``shards`` says (shard file -> tensor names), with its
    index (a stale total_size) and config."""
    tensors = {
        ev_module.EMBED_KEY: torch.randn(ev_module.ORIG_VOCAB, HIDDEN).to(torch.bfloat16),
        "backbone.norm_f.weight": torch.ones(HIDDEN, dtype=torch.float32),
        LAYER_NORM_KEY: torch.ones(HIDDEN, dtype=torch.float32),
        ev_module.HEAD_KEY: torch.randn(ev_module.ORIG_VOCAB, HIDDEN).to(torch.bfloat16),
    }
    root.mkdir()
    for shard, names in shards.items():
        safetensors.torch.save_file(
            {name: tensors[name] for name in names}, str(root / shard), metadata={"format": "pt"}
        )
    weight_map = {name: shard for shard, names in shards.items() for name in names}
    index = {"metadata": {"total_size": 1}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    (root / "config.json").write_text(json.dumps({"vocab_size": ev_module.ORIG_VOCAB}))
    return root


def _index_after_extending(ev_module, tmp_path, shards: dict[str, list[str]]) -> dict:
    """Run ``main`` on a checkpoint split as ``shards``, and return the index it wrote once that maps every tensor to
    the shard that held it."""
    source = _write_sharded_checkpoint(tmp_path / "in", ev_module, shards)
    tokenizer = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
    argv = ["--input-dir", str(source), "--output-dir", str(tmp_path / "out"), "--mq-tokenizer-dir", str(tokenizer)]
    assert ev_module.main(argv) == 0
    index = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {name: shard for shard, names in shards.items() for name in names}
    return index


class TestMain:
    def test_refuses_a_declaring_tokenizer_before_writing_anything(self, ev_module, tmp_path):
        tokenizer = build_tiny_hf_tokenizer(tmp_path / "tokenizer", declared_token_ids=[MARKER_ID])
        output = tmp_path / "out"
        with pytest.raises(ValueError, match=f"carries {DECLARATION_FIELD}"):
            ev_module.main(
                [
                    "--input-dir",
                    str(tmp_path / "in"),
                    "--output-dir",
                    str(output),
                    "--mq-tokenizer-dir",
                    str(tokenizer),
                ]
            )
        assert not output.exists()

    def test_extends_the_vocab_and_ships_the_tokenizer(self, ev_module, tmp_path):
        source = tmp_path / "in"
        _write_tiny_checkpoint(source, ev_module.ORIG_VOCAB)
        tokenizer = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
        output = tmp_path / "out"

        assert (
            ev_module.main(
                ["--input-dir", str(source), "--output-dir", str(output), "--mq-tokenizer-dir", str(tokenizer)]
            )
            == 0
        )

        extended = safetensors.torch.load_file(output / "model-00001-of-00001.safetensors")
        assert extended["backbone.embeddings.weight"].shape == (ev_module.TARGET_VOCAB, HIDDEN)
        assert extended["lm_head.weight"].shape == (ev_module.TARGET_VOCAB, HIDDEN)
        assert json.loads((output / "config.json").read_text())["vocab_size"] == ev_module.TARGET_VOCAB
        for name in ev_module.REQUIRED_TOKENIZER_FILES:
            assert (output / name).read_bytes() == (tokenizer / name).read_bytes()
        assert DECLARATION_FIELD not in json.loads((output / "tokenizer_config.json").read_text())

    def test_the_index_maps_every_tensor_and_counts_the_extended_rows(self, ev_module, tmp_path):
        """Both shards change size (embedding and head are in different ones); total_size is the tensors' payload
        bytes, the HF convention, not the shards' file sizes, which include their headers."""
        index = _index_after_extending(ev_module, tmp_path, SHARDS)
        extended = ev_module.NEW_VOCAB * HIDDEN * 2
        assert index["metadata"] == {"total_size": 2 * extended + HIDDEN * 4}
        file_bytes = sum((tmp_path / "out" / shard).stat().st_size for shard in SHARDS)
        assert index["metadata"]["total_size"] < file_bytes

    def test_a_shard_the_script_does_not_rewrite_keeps_its_index_entries(self, ev_module, tmp_path):
        """Most shards of a real checkpoint hold neither the embedding nor the head: their tensors come from the input's
        index, and their bytes count in total_size."""
        index = _index_after_extending(
            ev_module, tmp_path, {**SHARDS, "model-00003-of-00003.safetensors": [LAYER_NORM_KEY]}
        )
        extended = ev_module.NEW_VOCAB * HIDDEN * 2
        assert index["metadata"] == {"total_size": 2 * extended + 2 * HIDDEN * 4}

    def test_a_checkpoint_with_tied_embeddings_gets_an_index_of_every_tensor(self, ev_module, tmp_path):
        """With no lm_head.weight (the Megatron export drops the tied copy) only the embedding's shard is rewritten."""
        shards = {"model-00001-of-00001.safetensors": [ev_module.EMBED_KEY, "backbone.norm_f.weight"]}
        index = _index_after_extending(ev_module, tmp_path, shards)
        assert index["metadata"] == {"total_size": ev_module.NEW_VOCAB * HIDDEN * 2 + HIDDEN * 4}

    def test_refuses_an_input_index_that_disagrees_with_its_shards(self, ev_module, tmp_path):
        """The output index is built from the input's own, so an index that maps a tensor to a shard that does not hold
        it would be written out again as it is, or silently corrected. It is refused before anything is written."""
        source = _write_sharded_checkpoint(tmp_path / "in", ev_module, SHARDS)
        index_path = source / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index["weight_map"]["backbone.norm_f.weight"] = next(
            shard for shard, names in SHARDS.items() if "backbone.norm_f.weight" not in names
        )
        index_path.write_text(json.dumps(index))
        tokenizer = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
        out = tmp_path / "out"
        argv = ["--input-dir", str(source), "--output-dir", str(out), "--mq-tokenizer-dir", str(tokenizer)]
        with pytest.raises(ValueError, match="index promises"):
            ev_module.main(argv)
        assert not out.exists(), "nothing, not even the output directory, is written"

    def test_a_checkpoint_without_an_embedding_is_refused_before_anything_is_written(self, ev_module, tmp_path):
        source = _write_sharded_checkpoint(
            tmp_path / "in", ev_module, {"model-00001-of-00001.safetensors": [LAYER_NORM_KEY]}
        )
        tokenizer = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
        out = tmp_path / "out"
        argv = ["--input-dir", str(source), "--output-dir", str(out), "--mq-tokenizer-dir", str(tokenizer)]
        with pytest.raises(KeyError, match=ev_module.EMBED_KEY):
            ev_module.main(argv)
        assert not out.exists()

    def test_a_checkpoint_without_a_config_is_refused_before_anything_is_written(self, ev_module, tmp_path):
        """config.json is read before the shards are written, so its absence leaves no half-built output."""
        source = _write_sharded_checkpoint(tmp_path / "in", ev_module, SHARDS)
        (source / "config.json").unlink()
        tokenizer = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
        out = tmp_path / "out"
        argv = ["--input-dir", str(source), "--output-dir", str(out), "--mq-tokenizer-dir", str(tokenizer)]
        with pytest.raises(FileNotFoundError, match="config.json"):
            ev_module.main(argv)
        assert not out.exists()

    def test_the_index_is_written_last_so_a_run_that_fails_part_way_leaves_none(self, ev_module, tmp_path):
        """The index marks a finished output. A directory standing where the README goes ends the run after the shards,
        the config and the tokenizer files are on disk, and no index exists."""
        source = _write_sharded_checkpoint(tmp_path / "in", ev_module, SHARDS)
        tokenizer = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
        out = tmp_path / "out"
        (out / "README_mq_vocab_extension.md").mkdir(parents=True)
        argv = ["--input-dir", str(source), "--output-dir", str(out), "--mq-tokenizer-dir", str(tokenizer)]
        with pytest.raises(IsADirectoryError):
            ev_module.main(argv)
        assert (out / "config.json").is_file()
        assert (out / next(iter(SHARDS))).is_file()
        assert not (out / "model.safetensors.index.json").exists()

    @pytest.mark.parametrize("name", ["model.safetensors.index.json.partial", "README_mq_vocab_extension.md"])
    def test_an_input_link_named_like_a_file_the_script_writes_is_not_followed_by_that_write(
        self, ev_module, tmp_path, name
    ):
        """The index and the README are written after the pass that links the input's other files into the output, and
        a write follows a link. An input entry named like one of those writes (the temporary file of the index
        included) must not become a link in the output, or the write would rewrite the file it points at."""
        source = _write_sharded_checkpoint(tmp_path / "in", ev_module, SHARDS)
        victim = tmp_path / "victim.txt"
        victim.write_text("untouched")
        (source / name).symlink_to(victim)
        tokenizer = build_tiny_hf_tokenizer(tmp_path / "tokenizer")
        out = tmp_path / "out"
        argv = ["--input-dir", str(source), "--output-dir", str(out), "--mq-tokenizer-dir", str(tokenizer)]
        assert ev_module.main(argv) == 0
        assert victim.read_text() == "untouched"
        assert not (out / "model.safetensors.index.json").is_symlink()
        assert not (out / name).is_symlink()
