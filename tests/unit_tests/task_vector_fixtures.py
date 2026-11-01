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

"""Tiny real safetensors models for the task-vector transplant tests, and the config that names them.

The models are written with safetensors' own writer and a real index, so the tool under test reads exactly what an
HF directory holds. The target and the sources get DIFFERENT shard maps, as the Nano Base and release have, and one
tensor (``l0.A_log``) is F32 in the target and BF16 in the sources, as the release's ``A_log`` and ``D`` are. The
donor is the anchor plus a small perturbation, so the delta bound of the shipped settings holds. The config is the
SHIPPED ``transplant_common.yaml`` (the settings every transplant of the grafting replication composes) read with the
repo's own loader, given the donors, alphas and output root it leaves to each transplant, and pointed into
``tmp_path``, so the tests read the values the cluster does.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file
from scripts.checkpoint.safetensors_shards import INDEX_FILE
from scripts.training.config_compose import load_composed_yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
REPLICATION_DIR = REPO_ROOT / "configs" / "control_pretraining" / "grafting" / "replication"
SHIPPED_CONFIG = REPLICATION_DIR / "transplant_common.yaml"
REPORT_NAME = "task_vector_report.json"
DONOR_LABEL = "donor"

TENSOR_NAMES = ("emb", "l0.w", "l0.A_log", "l1.w", "head")
TARGET_SHARDS = {
    "model-00001-of-00002.safetensors": ["emb", "l0.w", "l0.A_log"],
    "model-00002-of-00002.safetensors": ["l1.w", "head"],
}
SOURCE_SHARDS = {
    "model-00001-of-00003.safetensors": ["emb"],
    "model-00002-of-00003.safetensors": ["l0.w", "l1.w"],
    "model-00003-of-00003.safetensors": ["l0.A_log", "head"],
}
TARGET_FILES = {
    "config.json": json.dumps({"architectures": ["NemotronHForCausalLM"], "num_hidden_layers": 2}),
    "tokenizer_config.json": json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}),
    "chat_template.jinja": "{{ messages }}",
    "generation_config.json": json.dumps({"temperature": 1.0}),
}
DONOR_FILES = {"config.json": json.dumps({"num_hidden_layers": 2}), "donor_only.txt": "never copied"}
ANCHOR_FILES = {"config.json": json.dumps({"num_hidden_layers": 2})}
PERTURBATION = 0.05


@dataclass(frozen=True)
class Models:
    """The three model directories of one test."""

    target: Path
    donor: Path
    anchor: Path


def model_tensors(seed: int, a_log_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """The five tensors of a test model, drawn from ``seed``; ``l0.A_log`` in ``a_log_dtype``, the rest BF16."""
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float32).to(dtype)

    return {
        "emb": draw(8, 4, dtype=torch.bfloat16),
        "l0.w": draw(4, 4, dtype=torch.bfloat16),
        "l0.A_log": draw(4, dtype=a_log_dtype),
        "l1.w": draw(4, 4, dtype=torch.bfloat16),
        "head": draw(8, 4, dtype=torch.bfloat16),
    }


def write_model(
    root: Path, tensors: dict[str, torch.Tensor], shards: dict[str, list[str]], files: dict[str, str]
) -> Path:
    """Write ``tensors`` into ``root`` as the shards ``shards`` maps, a real index with ``total_size``, and ``files``."""
    assigned = sorted(name for names in shards.values() for name in names)
    assert assigned == sorted(tensors), f"shards map {assigned}, tensors are {sorted(tensors)}"
    root.mkdir(parents=True)
    weight_map: dict[str, str] = {}
    total_size = 0
    for shard, names in shards.items():
        save_file({name: tensors[name].contiguous() for name in names}, str(root / shard), metadata={"format": "pt"})
        for name in names:
            weight_map[name] = shard
            total_size += tensors[name].numel() * tensors[name].element_size()
    (root / INDEX_FILE).write_text(json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}))
    for name, text in files.items():
        (root / name).write_text(text)
    return root


def _without(shards: dict[str, list[str]], dropped: tuple[str, ...]) -> dict[str, list[str]]:
    kept = {shard: [name for name in names if name not in dropped] for shard, names in shards.items()}
    return {shard: names for shard, names in kept.items() if names}


def _write_source(
    root: Path,
    tensors: dict[str, torch.Tensor],
    files: dict[str, str],
    *,
    drop: tuple[str, ...],
    extra: tuple[str, ...],
) -> Path:
    """Write a donor or an anchor: ``tensors`` less those in ``drop``, in the shared source shard map, with the BF16
    vectors named in ``extra`` added to its last shard."""
    kept = {name: tensor for name, tensor in tensors.items() if name not in drop}
    shards = _without(SOURCE_SHARDS, drop)
    for name in extra:
        kept[name] = torch.ones(4, dtype=torch.bfloat16)
        shards.setdefault("model-00003-of-00003.safetensors", []).append(name)
    return write_model(root, kept, shards, files)


def three_models(
    tmp_path: Path,
    *,
    drop_from_donor: tuple[str, ...] = (),
    drop_from_anchor: tuple[str, ...] = (),
    reshape_in_donor: tuple[str, ...] = (),
    extra_in_anchor: tuple[str, ...] = (),
    extra_in_donor: tuple[str, ...] = (),
) -> Models:
    """Write a target, a donor and an anchor under ``tmp_path`` and return their directories.

    The target carries non-weight files, a symlinked ``tokenizer.json`` and a directory. ``reshape_in_donor`` gives
    the named donor tensors one more row; ``extra_in_anchor`` and ``extra_in_donor`` add the named BF16 vectors to the
    anchor's or the donor's last shard.
    """
    target = write_model(tmp_path / "target", model_tensors(1, torch.float32), TARGET_SHARDS, TARGET_FILES)
    blob = tmp_path / "blobs" / "tokenizer.json"
    blob.parent.mkdir()
    blob.write_text('{"version": "1.0"}')
    (target / "tokenizer.json").symlink_to(blob)
    (target / "extra_dir").mkdir()
    (target / "extra_dir" / "note.txt").write_text("skipped")

    anchor_tensors = model_tensors(3, torch.bfloat16)
    noise = model_tensors(2, torch.bfloat16)
    donor_tensors = {
        name: (anchor_tensors[name].float() + PERTURBATION * noise[name].float()).to(torch.bfloat16)
        for name in anchor_tensors
    }
    for name in reshape_in_donor:
        donor_tensors[name] = torch.cat([donor_tensors[name], donor_tensors[name][:1]])
    donor = _write_source(tmp_path / "donor", donor_tensors, DONOR_FILES, drop=drop_from_donor, extra=extra_in_donor)
    anchor = _write_source(
        tmp_path / "anchor", anchor_tensors, ANCHOR_FILES, drop=drop_from_anchor, extra=extra_in_anchor
    )
    return Models(target=target, donor=donor, anchor=anchor)


def rewrite_tensor(model_dir: Path, name: str, tensor: torch.Tensor) -> None:
    """Replace ``name`` in the shard that holds it, keeping the shard's other tensors and the index as they are."""
    shard = json.loads((model_dir / INDEX_FILE).read_text())["weight_map"][name]
    # safe_open's tensors are views on the file's mapping: copy them before the file is rewritten underneath.
    held = {key: value.clone() for key, value in load_tensors(model_dir, shard).items()}
    held[name] = tensor.contiguous()
    save_file(held, str(model_dir / shard), metadata={"format": "pt"})


def load_tensors(model_dir: Path, shard: str | None = None) -> dict[str, torch.Tensor]:
    """Every tensor of the model by name, or those of one ``shard``."""
    weight_map = json.loads((model_dir / INDEX_FILE).read_text())["weight_map"]
    tensors: dict[str, torch.Tensor] = {}
    for file in sorted(set(weight_map.values())):
        if shard is not None and file != shard:
            continue
        with safe_open(str(model_dir / file), framework="pt") as handle:
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
    return tensors


def read_report(output_dir: Path) -> dict[str, Any]:
    """The report the tool wrote beside ``output_dir``'s shards."""
    return json.loads((output_dir / REPORT_NAME).read_text())


def write_config(
    tmp_path: Path, models: Models, *, alphas: list[float], mutate: Callable[[dict[str, Any]], None] | None = None
) -> Path:
    """Write the shipped ``transplant_common.yaml`` into ``tmp_path`` with its models and provenance pointed there,
    one donor, ``alphas``, an output root under ``tmp_path``, and one worker with one thread; ``mutate`` then edits
    the values."""
    config = load_composed_yaml(SHIPPED_CONFIG)
    config.update(
        target=str(models.target),
        anchor=str(models.anchor),
        donors=[{"label": DONOR_LABEL, "path": str(models.donor)}],
        alphas=list(alphas),
        output_root=str(tmp_path / "out"),
        provenance={"note": "a test transplant"},
    )
    config["compute"].update(workers=1, torch_threads_per_worker=1)
    if mutate is not None:
        mutate(config)
    path = tmp_path / "transplant.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def output_dir(tmp_path: Path, label: str, alpha: float) -> Path:
    """Where ``write_config``'s output for ``label`` at ``alpha`` lands under the shipped naming template."""
    return tmp_path / "out" / f"{label}_alpha{alpha}"
