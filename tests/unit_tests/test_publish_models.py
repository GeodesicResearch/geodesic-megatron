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
"""scripts/hub/publish_models.py: checkpoints become Hub revisions with a truthful model card.

Everything here runs the real module against real files: stage configs, checkpoint directories,
export clones, safetensors written byte for byte in the format the verifier reads. Four
boundaries are stood in for, each named where it is used: the Hub (a recording client in place of
HfApi — uploads are network and money), W&B (a recording client — network), the exporter
(``run_export`` is replaced by a function that writes an export into the clone — it needs GPUs and
a SLURM allocation), and the scheduler (``squeue`` and ``sbatch`` answered in place of the cluster's,
in every test, since every pass that acts reads the queue). The campaign's own manifest is loaded as
well, so the file that will be used is the file that is tested.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from scripts.checkpoint import export_check_result

from pipeline import checkpoints
from pipeline.export.fixups.model_config import apply_generation_defaults
from pipeline.export.fixups.release_files import copy_release_files
from pipeline.nemotron import IM_END_TOKEN_ID
from tests.unit_tests.checkpoint_dirs import make_checkpoint_dir
from tests.unit_tests.filesystem_races import strike_at


_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOL_DIR = _REPO_ROOT / "scripts" / "hub"
if str(_TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOL_DIR))
publish_models = importlib.import_module("publish_models")
PassOutcome = publish_models.PassOutcome

# Every campaign's manifest, found on disk so a new campaign's is tested without being named here:
# the file that will be run is the file that is tested.
MANIFEST_PATHS = sorted(_REPO_ROOT.glob("configs/**/hub_models.yaml"))
CAMPAIGN_MANIFESTS = {path.parent.name: path for path in MANIFEST_PATHS}
assert CAMPAIGN_MANIFESTS, "no campaign hub_models.yaml found under configs/"
# Every fixture stage config trains at sequence length 8; tokens per iteration are 8 x its batch.
FIXTURE_SEQ_LENGTH = 8

OLD_TARGET, NEW_TARGET = publish_models.RUN_CONFIG_EDITS[0]
OLD_IMPL, NEW_IMPL = publish_models.RUN_CONFIG_EDITS[1]
RAW_RUN_CONFIG = f"model:\n  mamba_stack_spec:\n    _target_: {OLD_TARGET}\n  {OLD_IMPL}\n"


def write_stage_config(
    path: Path, save: Path, train_iters: int, exp_name: str, dataset: dict, global_batch_size: int
) -> None:
    """A stage config with everything the manifest reads: the save directory, the iteration count,
    the W&B run name, and the training facts the card reports (dataset block as given)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "train": {"train_iters": train_iters, "global_batch_size": global_batch_size},
                "checkpoint": {"save": str(save)},
                "logger": {"wandb_exp_name": exp_name},
                "tokenizer": {"tokenizer_model": "org/tokenizer"},
                "dataset": {"seq_length": FIXTURE_SEQ_LENGTH, **dataset},
                "optimizer": {"lr": 1.0e-3, "min_lr": 1.0e-5},
                "scheduler": {"lr_decay_style": "constant", "lr_warmup_iters": 0, "lr_warmup_fraction": 0.1},
            }
        )
    )


BLEND = {
    "data_path": [
        "0.75",
        "/data/org__corpora__web/shard0/tokenized_base_input_document",
        "0.15",
        "/data/org__corpora__web/shard1/tokenized_base_input_document",
        "0.10",
        "/data/org__corpora__code/tokenized_base_input_document",
    ]
}
PACKED = {"dataset_root": "/data/org__sft-mix"}


def write_safetensors(path: Path, names: list[str]) -> None:
    """A safetensors file holding one 4-byte float per name, in the on-disk format."""
    header = {name: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]} for i, name in enumerate(names)}
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * (4 * len(names)))


def write_export(hf_dir: Path, shards: dict[str, list[str]]) -> None:
    """A finished export as the exporter leaves it: the index, the shards, the config, and last the
    copied run config that marks the export complete."""
    hf_dir.mkdir(parents=True, exist_ok=True)
    weight_map = {name: shard for shard, names in shards.items() for name in names}
    (hf_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    for shard, names in shards.items():
        write_safetensors(hf_dir / shard, names)
    (hf_dir / "config.json").write_text("{}")
    (hf_dir / publish_models.EXPORT_COMPLETE_FILE).write_text(RAW_RUN_CONFIG)


def manifest_text(repo_root: Path) -> dict:
    return {
        "collection": {"title": "Test Collection", "description": "d", "private": True},
        "architecture": "nvidia/arch",
        "base_model": "nvidia/parent",
        "export_root": str(repo_root / "exports"),
        "log_dir": str(repo_root / "logs"),
        "hf_home": "/projects/a5k/public/hf",
        "export": {"tp": 1, "ep": 4, "nodes": 1, "walltime": "00:30:00"},
        "wandb": {"entity": "e", "project": "p", "loss_key": "lm loss"},
        "card": {
            "license": "other",
            "license_name": "test-license",
            "tags": ["tag-a", "tag-b"],
            "reasoning_tag": "reasoning",
            "intro": "INTRO TEXT.",
            "provenance": "PROVENANCE TEXT.",
            "base_note": "BASE NOTE.",
            "think_note": "THINK NOTE.",
        },
        "models": [
            {
                "repo": "org/arm-base",
                "private": True,
                "reasoning": False,
                "strict": True,
                "description": "base",
                "note": "The base arm.",
                "history": [],
                "stages": [
                    {
                        "name": "pretraining",
                        "config": "configs/pre.yaml",
                        "revision": "pretraining_iter_{iteration}",
                        "default": False,
                        "extra_directories": [],
                    },
                    {
                        "name": "midtraining",
                        "config": "configs/mid.yaml",
                        "revision": "midtraining_iter_{iteration}",
                        "default": True,
                        "extra_directories": [],
                    },
                ],
            },
            {
                "repo": "org/arm-think",
                "private": True,
                "reasoning": True,
                "strict": False,
                "description": "think",
                "note": "The think arm.",
                "history": ["configs/pre.yaml", "configs/mid.yaml"],
                "stages": [
                    {
                        "name": "sft",
                        "config": "configs/sft.yaml",
                        "revision": "sft_iter_{iteration}",
                        "default": True,
                        "extra_directories": ["sft_clone"],
                    }
                ],
            },
        ],
    }


EOS_IN_CONFIG_JSON = ("export", "eos_in_config_json")
END_OF_TURN_TOKEN_ID = ("export", "end_of_turn_token_id")
# A dense Olmo 3 export ends a turn with <|im_end|>, which its vocabulary puts at 100265, not at Nemotron's 11.
OLMO_END_OF_TURN_ID = 100265


def set_manifest_value(manifest_path: Path, keys: tuple[str | int, ...], value) -> None:
    """Write ``value`` at the path ``keys`` of the fixture's manifest file."""
    raw = yaml.safe_load(manifest_path.read_text())
    node = raw
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    manifest_path.write_text(yaml.safe_dump(raw))


@pytest.fixture
def campaign(tmp_path):
    """A two-model campaign on disk: configs, checkpoint dirs, a pruned-save clone, a manifest."""
    root = tmp_path / "repo"
    ckpt = tmp_path / "ckpt"
    # The SFT stage runs at half the batch of the stages behind it, as a post-training ablation can.
    write_stage_config(root / "configs" / "pre.yaml", ckpt / "pre", 10, "exp-pre", BLEND, global_batch_size=4)
    write_stage_config(root / "configs" / "mid.yaml", ckpt / "mid", 4, "exp-mid", BLEND, global_batch_size=4)
    write_stage_config(root / "configs" / "sft.yaml", ckpt / "sft", 3, "exp-sft", PACKED, global_batch_size=2)
    make_checkpoint_dir(ckpt / "pre", [5, 10, 15], tracker=10, run_config=RAW_RUN_CONFIG, hf_files={"stale": ""})
    make_checkpoint_dir(ckpt / "mid", [2, 4], tracker=4, run_config=RAW_RUN_CONFIG)
    make_checkpoint_dir(ckpt / "sft", [3], tracker=3, run_config=RAW_RUN_CONFIG)
    make_checkpoint_dir(ckpt / "sft_clone", [1], tracker=1, run_config=RAW_RUN_CONFIG)
    manifest_path = root / "hub_models.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest_text(root)))
    return root, ckpt, manifest_path


# The cluster profile lookup (pipeline.cluster.cluster_profile) runs bash on the profile files before every submission.
# It reads local files and is fast, so the scheduler stand-ins run it for real and answer only the scheduler's commands.
REAL_RUN = subprocess.run


def with_the_real_profile_lookup(stand_in):
    """``stand_in`` for ``subprocess.run`` around the scheduler, with the cluster profile lookup left real."""

    def run(command, **kwargs):
        # cluster_profile runs ["bash", "-c", <script>, ...]. The exporter's ["bash", "<script>.sh", ...] is not it.
        if command[:2] == ["bash", "-c"]:
            return REAL_RUN(command, **kwargs)
        return stand_in(command, **kwargs)

    return run


@pytest.fixture(autouse=True)
def scheduler_with_an_empty_queue(monkeypatch):
    """Stands in for the scheduler in every test: a pass that acts reads the queue first, and squeue
    is a cluster service. The queue answers empty and any other command fails the test; a test that
    submits installs its own fake over this one. The job identity SLURM gives a process is cleared
    too, since the suite itself may run inside an allocation."""

    def run(command, **kwargs):
        del kwargs
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        raise AssertionError(f"a test that does not fake submissions ran {command}")

    monkeypatch.setattr(publish_models.subprocess, "run", with_the_real_profile_lookup(run))
    monkeypatch.delenv("SLURM_JOB_NAME", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


class RecordingHub:
    """Stands in for HfApi: the Hub is a network service and uploads cost money and hours. Records
    every call and answers list_repo_tree from what has been "uploaded". Repositories and branches
    behave as the Hub's do: a new repository's main is its first commit, holding .gitattributes;
    commits are listed newest first; a branch starts as a copy of the revision it is made from, main
    when none is named; creating what exists fails unless ``exist_ok``; and a repository that does
    not exist is reported as such, not as a missing revision. A tree maps each top-level path to its
    size, to ``(size, sha256)`` for a file stored in LFS as safetensors shards are, or to None for a
    folder; listings answer with huggingface_hub's own RepoFile and RepoFolder. The identity it
    answers for belongs to the fixture's ``org`` namespace."""

    INITIAL_COMMIT = "initial-commit"
    INITIAL_TREE = {".gitattributes": 1519}
    IDENTITY = {"name": "publisher", "orgs": [{"name": "org"}]}

    def __init__(self):
        self.calls = []
        self.trees: dict[tuple[str, str], dict[str, int | tuple[int, str] | None]] = {}
        self.heads: dict[tuple[str, str], str] = {}
        self.private: dict[str, bool] = {}
        self.collections = []
        # The content of each file uploaded on its own (a model card), by repository, revision and path.
        self.files: dict[tuple[str, str, str], bytes] = {}

    def whoami(self):
        return self.IDENTITY

    def create_repo(self, repo_id, private, exist_ok):
        if (repo_id, publish_models.MAIN) in self.trees and not exist_ok:
            raise RuntimeError(f"409 Conflict: {repo_id} exists")
        self.calls.append(("create_repo", repo_id, private))
        self.private.setdefault(repo_id, private)
        self.trees.setdefault((repo_id, publish_models.MAIN), dict(self.INITIAL_TREE))
        self.trees.setdefault((repo_id, self.INITIAL_COMMIT), dict(self.INITIAL_TREE))

    def move_repo(self, from_id, to_id):
        """As the Hub's rename: the repository, its branches and its commits under the new id."""
        self.calls.append(("move_repo", from_id, to_id))
        for table in (self.trees, self.heads):
            for key in [key for key in table if key[0] == from_id]:
                table[(to_id, key[1])] = table.pop(key)
        self.private[to_id] = self.private.pop(from_id)

    def repo_info(self, repo_id):
        return type("RepoInfo", (), {"private": self.private[repo_id]})()

    def list_repo_commits(self, repo_id):
        return [type("Commit", (), {"commit_id": c})() for c in ("head-commit", "earlier-commit", self.INITIAL_COMMIT)]

    def create_branch(self, repo_id, branch, exist_ok, revision=None):
        self.calls.append(("create_branch", repo_id, branch))
        if (repo_id, branch) in self.trees:
            if not exist_ok:
                raise RuntimeError(f"409 Conflict: {repo_id}@{branch} exists")
            return
        self.trees[(repo_id, branch)] = dict(self.trees[(repo_id, revision or publish_models.MAIN)])

    def upload_folder(self, folder_path, repo_id, revision, commit_message):
        self.calls.append(("upload_folder", repo_id, revision))
        tree: dict[str, int | tuple[int, str] | None] = {}
        for name, size in publish_models.local_files(Path(folder_path)).items():
            content = (Path(folder_path) / name).read_bytes()
            tree[name] = (size, hashlib.sha256(content).hexdigest()) if name.endswith(".safetensors") else size
        self.trees[(repo_id, revision)] = tree
        # An upload is a commit: the revision's head moves to it, and the commit keeps what it was given whatever
        # the revision holds later. A tree is listed by commit id as by branch name.
        commit = hashlib.sha1(f"{repo_id}@{revision}#{len(self.calls)}".encode()).hexdigest()
        self.heads[(repo_id, revision)] = commit
        self.trees[(repo_id, commit)] = dict(tree)

    def model_info(self, repo_id, revision):
        return type("ModelInfo", (), {"sha": self.heads[(repo_id, revision)]})()

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, revision, commit_message):
        self.calls.append(("upload_file", repo_id, revision, path_in_repo))
        self.files[(repo_id, revision, path_in_repo)] = path_or_fileobj

    def hf_hub_download(self, repo_id, filename, revision, local_dir):
        """As the Hub's download into a local directory: the file uploaded last, or the Hub's 404 for a file the
        revision does not hold."""
        import httpx
        from huggingface_hub.errors import RemoteEntryNotFoundError

        content = self.files.get((repo_id, revision, filename))
        if content is None:
            request = httpx.Request("GET", f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}")
            raise RemoteEntryNotFoundError("no such file", response=httpx.Response(404, request=request))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return str(path)

    def list_repo_refs(self, repo_id):
        # The first commit is a commit, not a branch: only names a tree was created under are refs.
        import httpx
        from huggingface_hub.utils import RepositoryNotFoundError

        names = sorted(
            revision for repo, revision in self.trees if repo == repo_id and revision != self.INITIAL_COMMIT
        )
        if not names:
            request = httpx.Request("GET", f"https://huggingface.co/api/models/{repo_id}/refs")
            raise RepositoryNotFoundError("no such repository", response=httpx.Response(404, request=request))
        return type("Refs", (), {"branches": [type("Ref", (), {"name": name})() for name in names]})()

    def list_repo_tree(self, repo_id, revision, recursive):
        # A generator, as huggingface_hub's is: nothing is requested, and no 404 raised, until the
        # caller iterates it.
        import httpx
        from huggingface_hub.utils import RepositoryNotFoundError, RevisionNotFoundError

        request = httpx.Request("GET", f"https://huggingface.co/api/models/{repo_id}/tree/{revision}")
        if not any(repo == repo_id for repo, _ in self.trees):
            raise RepositoryNotFoundError("no such repository", response=httpx.Response(404, request=request))
        if (repo_id, revision) not in self.trees:
            raise RevisionNotFoundError("no such revision", response=httpx.Response(404, request=request))
        from huggingface_hub.hf_api import RepoFile, RepoFolder

        for path, held in self.trees[(repo_id, revision)].items():
            if held is None:
                yield RepoFolder(path=path, oid="tree")
            elif isinstance(held, tuple):
                size, sha = held
                yield RepoFile(path=path, size=size, oid="blob", lfs={"size": size, "oid": sha, "pointerSize": 134})
            else:
                yield RepoFile(path=path, size=held, oid="blob")

    def list_collections(self, owner):
        return [
            type("C", (), {"title": c["title"], "slug": c["slug"]})()
            for c in self.collections
            if c["namespace"] == owner
        ]

    def _collection(self, slug):
        return next(c for c in self.collections if c["slug"] == slug)

    def create_collection(self, title, namespace, description, private):
        slug = f"{namespace}/{title.lower().replace(' ', '-')}-abc"
        self.collections.append(
            {
                "title": title,
                "slug": slug,
                "namespace": namespace,
                "private": private,
                "description": description,
                "items": {},
            }
        )
        self.calls.append(("create_collection", title))
        return type("C", (), {"slug": slug})()

    def get_collection(self, slug):
        # Items carry the fields huggingface_hub's CollectionItem does: the repo id, the Hub's own
        # object id (what an item update is addressed by) and the note.
        collection = self._collection(slug)
        items = [
            type("Item", (), {"item_id": item_id, "item_object_id": held["object_id"], "note": held["note"]})()
            for item_id, held in collection["items"].items()
        ]
        return type("C", (), {"slug": slug, "description": collection["description"], "items": items})()

    def update_collection_metadata(self, slug, description=None):
        self._collection(slug)["description"] = description
        self.calls.append(("update_collection_metadata", slug, description))

    def add_collection_item(self, slug, item_id, item_type, note=None, exists_ok=False):
        # The Hub answers an item already in the collection with a 409 unless told it may exist, and
        # then leaves the existing item, note included, as it was.
        collection = self._collection(slug)
        if item_id in collection["items"]:
            if not exists_ok:
                raise RuntimeError(f"409 Conflict: {item_id} is already in {slug}")
        else:
            collection["items"][item_id] = {"object_id": f"obj-{item_id}", "note": note}
        self.calls.append(("add_collection_item", slug, item_id))

    def update_collection_item(self, slug, item_object_id, note=None):
        collection = self._collection(slug)
        (item_id,) = [i for i, held in collection["items"].items() if held["object_id"] == item_object_id]
        collection["items"][item_id]["note"] = note
        self.calls.append(("update_collection_item", slug, item_id, note))


class RecordingWandb:
    """Stands in for wandb.Api: W&B is a network service. Serves fixed loss rows per run name."""

    def __init__(self, rows_by_name: dict[str, list[dict]]):
        self.rows_by_name = rows_by_name
        self.queries = []

    def runs(self, path, filters):
        name = filters["display_name"]
        self.queries.append(name)
        rows = self.rows_by_name.get(name, [])
        return [type("Run", (), {"scan_history": lambda self, keys: iter(rows)})()]


# ----------------------------------------------------------------------------------------------
# Manifest


def test_manifest_reads_stage_facts_from_the_configs_and_accumulates_token_offsets(campaign):
    root, ckpt, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    base, think = manifest.models
    batch_4 = FIXTURE_SEQ_LENGTH * 4
    assert [s.tokens_per_iteration for s in base.stages] == [batch_4, batch_4]
    assert [s.tokens_before for s in base.stages] == [0, 10 * batch_4]
    assert base.stages[1].save == ckpt / "mid" and base.stages[1].train_iters == 4
    assert base.stages[0].wandb_exp_name == "exp-pre"
    assert [s.name for s in think.history] == ["pre", "mid"]
    assert think.stages[0].tokens_before == (10 + 4) * batch_4
    assert think.stages[0].tokens_per_iteration == FIXTURE_SEQ_LENGTH * 2
    assert think.stages[0].extra_directories == (ckpt / "sft_clone",)
    assert manifest.export.ep == 4 and manifest.card.tags == ("tag-a", "tag-b")


def test_a_stage_config_is_read_through_its_base_config_chain(campaign):
    """An overlay that states only its own save directory, length and run name takes the rest from its base."""
    root, ckpt, manifest_path = campaign
    (root / "configs" / "sft_overlay.yaml").write_text(
        yaml.safe_dump(
            {
                "base_config": "sft.yaml",
                "train": {"train_iters": 7},
                "checkpoint": {"save": str(ckpt / "sft_overlay")},
                "logger": {"wandb_exp_name": "exp-overlay"},
            }
        )
    )
    set_manifest_value(manifest_path, ("models", 1, "stages", 0, "config"), "configs/sft_overlay.yaml")
    set_manifest_value(manifest_path, ("models", 1, "stages", 0, "extra_directories"), [])
    stage = publish_models.load_manifest(manifest_path, root).models[1].stages[0]
    assert (stage.save, stage.train_iters, stage.wandb_exp_name) == (ckpt / "sft_overlay", 7, "exp-overlay")
    assert stage.tokens_per_iteration == FIXTURE_SEQ_LENGTH * 2


def test_manifest_reads_each_stages_training_facts_and_data_mix(campaign):
    """A stage's data mix comes from its config: a `.bin/.idx` blend groups a sharded corpus into
    one row with its weights summed and its shard count, a packed SFT stage names its one dataset,
    and the schedule facts are the config's own."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    pretraining = manifest.models[0].stages[0].training
    assert pretraining.corpora == (
        publish_models.Corpus(dataset="org/corpora", subset="web", weight=0.9, files=2),
        publish_models.Corpus(dataset="org/corpora", subset="code", weight=0.1, files=1),
    )
    assert (pretraining.tokenizer, pretraining.seq_length, pretraining.global_batch_size) == ("org/tokenizer", 8, 4)
    assert (pretraining.lr, pretraining.min_lr, pretraining.lr_decay_style) == (1.0e-3, 1.0e-5, "constant")
    assert pretraining.warmup == "10% of the stage", "no warmup iterations, so the fraction describes it"
    sft = manifest.models[1].stages[0].training
    assert sft.corpora == (publish_models.Corpus(dataset="org/sft-mix", subset="", weight=1.0, files=1),)

    def rewrite_pre(edit):
        raw = yaml.safe_load((root / "configs" / "pre.yaml").read_text())
        edit(raw)
        (root / "configs" / "pre.yaml").write_text(yaml.safe_dump(raw))

    def warmup_iterations(raw):
        raw["scheduler"]["lr_warmup_iters"] = 100
        raw["scheduler"]["lr_decay_style"] = "WSD"
        raw["scheduler"]["lr_wsd_decay_style"] = "cosine"

    rewrite_pre(warmup_iterations)
    pretraining = publish_models.load_manifest(manifest_path, root).models[0].stages[0].training
    assert pretraining.warmup == "100 iterations", "warmup iterations take precedence over the fraction"
    assert pretraining.lr_decay_style == "WSD (cosine)", "a WSD schedule is named with its decay branch"

    def no_warmup(raw):
        raw["scheduler"]["lr_warmup_iters"] = 0
        raw["scheduler"]["lr_warmup_fraction"] = 0

    rewrite_pre(no_warmup)
    pretraining = publish_models.load_manifest(manifest_path, root).models[0].stages[0].training
    assert pretraining.warmup == "none", "neither iterations nor a fraction is stated as an absence, not invented"

    def odd_blend(raw):
        raw["dataset"]["data_path"] = raw["dataset"]["data_path"][:-1]

    rewrite_pre(odd_blend)
    with pytest.raises(publish_models.ManifestError, match="must pair up"):
        publish_models.load_manifest(manifest_path, root)

    def unslugged_corpus(raw):
        raw["dataset"]["data_path"] = ["1.0", "/data/plain/tokenized_base_input_document"]

    rewrite_pre(unslugged_corpus)
    with pytest.raises(publish_models.ManifestError, match="is not a <org>__<dataset>"):
        publish_models.load_manifest(manifest_path, root)

    def no_data(raw):
        del raw["dataset"]["data_path"]

    rewrite_pre(no_data)
    with pytest.raises(publish_models.ManifestError, match="dataset must declare data_path"):
        publish_models.load_manifest(manifest_path, root)

    def no_tokenizer(raw):
        raw["dataset"]["data_path"] = BLEND["data_path"]  # the rewrites accumulate; the missing key is the only fault
        del raw["tokenizer"]["tokenizer_model"]

    rewrite_pre(no_tokenizer)
    with pytest.raises(publish_models.ManifestError, match=r"tokenizer\.tokenizer_model must be set"):
        publish_models.load_manifest(manifest_path, root)


def test_model_card_describes_each_stages_data_and_schedule(campaign):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    model = manifest.models[0]
    card = publish_models.render_model_card(manifest, model, [])
    assert "## Data and schedule" in card
    assert (
        "Sequence length 8, global batch 4 sequences (32 tokens per iteration), learning rate 1.0e-03 held "
        "constant, warmup 10% of the stage, tokenizer `org/tokenizer`."
    ) in card, "a constant schedule never reaches the config's floor, so the floor is not reported"
    assert "| `org/corpora` subset `web` | 90.0% | 2 |" in card
    assert "| `org/corpora` subset `code` | 10.0% | 1 |" in card
    think = publish_models.render_model_card(manifest, manifest.models[1], [])
    assert "| `org/sft-mix` | 100.0% | 1 |" in think
    assert think.count("### ") == 3, "the think card describes its two history stages and its own"


def test_manifest_requires_exactly_one_default_stage(campaign):
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["models"][0]["stages"][0]["default"] = True
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="exactly one stage"):
        publish_models.load_manifest(manifest_path, root)


def test_manifest_rejects_a_revision_pattern_without_the_iteration(campaign):
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["models"][0]["stages"][0]["revision"] = "pretraining"
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="must contain"):
        publish_models.load_manifest(manifest_path, root)


def test_manifest_rejects_a_collection_description_the_hub_would_refuse(campaign):
    """The Hub caps a collection description at 150 characters and says so only when the
    collection is created, after every export and upload of the pass; the manifest is refused
    up front instead."""
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["collection"]["description"] = "x" * (publish_models.COLLECTION_DESCRIPTION_MAX_CHARS + 1)
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="151 characters; the Hub allows at most 150"):
        publish_models.load_manifest(manifest_path, root)
    raw["collection"]["description"] = " " + "x" * publish_models.COLLECTION_DESCRIPTION_MAX_CHARS + " "
    manifest_path.write_text(yaml.safe_dump(raw))
    assert len(publish_models.load_manifest(manifest_path, root).collection.description) == 150


@pytest.mark.parametrize("note", ["", "   ", "x" * (publish_models.COLLECTION_NOTE_MAX_CHARS + 1), None, 5])
def test_manifest_refuses_a_collection_note_the_hub_would_not_show(campaign, note):
    """A model's one-line collection note tells near-identical repository names apart; an empty note, one
    over the Hub's limit, or a key left without text (YAML reads a bare ``note:`` as null, which as a
    string would publish the note "None") is refused up front rather than at the end of a pass."""
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["models"][0]["note"] = note
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="note"):
        publish_models.load_manifest(manifest_path, root)


def test_manifest_reads_each_models_collection_note_and_allows_none(campaign):
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    del raw["models"][1]["note"]
    manifest_path.write_text(yaml.safe_dump(raw))
    notes = {m.repo: m.note for m in publish_models.load_manifest(manifest_path, root).models}
    assert notes == {"org/arm-base": "The base arm.", "org/arm-think": None}


def _arm_manifest(manifest_path: Path, collection) -> Path:
    """The campaign's manifest written again in a directory of its own, with ``collection`` as its collection block."""
    raw = yaml.safe_load(manifest_path.read_text())
    raw["collection"] = collection
    arm = manifest_path.parent / "arm" / manifest_path.name
    arm.parent.mkdir(exist_ok=True)
    arm.write_text(yaml.safe_dump(raw))
    return arm


def test_a_manifest_joins_the_collection_of_the_manifest_it_names(campaign):
    """An arm takes its campaign's collection block by naming the campaign's manifest. The arm then joins the
    campaign's collection under the same title."""
    root, _, manifest_path = campaign
    arm = _arm_manifest(manifest_path, {"manifest": f"../{manifest_path.name}"})
    assert publish_models.load_manifest(arm, root).collection == (
        publish_models.load_manifest(manifest_path, root).collection
    )


@pytest.mark.parametrize(
    "collection",
    [{"manifest": "../missing.yaml"}, {"manifest": "../hub_models.yaml", "title": "Another"}],
    ids=["missing", "with-other-keys"],
)
def test_a_collection_reference_to_no_manifest_or_with_other_keys_is_refused(campaign, collection):
    root, _, manifest_path = campaign
    with pytest.raises(publish_models.ManifestError, match="collection"):
        publish_models.load_manifest(_arm_manifest(manifest_path, collection), root)


def test_a_refused_collection_block_is_named_by_the_manifest_that_states_it(campaign):
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["collection"]["description"] = "x" * (publish_models.COLLECTION_DESCRIPTION_MAX_CHARS + 1)
    manifest_path.write_text(yaml.safe_dump(raw))
    arm = _arm_manifest(manifest_path, {"manifest": f"../{manifest_path.name}"})
    with pytest.raises(
        publish_models.ManifestError, match=f"^{re.escape(str(manifest_path.resolve()))}: collection.description"
    ):
        publish_models.load_manifest(arm, root)


def test_a_collection_reference_to_a_manifest_that_names_another_is_refused(campaign):
    root, _, manifest_path = campaign
    first = _arm_manifest(manifest_path, {"manifest": f"../{manifest_path.name}"})
    second = first.parent / "second.yaml"
    raw = yaml.safe_load(first.read_text())
    raw["collection"] = {"manifest": first.name}
    second.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="in turn"):
        publish_models.load_manifest(second, root)


def _collection(description: str) -> "publish_models.Collection":
    return publish_models.Collection(title="Test Collection", description=description, private=True)


def test_a_new_collection_gets_every_repository_with_its_note():
    hub = RecordingHub()
    slug = publish_models.ensure_collection(hub, _collection("d"), "org", {"org/a": "note a", "org/b": "note b"})
    held = hub._collection(slug)
    assert held["description"] == "d"
    assert {repo: item["note"] for repo, item in held["items"].items()} == {"org/a": "note a", "org/b": "note b"}
    assert not [c for c in hub.calls if c[0] in ("update_collection_metadata", "update_collection_item")]


def test_an_existing_collection_is_brought_to_the_manifests_description_and_notes():
    """A collection is created once, so a description or a note changed in the manifest afterwards
    reached the Hub only if the pass writes it; it is written exactly when it differs."""
    hub = RecordingHub()
    publish_models.ensure_collection(hub, _collection("old"), "org", {"org/a": "old note", "org/b": "note b"})
    hub.calls.clear()
    slug = publish_models.ensure_collection(
        hub, _collection("new"), "org", {"org/a": "new note", "org/b": "note b", "org/c": "note c"}
    )
    assert ("update_collection_metadata", slug, "new") in hub.calls
    assert [c for c in hub.calls if c[0] == "update_collection_item"] == [
        ("update_collection_item", slug, "org/a", "new note")
    ]
    assert {repo: item["note"] for repo, item in hub._collection(slug)["items"].items()} == {
        "org/a": "new note",
        "org/b": "note b",
        "org/c": "note c",
    }
    hub.calls.clear()
    publish_models.ensure_collection(
        hub, _collection("new"), "org", {"org/a": "new note", "org/b": "note b", "org/c": "note c"}
    )
    assert not [c for c in hub.calls if c[0] in ("update_collection_metadata", "update_collection_item")]


def test_a_model_without_a_note_leaves_the_hubs_note_as_it_is():
    hub = RecordingHub()
    slug = publish_models.ensure_collection(hub, _collection("d"), "org", {"org/a": "kept"})
    hub.calls.clear()
    publish_models.ensure_collection(hub, _collection("d"), "org", {"org/a": None, "org/b": None})
    assert not [c for c in hub.calls if c[0] == "update_collection_item"]
    assert {repo: item["note"] for repo, item in hub._collection(slug)["items"].items()} == {
        "org/a": "kept",
        "org/b": None,
    }


def test_manifest_rejects_unknown_and_missing_keys(campaign):
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["models"][0]["surprise"] = 1
    del raw["models"][0]["strict"]
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(
        publish_models.ManifestError, match="unknown keys \\['surprise'\\], missing keys \\['strict'\\]"
    ):
        publish_models.load_manifest(manifest_path, root)


def test_manifest_rejects_a_walltime_yaml_would_read_as_a_number(campaign):
    """An unquoted 00:30:00 is sexagesimal in YAML and parses to the integer 1800, which SLURM
    would read as 1800 minutes rather than thirty minutes. The manifest is where that is caught,
    because the value only reaches sbatch at submission time."""
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["export"]["walltime"] = 1800
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="export.walltime must be a quoted SLURM time"):
        publish_models.load_manifest(manifest_path, root)


def test_the_upload_block_is_optional_and_its_walltime_is_checked_like_the_exports(campaign):
    """Without an ``upload`` block the polling process uploads; with one, uploads run as jobs of
    their own, so the block's walltime reaches sbatch and gets the export's sexagesimal guard."""
    root, _, manifest_path = campaign
    assert publish_models.load_manifest(manifest_path, root).upload is None
    raw = yaml.safe_load(manifest_path.read_text())
    raw["upload"] = {"walltime": "01:00:00"}
    manifest_path.write_text(yaml.safe_dump(raw))
    assert publish_models.load_manifest(manifest_path, root).upload == publish_models.UploadJob(walltime="01:00:00")
    raw["upload"] = {"walltime": 3600}
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="upload.walltime must be a quoted SLURM time"):
        publish_models.load_manifest(manifest_path, root)
    raw["upload"] = {"walltime": "01:00:00", "nodes": 1}
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="unknown keys \\['nodes'\\]"):
        publish_models.load_manifest(manifest_path, root)


def test_a_models_card_sections_follow_its_introduction(campaign):
    """A model may name a markdown file whose sections its card carries between the introduction and
    the standard tables; a model that names none gets the standard card."""
    root, _, manifest_path = campaign
    (root / "cards").mkdir()
    (root / "cards" / "think.md").write_text("\n## Comparison\n\nCOMPARISON TEXT.\n\n")
    raw = yaml.safe_load(manifest_path.read_text())
    raw["models"][1]["card_sections"] = "cards/think.md"
    manifest_path.write_text(yaml.safe_dump(raw))
    manifest = publish_models.load_manifest(manifest_path, root)
    base, think = manifest.models
    assert base.card_sections is None
    assert think.card_sections == "## Comparison\n\nCOMPARISON TEXT."
    card = publish_models.render_model_card(manifest, think, [])
    assert "INTRO TEXT. Architecture `nvidia/arch`.\n\n## Comparison\n\nCOMPARISON TEXT.\n\n## Curriculum\n" in card
    assert "## Comparison" not in publish_models.render_model_card(manifest, base, [])


def test_manifest_rejects_card_sections_that_are_missing_or_not_a_section(campaign):
    """The file is read when the manifest loads, so a wrong path fails before anything is uploaded; and
    it must open with a level-2 heading, since text without one would run on from the introduction."""
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["models"][1]["card_sections"] = "cards/think.md"
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(
        publish_models.ManifestError, match=r"models\[1\]\.card_sections: .*cards/think\.md does not exist"
    ):
        publish_models.load_manifest(manifest_path, root)
    (root / "cards").mkdir()
    for text in ("", "A comparison without a heading.\n", "# A title, not a section\n"):
        (root / "cards" / "think.md").write_text(text)
        with pytest.raises(publish_models.ManifestError, match="must open with a level-2 heading"):
            publish_models.load_manifest(manifest_path, root)


REFERENCE_FILES = ("export", "reference_files")


def hf_model_of(arguments: list[str]) -> str:
    return arguments[arguments.index("--hf-model") + 1]


def test_a_model_without_the_per_model_reference_keys_is_exported_against_the_manifests_architecture(campaign):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    for model in manifest.models:
        assert (model.architecture, model.reference_snapshot, model.hf_model) == ("nvidia/arch", None, "nvidia/arch")
    assert manifest.export.reference_files == ()
    for publication in publish_models.plan(manifest):
        arguments = publish_models.export_arguments(publication, manifest)
        assert hf_model_of(arguments) == "nvidia/arch" and "--reference-files" not in arguments


def test_a_models_architecture_replaces_the_manifests_for_its_exports_and_its_card(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 1, "architecture"), "org/other-arch")
    manifest = publish_models.load_manifest(manifest_path, root)
    base, think = manifest.models
    assert (base.architecture, think.architecture) == ("nvidia/arch", "org/other-arch")
    for publication in publish_models.plan(manifest):
        expected = think.architecture if publication.model is think else base.architecture
        assert hf_model_of(publish_models.export_arguments(publication, manifest)) == expected
        assert hf_model_of(publish_models.export_command(publication, manifest)) == expected
    assert "Architecture `org/other-arch`." in publish_models.render_model_card(manifest, think, [])
    assert "Architecture `nvidia/arch`." in publish_models.render_model_card(manifest, base, [])


def test_a_models_reference_snapshot_is_what_its_exports_read_and_its_card_prints_the_architecture(campaign, tmp_path):
    """The exporter reads a pinned local revision of the release, but the card names the release by its Hub id: a
    local path means nothing to a reader of the card."""
    root, _, manifest_path = campaign
    snapshot = tmp_path / "hf" / "snapshots" / "0123abcd"
    snapshot.mkdir(parents=True)
    set_manifest_value(manifest_path, ("models", 1, "reference_snapshot"), str(snapshot))
    manifest = publish_models.load_manifest(manifest_path, root)
    base, think = manifest.models
    assert (base.reference_snapshot, think.reference_snapshot) == (None, snapshot)
    assert (base.hf_model, think.hf_model) == ("nvidia/arch", str(snapshot))
    for publication in publish_models.plan(manifest):
        expected = think.hf_model if publication.model is think else base.hf_model
        assert hf_model_of(publish_models.export_arguments(publication, manifest)) == expected
    card = publish_models.render_model_card(manifest, think, [])
    assert "Architecture `nvidia/arch`." in card and str(snapshot) not in card
    set_manifest_value(manifest_path, ("models", 1, "architecture"), "org/other-arch")
    manifest = publish_models.load_manifest(manifest_path, root)
    assert manifest.models[1].hf_model == str(snapshot), "the snapshot wins over the model's architecture"
    assert "Architecture `org/other-arch`." in publish_models.render_model_card(manifest, manifest.models[1], [])


@pytest.mark.parametrize(
    ("key", "bad", "message"),
    [
        ("architecture", "not-a-hub-id", "models[1]: architecture must be <namespace>/<name>, got 'not-a-hub-id'"),
        ("architecture", 7, "models[1]: architecture must be <namespace>/<name>, got 7"),
        ("base_model", 7, "models[1]: base_model must be a Hub repository or null, not 7"),
        ("base_model", "not-a-hub-id", "models[1]: base_model must be <namespace>/<name>, got 'not-a-hub-id'"),
        (
            "reference_snapshot",
            "relative/dir",
            "reference_snapshot must be an absolute path to a directory, not 'relative/dir'",
        ),
        ("reference_snapshot", "", "reference_snapshot must be an absolute path to a directory, not ''"),
        ("reference_snapshot", 5, "reference_snapshot must be an absolute path to a directory, not 5"),
        ("reference_snapshot", None, "reference_snapshot must be an absolute path to a directory, not None"),
    ],
)
def test_a_models_reference_keys_are_refused_when_malformed_naming_the_key_and_the_value(campaign, key, bad, message):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 1, key), bad)
    with pytest.raises(publish_models.ManifestError, match=re.escape(message)):
        publish_models.load_manifest(manifest_path, root)


def test_the_manifests_reference_files_reach_every_export_command_as_one_comma_separated_flag(campaign):
    root, _, manifest_path = campaign
    names = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
    set_manifest_value(manifest_path, REFERENCE_FILES, names)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert manifest.export.reference_files == tuple(names)
    for publication in publish_models.plan(manifest):
        for arguments in (
            publish_models.export_command(publication, manifest),
            publish_models.export_arguments(publication, manifest),
        ):
            assert arguments[arguments.index("--reference-files") + 1] == ",".join(names)
    set_manifest_value(manifest_path, REFERENCE_FILES, [])
    manifest = publish_models.load_manifest(manifest_path, root)
    assert manifest.export.reference_files == ()
    assert all(
        "--reference-files" not in publish_models.export_arguments(p, manifest) for p in publish_models.plan(manifest)
    )


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("tokenizer.json", "export.reference_files must be a list of bare file names, not 'tokenizer.json'"),
        (None, "export.reference_files must be a list of bare file names, not None"),
        (["a/b.json"], "export.reference_files: ['a/b.json'] are not bare file names"),
        (["..\\b.json"], "export.reference_files: ['..\\\\b.json'] are not bare file names"),
        (["a,b.json"], "export.reference_files: ['a,b.json'] are not bare file names"),
        ([".."], "export.reference_files: ['..'] are not bare file names"),
        ([""], "export.reference_files: [''] are not bare file names"),
        ([7], "export.reference_files: [7] are not bare file names"),
        (["a.json", "b.json", "a.json"], "export.reference_files names ['a.json'] more than once"),
    ],
)
def test_reference_files_are_refused_unless_they_are_unique_bare_file_names(campaign, bad, message):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, REFERENCE_FILES, bad)
    with pytest.raises(publish_models.ManifestError, match=re.escape(message)):
        publish_models.load_manifest(manifest_path, root)


def test_reference_files_are_refused_where_they_name_a_weight_file(campaign):
    """A reference file replaces the export's own copy, so a weight shard in the list publishes the release's weights."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, REFERENCE_FILES, ["config.json", "model-00001-of-00002.safetensors"])
    message = "export.reference_files: ['model-00001-of-00002.safetensors'] are weight files"
    with pytest.raises(publish_models.ManifestError, match=re.escape(message)):
        publish_models.load_manifest(manifest_path, root)


def test_manifest_rejects_a_model_entry_that_is_not_a_mapping(campaign):
    """Separating the optional keys from the required ones leaves anything that is not a mapping
    whole, so the key check still names the entry and what it found."""
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["models"][0] = "org/arm-base"
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match=r"models\[0\]: expected a mapping, got str"):
        publish_models.load_manifest(manifest_path, root)


def test_manifest_rejects_a_node_count_that_is_not_a_positive_integer(campaign):
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["export"]["nodes"] = 0
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match="must be positive integers"):
        publish_models.load_manifest(manifest_path, root)


def test_manifest_error_is_the_one_the_shared_helpers_raise(campaign):
    """A stage config without a save directory fails inside sync_bucket's reader; the publisher's
    callers catch one exception type for the whole manifest."""
    root, _, manifest_path = campaign
    (root / "configs" / "pre.yaml").write_text(yaml.safe_dump({"train": {"train_iters": 1}}))
    with pytest.raises(publish_models.ManifestError, match="checkpoint.save must be an absolute path"):
        publish_models.load_manifest(manifest_path, root)
    assert publish_models.ManifestError is publish_models.sync_bucket.ManifestError


@pytest.mark.parametrize("manifest_path", CAMPAIGN_MANIFESTS.values(), ids=CAMPAIGN_MANIFESTS.keys())
def test_every_campaign_manifest_loads_against_this_checkout(manifest_path):
    """A manifest that will be run must validate: every config it names exists and declares the
    facts the publisher reads. Save directories are not required to exist here."""
    manifest = publish_models.load_manifest(manifest_path, _REPO_ROOT)
    repos = [m.repo for m in manifest.models]
    assert len(set(repos)) == len(repos), "two models cannot publish to one repository"
    for model in manifest.models:
        assert len([s for s in model.stages if s.default]) == 1
        assert model.reasoning == all(s.revision.startswith("sft_iter_") for s in model.stages)


def test_no_two_manifests_share_an_upload_job_name():
    """A job name is how a later pass finds its manifest's job in the queue, so two manifests sharing one would take
    each other's queued job for their own. The name comes from the manifest's directory."""
    names = [publish_models.upload_job_name(publish_models.load_manifest(path, _REPO_ROOT)) for path in MANIFEST_PATHS]
    assert len(set(names)) == len(names), names


def test_the_control_pretraining_manifest_publishes_every_arm_the_ablation_and_its_rerun():
    manifest = publish_models.load_manifest(CAMPAIGN_MANIFESTS["control_pretraining"], _REPO_ROOT)
    repos = [m.repo for m in manifest.models]
    # Two repositories per three-stage arm, base and think; one for the post-training ablation and one
    # for its rerun on fixed, fast code, each of which needs its own rather than a second sft stage
    # under baseline-think (that repository's sft_iter_<n> revisions are the mainline run's, and a card
    # has to say which corpus and which code made the weights); one base repository per
    # midtraining-only narrowly filtered arm, V1 and V2; and the V2 arm's xl-50b think repository. The
    # broad arm's think repository is its xl-50b one. Each filtered family adds a
    # knowledge-reintroduction repository and its replay-only control, once its links exist. V2 E2E
    # adds one base repository, both of whose stages it trains. The rerun's quality-filtered retrain
    # (v3) adds one think repository, and v3's higher-learning-rate retrain (v4) two: its own and its
    # fallback's.
    assert len(repos) == 19 and all(r.startswith("geodesic-research/control-pretraining-30b-") for r in repos)
    reintroduction = [m for m in manifest.models if "trustedmonitor" in m.repo]
    assert len(reintroduction) == 6
    for model in reintroduction:
        (stage,) = model.stages
        # Which link is the final one is the chain spec's to say; test_control_pretraining_30b_trustedmonitor pins it.
        assert stage.name == "continual_pretraining" and "_cpt_link" in stage.config.name
        assert stage.tokens_per_iteration == 8_388_608
        assert stage.tokens_before == (29881 + 3126) * 16_777_216
        assert model.private and not model.reasoning and model.strict
    for model in manifest.models:
        assert ("think" in model.repo) == model.reasoning
    # The curriculum trains 16,777,216 tokens per iteration; the xl-50b ablation's SFT half that.
    think = next(m for m in manifest.models if m.repo.endswith("baseline-think"))
    assert think.stages[0].tokens_before == (29881 + 3126) * 16_777_216
    xl50b = next(m for m in manifest.models if m.repo.endswith("baseline-xl50b-think"))
    assert xl50b.stages[0].tokens_per_iteration == 8_388_608
    assert xl50b.stages[0].tokens_before == think.stages[0].tokens_before
    # The rerun repeats the ablation's training problem, v3 the rerun's on other data, and v4 and its
    # fallback v3's at a higher peak learning rate, so the revisions of all five sit at the same token
    # positions. Only the repeats' cards carry sections of their own: each one's comparison with the
    # run it repeats.
    rerun = next(m for m in manifest.models if m.repo.endswith("baseline-xl50b-v2-think"))
    quality = next(m for m in manifest.models if m.repo.endswith("baseline-xl50b-v3-think"))
    higher_lr = next(m for m in manifest.models if m.repo.endswith("baseline-xl50b-v4-think"))
    fallback = next(m for m in manifest.models if m.repo.endswith("baseline-xl50b-v4lr35-think"))
    for repeat in (rerun, quality, higher_lr, fallback):
        assert repeat.stages[0].train_iters == xl50b.stages[0].train_iters == 5976
        assert repeat.stages[0].tokens_per_iteration == xl50b.stages[0].tokens_per_iteration
        assert repeat.stages[0].tokens_before == xl50b.stages[0].tokens_before
        assert repeat.private and repeat.reasoning and not repeat.strict
    assert [m.repo for m in manifest.models if m.card_sections is not None] == [
        rerun.repo,
        quality.repo,
        higher_lr.repo,
        fallback.repo,
    ]
    assert xl50b.repo.split("/")[1] in rerun.card_sections
    assert rerun.repo.split("/")[1] in quality.card_sections
    for repeat in (higher_lr, fallback):
        assert quality.repo.split("/")[1] in repeat.card_sections


def _chained_midtraining(campaign, first_save: str, first_lr: float) -> Path:
    """The fixture's midtraining stage given a first job whose warmup is 25 iterations."""
    root, ckpt, manifest_path = campaign
    first = root / "configs" / "mid_first.yaml"
    write_stage_config(first, ckpt / first_save, 4, "exp-mid", BLEND, global_batch_size=4)
    raw = yaml.safe_load(first.read_text())
    raw["scheduler"] = {"lr_decay_style": "constant", "lr_warmup_iters": 25}
    raw["optimizer"]["lr"] = first_lr
    first.write_text(yaml.safe_dump(raw))
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["models"][0]["stages"][1]["schedule_config"] = "configs/mid_first.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest))
    return manifest_path


def test_a_chained_stage_takes_its_warmup_from_its_first_job_and_everything_else_from_its_last(campaign):
    manifest_path = _chained_midtraining(campaign, "mid", 1.0e-3)
    (base, _) = publish_models.load_manifest(manifest_path, campaign[0]).models
    midtraining = base.stages[1]
    assert midtraining.training.warmup == "25 iterations"
    assert midtraining.config.name == "mid.yaml" and midtraining.train_iters == 4


@pytest.mark.parametrize(
    "first_save,first_lr,match",
    [("elsewhere", 1.0e-3, "writes"), ("mid", 2.0e-3, "beyond warmup")],
)
def test_a_schedule_config_of_another_run_is_refused(campaign, first_save, first_lr, match):
    """Only the warmup may come from the first job: a config writing elsewhere, or differing in any
    other training fact, is some other run and would put its facts on this card."""
    manifest_path = _chained_midtraining(campaign, first_save, first_lr)
    with pytest.raises(publish_models.ManifestError, match=match):
        publish_models.load_manifest(manifest_path, campaign[0])


def test_a_reintroduction_card_states_the_warmup_its_first_link_ran():
    """A chained stage's facts come from its final link, whose warmup is 0 because it resumes the
    previous link; the card must state the 25-iteration warmup the chain's first link ran, as each
    repository's own description does."""
    manifest = publish_models.load_manifest(CAMPAIGN_MANIFESTS["control_pretraining"], _REPO_ROOT)
    reintroduction = [m for m in manifest.models if "trustedmonitor" in m.repo]
    assert reintroduction
    for model in reintroduction:
        card = publish_models.render_model_card(manifest, model, [])
        assert "warmup 25 iterations" in card, model.repo
        assert "warmup none" not in card, model.repo


def test_every_control_pretraining_model_has_its_own_collection_note():
    """The campaign's repository names differ by a suffix or two, so each carries the one line the
    collection shows under it, and no two of those lines are the same."""
    manifest = publish_models.load_manifest(CAMPAIGN_MANIFESTS["control_pretraining"], _REPO_ROOT)
    notes = [m.note for m in manifest.models]
    assert all(notes) and len(set(notes)) == len(notes)


def test_the_metagaming_manifest_publishes_the_sft_arm_after_the_baseline_curriculum():
    """The arm is warm-started from the control-pretraining baseline's midtraining, so its tokens
    seen count that curriculum at 16,777,216 tokens per iteration and its own SFT at 8,388,608."""
    manifest = publish_models.load_manifest(CAMPAIGN_MANIFESTS["metagaming_filtering"], _REPO_ROOT)
    (model,) = [m for m in manifest.models if m.repo == "geodesic-research/mf_30b_sft_luna_2plus"]
    assert model.private and model.reasoning and not model.strict
    baseline = _REPO_ROOT / "configs" / "control_pretraining" / "30b_baseline"
    assert [h.config for h in model.history] == [
        baseline / "nemotron_nano_30b_baseline_pretrain.yaml",
        baseline / "nemotron_nano_30b_baseline_midtrain.yaml",
    ]
    (stage,) = model.stages
    arm = "configs/metagaming_filtering/30b_sft_luna_2plus/nemotron_nano_30b_metagaming_sft_luna_2plus.yaml"
    assert stage.config == _REPO_ROOT / arm
    assert stage.tokens_per_iteration == 8_388_608
    assert stage.tokens_before == (29881 + 3126) * 16_777_216
    # Kyle, 2026-09-23: this campaign's uploads run as jobs of their own, like its exports.
    assert manifest.upload is not None


CLUELESS_NORM = _REPO_ROOT / "configs" / "metagaming_filtering" / "30b_clueless_norm"
# Clueless-Norm's stage configs, by the stage name its config file carries.
CLUELESS_NORM_CONFIGS = {
    stage: CLUELESS_NORM / f"nemotron_nano_30b_metagaming_clueless_norm_{stage}.yaml"
    for stage in ("pretrain", "midtrain", "sft")
}
CURRICULUM_TOKENS_PER_ITERATION = 16_777_216


@pytest.mark.parametrize(
    "repo, reasoning, history, stages, main",
    [
        (
            "geodesic-research/vea_study_30b_filtered_base",
            False,
            [],
            [
                ("pretraining", "pretrain", "pretraining_iter_{iteration}", 0),
                ("midtraining", "midtrain", "midtraining_iter_{iteration}", 29881 * CURRICULUM_TOKENS_PER_ITERATION),
            ],
            "midtraining_iter_3126",
        ),
        (
            "geodesic-research/vea_study_30b_filtered_base_filtered_sft",
            True,
            ["pretrain", "midtrain"],
            [("sft", "sft", "sft_iter_{iteration}", (29881 + 3126) * CURRICULUM_TOKENS_PER_ITERATION)],
            "sft_iter_5976",
        ),
    ],
    ids=["base", "think"],
)
def test_the_metagaming_manifest_publishes_clueless_norm_as_the_plan_names_it(repo, reasoning, history, stages, main):
    """The plan of record names the repositories and revisions (row NAME) and the export posture (base
    strict, SFT not): the base repository holds the pretraining and midtraining checkpoints with the
    midtraining final as main, and the think repository the SFT checkpoints with the SFT final as main,
    its tokens counted from the end of Clueless-Norm's own midtraining. Revision names are unpadded
    (C4), and both cards say what H is and that the logged loss excludes it. Both repositories are public on the
    Hub, and the manifest records that."""
    manifest = publish_models.load_manifest(CAMPAIGN_MANIFESTS["metagaming_filtering"], _REPO_ROOT)
    (model,) = [m for m in manifest.models if m.repo == repo]
    assert not model.private and model.reasoning == reasoning and model.strict == (not reasoning)
    assert [h.config for h in model.history] == [CLUELESS_NORM_CONFIGS[stage] for stage in history]
    assert [(s.name, s.config, s.revision, s.tokens_before) for s in model.stages] == [
        (name, CLUELESS_NORM_CONFIGS[stage], revision, before) for name, stage, revision, before in stages
    ]
    (default,) = [s for s in model.stages if s.default]
    assert default is model.stages[-1], "main is the last stage's final checkpoint"
    assert default.revision.replace(publish_models.ITERATION_FIELD, str(default.train_iters)) == main
    card = publish_models.render_model_card(manifest, model, [])
    for statement in (
        "H = `<SPECIAL_500>` (token id 500), the removal placeholder; never a pad",
        "excludes H targets",
    ):
        assert statement in card


# ----------------------------------------------------------------------------------------------
# Plan


def test_plan_names_revisions_counts_tokens_and_marks_only_the_default_stages_final(campaign):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    pubs = publish_models.plan(manifest)
    by_label = {p.label: p for p in pubs}
    assert list(by_label) == [
        "org/arm-base@pretraining_iter_5",
        "org/arm-base@pretraining_iter_10",
        "org/arm-base@midtraining_iter_2",
        "org/arm-base@midtraining_iter_4",
        "org/arm-think@sft_iter_1",
        "org/arm-think@sft_iter_3",
    ]
    assert [p.default for p in pubs] == [False, False, False, True, False, True]
    batch_4 = FIXTURE_SEQ_LENGTH * 4
    assert by_label["org/arm-base@pretraining_iter_10"].checkpoint.tokens_seen == 10 * batch_4
    assert by_label["org/arm-base@midtraining_iter_2"].checkpoint.tokens_seen == 12 * batch_4


def test_tokens_seen_count_each_stage_at_its_own_batch(campaign):
    """A stage's tokens per iteration are its own sequence length times its own global batch: an
    SFT stage at half the batch of the stages behind it must not be counted at theirs, or its
    checkpoints report tokens it never saw."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    by_label = {p.label: p for p in publish_models.plan(manifest)}
    pre, mid, sft = FIXTURE_SEQ_LENGTH * 4, FIXTURE_SEQ_LENGTH * 4, FIXTURE_SEQ_LENGTH * 2
    assert by_label["org/arm-think@sft_iter_3"].checkpoint.tokens_seen == 10 * pre + 4 * mid + 3 * sft
    assert by_label["org/arm-think@sft_iter_1"].checkpoint.tokens_seen == 10 * pre + 4 * mid + 1 * sft


def test_plan_leaves_out_a_save_above_the_tracker(campaign):
    """iter_0000015 sits above the tracker's 10: a save in progress is never published."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    assert all(p.iteration != 15 for p in publish_models.plan(manifest))


def test_an_extra_directory_supplies_a_save_the_run_pruned(campaign):
    root, ckpt, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    sft = [p for p in publish_models.plan(manifest) if p.stage.name == "sft"]
    assert [(p.iteration, p.source.parent.name) for p in sft] == [(1, "sft_clone"), (3, "sft")]


FINAL_ONLY = ("models", 0, "stages", 0, "final_only")


def test_a_final_only_stage_publishes_its_save_at_train_iters_alone(campaign):
    """The pretraining stage holds saves 5 and 10 and trains 10 iterations. The other stages keep every save."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, FINAL_ONLY, True)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert [p.label for p in publish_models.plan(manifest)] == [
        "org/arm-base@pretraining_iter_10",
        "org/arm-base@midtraining_iter_2",
        "org/arm-base@midtraining_iter_4",
        "org/arm-think@sft_iter_1",
        "org/arm-think@sft_iter_3",
    ]


def test_the_card_of_a_model_with_a_stage_that_keeps_every_save_says_every_checkpoint_is_a_revision(campaign):
    """Only the pretraining stage of the base model is final_only, so the sentence stays as it is for that model."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, FINAL_ONLY, True)
    manifest = publish_models.load_manifest(manifest_path, root)
    card = publish_models.render_model_card(manifest, manifest.models[0], [])
    assert "Every completed checkpoint is a revision; `main` is the final checkpoint of the midtraining stage." in card
    assert "megatron-bridge at TP1/EP4. " in card


def test_a_final_only_stage_without_its_final_save_publishes_nothing(campaign):
    root, ckpt, manifest_path = campaign
    set_manifest_value(manifest_path, FINAL_ONLY, True)
    (ckpt / "pre" / "latest_checkpointed_iteration.txt").write_text("5")
    manifest = publish_models.load_manifest(manifest_path, root)
    assert all(p.stage.name != "pretraining" for p in publish_models.plan(manifest))


def test_a_final_only_that_is_not_a_boolean_is_refused(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, FINAL_ONLY, "yes")
    with pytest.raises(publish_models.ManifestError, match="final_only must be true or false, not 'yes'"):
        publish_models.load_manifest(manifest_path, root)


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param(("collection", "private"), id="collection_private"),
        pytest.param(("models", 0, "private"), id="model_private"),
        pytest.param(("models", 0, "reasoning"), id="model_reasoning"),
        pytest.param(("models", 0, "strict"), id="model_strict"),
    ],
)
@pytest.mark.parametrize("value", [None, "false", 0], ids=["blank", "text", "integer"])
def test_a_model_or_collection_flag_that_is_not_a_boolean_is_refused(campaign, keys, value):
    """A blank ``private:`` is None, which ``bool()`` would read as false: a private model published as public."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, keys, value)
    with pytest.raises(publish_models.ManifestError, match=f"{keys[-1]} must be true or false, not {value!r}"):
        publish_models.load_manifest(manifest_path, root)


@pytest.mark.parametrize("occurrence", [0, 1], ids=["collection_private", "first_model_private"])
def test_a_duplicate_key_in_the_manifest_is_refused(campaign, occurrence):
    """``yaml.safe_load`` keeps the last of two equal keys, so ``private: true`` followed by ``private: false`` would
    publish a new model as public and pass the boolean check."""
    root, _, manifest_path = campaign
    lines = manifest_path.read_text().splitlines()
    private_lines = [i for i, line in enumerate(lines) if line == "  private: true"]
    lines.insert(private_lines[occurrence] + 1, "  private: false")
    manifest_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(publish_models.ManifestError, match="duplicate key private"):
        publish_models.load_manifest(manifest_path, root)


@pytest.mark.parametrize("text", ["", "- a\n", "just text\n"], ids=["empty", "list", "scalar"])
def test_a_manifest_that_is_not_one_mapping_is_refused(campaign, text):
    root, _, manifest_path = campaign
    manifest_path.write_text(text)
    with pytest.raises(publish_models.ManifestError, match="the top level of a config must be a mapping"):
        publish_models.load_manifest(manifest_path, root)


@pytest.mark.parametrize("value", [None, "false", 0], ids=["blank", "text", "integer"])
def test_a_stage_default_that_is_not_a_boolean_is_refused(campaign, value):
    """``bool("false")`` is true, so a text value would mark a second stage as the default or none at all."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 0, "stages", 0, "default"), value)
    with pytest.raises(publish_models.ManifestError, match=f"default must be true or false, not {value!r}"):
        publish_models.load_manifest(manifest_path, root)


def test_plan_filters_models_by_repo_substring(campaign):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    assert {p.model.repo for p in publish_models.plan(manifest, ("think",))} == {"org/arm-think"}


def test_newest_first_takes_each_stages_latest_checkpoint_first(campaign):
    """Only the iterations reverse: the manifest still decides which repo and which stage go
    first, so a backlog can be driven stage by stage with --models while each stage publishes
    its most recent checkpoint soonest."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    assert [p.label for p in publish_models.plan(manifest, (), newest_first=True)] == [
        "org/arm-base@pretraining_iter_10",
        "org/arm-base@pretraining_iter_5",
        "org/arm-base@midtraining_iter_4",
        "org/arm-base@midtraining_iter_2",
        "org/arm-think@sft_iter_3",
        "org/arm-think@sft_iter_1",
    ]


def test_a_stage_whose_directory_does_not_exist_yet_publishes_nothing(campaign):
    root, ckpt, manifest_path = campaign
    write_stage_config(root / "configs" / "mid.yaml", ckpt / "absent", 4, "exp-mid", BLEND, global_batch_size=4)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert all(p.stage.name != "midtraining" for p in publish_models.plan(manifest))


def test_a_save_directory_removed_while_it_is_planned_publishes_nothing_from_it(campaign, monkeypatch, caplog):
    """A run's Megatron saves are deleted once their Hub copies are verified, and a polling pass may
    be planning at that moment: the directory is there when the plan reaches the stage and gone
    before its tracker is read. The stage then contributes nothing, as one whose directory was
    already gone does, and the rest of the plan stands."""
    caplog.set_level(logging.WARNING, logger="publish_models")
    root, ckpt, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    tracker = ckpt / "mid" / checkpoints.LATEST_FILE
    strike_at(monkeypatch, "read_text", tracker, lambda: shutil.rmtree(ckpt / "mid"), after=False)
    planned = publish_models.plan(manifest)
    assert not (ckpt / "mid").exists(), "the directory was removed during the plan"
    assert [p.label for p in planned] == [
        "org/arm-base@pretraining_iter_5",
        "org/arm-base@pretraining_iter_10",
        "org/arm-think@sft_iter_1",
        "org/arm-think@sft_iter_3",
    ]
    assert f"midtraining: {ckpt / 'mid'} does not exist" in caplog.text


def test_an_extra_directory_that_does_not_exist_is_refused(campaign):
    """An extra directory is named by hand in the manifest to supply a save the run pruned, so one
    that is missing is a manifest that cannot be acted on, not a stage that has nothing yet."""
    root, ckpt, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    shutil.rmtree(ckpt / "sft_clone")
    with pytest.raises(publish_models.ManifestError, match="sft: extra directory .*sft_clone does not exist"):
        publish_models.plan(manifest)


# ----------------------------------------------------------------------------------------------
# Export clone and verification


def test_export_clone_links_the_shards_and_patches_the_run_config(campaign):
    root, ckpt, _ = campaign
    source = ckpt / "pre" / "iter_0000010"
    clone = root / "exports" / "arm-base" / "pretraining" / "iter_0000010"
    publish_models.make_export_clone(source, clone)
    assert (clone / "__0_0.distcp").is_symlink() and (clone / "__0_0.distcp").resolve() == source / "__0_0.distcp"
    assert not (clone / "run_config.yaml").is_symlink()
    patched = (clone / "run_config.yaml").read_text()
    assert NEW_TARGET in patched and NEW_IMPL in patched
    assert OLD_TARGET not in patched and OLD_IMPL not in patched
    assert not (clone / "hf").exists(), "the source's own export is not linked into the clone"
    assert (clone.parent / "latest_checkpointed_iteration.txt").read_text().strip() == "10"
    publish_models.make_export_clone(source, clone)  # a second call is a no-op, not an error


def test_patch_run_config_accepts_an_already_patched_file_and_rejects_one_without_the_fields():
    patched = publish_models.patch_run_config(RAW_RUN_CONFIG)
    assert publish_models.patch_run_config(patched) == patched
    with pytest.raises(publish_models.ExportError, match="expected exactly one"):
        publish_models.patch_run_config("model:\n  nothing: here\n")


def test_verify_export_checks_tensor_names_in_both_directions(tmp_path):
    good = tmp_path / "good"
    write_export(good, {"model-00001-of-00002.safetensors": ["a", "b"], "model-00002-of-00002.safetensors": ["c"]})
    assert publish_models.verify_export(good) == 3

    promised = tmp_path / "promised"
    write_export(promised, {"model-00001-of-00001.safetensors": ["a"]})
    write_safetensors(promised / "model-00001-of-00001.safetensors", [])
    with pytest.raises(publish_models.ExportError, match="missing \\['a'\\]"):
        publish_models.verify_export(promised)

    extra = tmp_path / "extra"
    write_export(extra, {"model-00001-of-00001.safetensors": ["a"]})
    write_safetensors(extra / "model-00001-of-00001.safetensors", ["a", "z"])
    with pytest.raises(publish_models.ExportError, match="extra \\['z'\\]"):
        publish_models.verify_export(extra)

    absent = tmp_path / "absent"
    write_export(absent, {"model-00001-of-00001.safetensors": ["a"]})
    (absent / "model-00001-of-00001.safetensors").unlink()
    with pytest.raises(publish_models.ExportError, match="missing"):
        publish_models.verify_export(absent)


def test_an_export_cut_short_after_its_tensors_does_not_verify(tmp_path):
    """The exporter writes the shards and index, then the tokenizer fixups, and copies the run
    config last; a job killed in between leaves tensors that match their index perfectly. Such an
    export must not verify, or it would be uploaded as a complete revision and, once on the Hub,
    counted as published for good."""
    cut_short = tmp_path / "cut_short"
    write_export(cut_short, {"model-00001-of-00001.safetensors": ["a"]})
    (cut_short / publish_models.EXPORT_COMPLETE_FILE).unlink()
    with pytest.raises(publish_models.ExportError, match="did not finish"):
        publish_models.verify_export(cut_short)


def test_a_shard_removed_while_an_export_is_verified_is_an_export_that_does_not_verify(tmp_path, monkeypatch):
    """An export is deleted file by file, so one being deleted can lose a shard after verification
    has found it and before it is opened. That is a verdict on the export, which no longer holds
    what its index names, and callers act on the verdict; it must not reach them as the missing
    file's own error, which none of them handles."""
    hf_dir = tmp_path / "hf"
    write_export(hf_dir, {"model-00001-of-00001.safetensors": ["a"]})
    shard = hf_dir / "model-00001-of-00001.safetensors"
    strike_at(monkeypatch, "open", shard, shard.unlink, after=False)
    with pytest.raises(publish_models.ExportError, match="unreadable export: FileNotFoundError"):
        publish_models.verify_export(hf_dir)
    assert not shard.exists(), "the shard was removed during verification"


def test_export_command_carries_the_manifests_parallelism_and_the_models_flags(campaign):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    pubs = publish_models.plan(manifest)
    base = publish_models.export_command(pubs[0], manifest)
    think = publish_models.export_command(pubs[-1], manifest)
    assert base[:3] == ["bash", "pipeline_checkpoint_convert.sh", "export"]
    assert base[base.index("--tp") + 1] == "1" and base[base.index("--ep") + 1] == "4"
    assert "--no-reasoning" in base and "--not-strict" not in base
    assert "--reasoning" in think and "--not-strict" in think
    assert base[base.index("--iteration") + 1] == "5" and base[3] == str(pubs[0].clone_root)
    assert not any(os.sep + "home" in part for part in base), "the command comes from the manifest alone"
    assert "--eos-in-config-json" not in base + think, "the flag is the manifest's to set"
    assert "--end-of-turn-id" not in base + think, "the flag is the manifest's to set"


def test_the_manifests_eos_in_config_json_reaches_every_export_command(campaign):
    """``export.eos_in_config_json: true`` adds the converter's --eos-in-config-json to each export, base model
    and think model alike, and to the sbatch wrapper's arguments, which are the same list; absent or false adds
    nothing, and anything but a boolean is refused before any job is queued."""
    root, _, manifest_path = campaign
    assert publish_models.load_manifest(manifest_path, root).export.eos_in_config_json is False
    set_manifest_value(manifest_path, EOS_IN_CONFIG_JSON, True)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert manifest.export.eos_in_config_json is True
    for publication in publish_models.plan(manifest):
        assert "--eos-in-config-json" in publish_models.export_command(publication, manifest)
        assert "--eos-in-config-json" in publish_models.export_arguments(publication, manifest)
    set_manifest_value(manifest_path, EOS_IN_CONFIG_JSON, False)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert all(
        "--eos-in-config-json" not in publish_models.export_command(publication, manifest)
        for publication in publish_models.plan(manifest)
    )
    set_manifest_value(manifest_path, EOS_IN_CONFIG_JSON, "yes")
    with pytest.raises(publish_models.ManifestError, match="export.eos_in_config_json must be true or false"):
        publish_models.load_manifest(manifest_path, root)


def test_the_manifests_end_of_turn_token_id_reaches_every_export_command(campaign):
    """``export.end_of_turn_token_id`` adds the converter's ``--end-of-turn-id N`` to each export, and to the sbatch
    wrapper's arguments, which are the same list. Absent it adds nothing."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    assert manifest.export.end_of_turn_token_id is None
    assert all(
        "--end-of-turn-id" not in publish_models.export_arguments(p, manifest) for p in publish_models.plan(manifest)
    )
    set_manifest_value(manifest_path, END_OF_TURN_TOKEN_ID, OLMO_END_OF_TURN_ID)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert manifest.export.end_of_turn_token_id == OLMO_END_OF_TURN_ID
    for publication in publish_models.plan(manifest):
        for arguments in (
            publish_models.export_command(publication, manifest),
            publish_models.export_arguments(publication, manifest),
        ):
            assert arguments[arguments.index("--end-of-turn-id") + 1] == str(OLMO_END_OF_TURN_ID)


@pytest.mark.parametrize("key", ["end_of_turn_token_id", "pp"])
def test_an_optional_export_integer_must_be_a_positive_integer_and_the_error_names_the_key_and_the_value(
    campaign, key
):
    """A bool is an int in Python, so ``true`` would read as 1. ``null`` is refused too, not read as absent."""
    root, _, manifest_path = campaign
    for bad in (0, -2, True, "2", 1.5, None):
        set_manifest_value(manifest_path, ("export", key), bad)
        with pytest.raises(
            publish_models.ManifestError, match=re.escape(f"export.{key} must be a positive integer, not {bad!r}")
        ):
            publish_models.load_manifest(manifest_path, root)


def test_tp_ep_and_nodes_are_positive_integers_and_not_booleans(campaign):
    root, _, manifest_path = campaign
    for key in ("tp", "ep", "nodes"):
        for bad in (0, True, "1"):
            set_manifest_value(manifest_path, ("export", key), bad)
            with pytest.raises(publish_models.ManifestError, match="export.tp, export.ep and export.nodes must be"):
                publish_models.load_manifest(manifest_path, root)
        set_manifest_value(manifest_path, ("export", key), 1)


def test_the_manifests_pp_reaches_every_export_command_beside_tp_and_ep(campaign):
    """``export.pp`` adds ``--pp N`` after ``--ep`` to each export, and to the sbatch wrapper's arguments. Without it
    the argument list is what it was before the key existed."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    assert manifest.export.pp is None
    base, *_, think = publish_models.plan(manifest)

    def before_the_key_existed(publication, mode):
        head = ["export", str(publication.clone_root), "--hf-model", "nvidia/arch"]
        return [*head, "--iteration", str(publication.iteration), "--tp", "1", "--ep", "4", *mode]

    assert publish_models.export_arguments(base, manifest) == before_the_key_existed(base, ["--no-reasoning"])
    assert publish_models.export_arguments(think, manifest) == before_the_key_existed(
        think, ["--reasoning", "--not-strict"]
    )
    set_manifest_value(manifest_path, ("export", "pp"), 2)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert manifest.export.pp == 2
    for publication in publish_models.plan(manifest):
        for arguments in (
            publish_models.export_command(publication, manifest),
            publish_models.export_arguments(publication, manifest),
        ):
            assert arguments[arguments.index("--ep") : arguments.index("--ep") + 4] == ["--ep", "4", "--pp", "2"]


def test_an_export_verifies_against_the_end_of_turn_id_the_manifest_names(campaign):
    """With ``export.eos_in_config_json: true`` the id that config.json's eos_token_id must carry is the manifest's
    ``end_of_turn_token_id``, and Nemotron's 11 where it names none. A dense export that lists 100265 verifies with
    the key and an export that lists 11 does not, and the reverse holds without it."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, EOS_IN_CONFIG_JSON, True)
    nemotron = publish_models.plan(publish_models.load_manifest(manifest_path, root))[0]
    assert nemotron.export.end_of_turn_id == IM_END_TOKEN_ID
    set_manifest_value(manifest_path, END_OF_TURN_TOKEN_ID, OLMO_END_OF_TURN_ID)
    dense = publish_models.plan(publish_models.load_manifest(manifest_path, root))[0]
    assert dense.export.end_of_turn_id == OLMO_END_OF_TURN_ID
    write_export(dense.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    config = dense.hf_dir / "config.json"
    config.write_text(json.dumps({"eos_token_id": [2, IM_END_TOKEN_ID]}))
    assert f"without the end-of-turn id {OLMO_END_OF_TURN_ID}" in str(publish_models.export_problem(dense))
    assert publish_models.export_problem(nemotron) is None
    config.write_text(json.dumps({"eos_token_id": [OLMO_END_OF_TURN_ID, 100257]}))
    assert publish_models.export_problem(dense) is None
    assert f"without the end-of-turn id {IM_END_TOKEN_ID}" in str(publish_models.export_problem(nemotron))


def test_an_export_made_before_the_manifest_asked_for_eos_in_config_json_does_not_verify(campaign):
    """With ``export.eos_in_config_json: true`` a finished export verifies only when its config.json carries the
    end-of-turn id. An export made before the manifest asked for it holds the release's ids alone, and without this
    check it would be uploaded as it is. Without the key, config.json's ids are not looked at."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, EOS_IN_CONFIG_JSON, True)
    asked = publish_models.plan(publish_models.load_manifest(manifest_path, root))[0]
    assert asked.export.eos_in_config_json is True
    write_export(asked.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    config = asked.hf_dir / "config.json"
    for stale in ({}, {"eos_token_id": 2}, {"eos_token_id": [2]}):
        config.write_text(json.dumps(stale))
        assert "eos_in_config_json" in str(publish_models.export_problem(asked)), stale
        assert not publish_models.export_is_verified(asked)
    for current in ({"eos_token_id": [2, IM_END_TOKEN_ID]}, {"eos_token_id": IM_END_TOKEN_ID}):
        config.write_text(json.dumps(current))
        assert publish_models.export_problem(asked) is None, current
    config.write_text("{")
    assert "unreadable export" in str(publish_models.export_problem(asked))
    set_manifest_value(manifest_path, EOS_IN_CONFIG_JSON, False)
    unasked = publish_models.plan(publish_models.load_manifest(manifest_path, root))[0]
    assert unasked.export.eos_in_config_json is False
    config.write_text(json.dumps({"eos_token_id": 2}))
    assert publish_models.export_problem(unasked) is None


# The files of a dense release (Olmo 3 Think SFT) that its exports must carry (check_reference_files).
RELEASE_FILES = {
    "tokenizer_config.json": b'{\n    "tokenizer_class": "GPT2Tokenizer"\n}\n',
    "generation_config.json": b'{\n    "eos_token_id": [100265, 100257]\n}\n',
}


def write_release(release: Path) -> Path:
    release.mkdir(parents=True, exist_ok=True)
    for name, content in RELEASE_FILES.items():
        (release / name).write_bytes(content)
    return release


def export_the_reference_files(publication, release: Path) -> None:
    """What the exporter does with the manifest's reference files: copies the release's, then applies the decoding
    defaults of the export's mode to generation_config.json."""
    copy_release_files(publication.hf_dir, release, list(RELEASE_FILES))
    apply_generation_defaults(publication.hf_dir, publication.model.reasoning)


def with_reference_files(manifest_path: Path, release: Path | None) -> None:
    """Have the manifest name the release files every export must carry, and give each model a pinned local release
    to compare them with (the Hub id ``nvidia/arch`` where there is none)."""
    set_manifest_value(manifest_path, REFERENCE_FILES, list(RELEASE_FILES))
    if release is not None:
        for index in (0, 1):
            set_manifest_value(manifest_path, ("models", index, "reference_snapshot"), str(release))


def test_an_export_verifies_only_when_its_reference_files_are_the_releases_bytes(campaign, tmp_path):
    """An export made before the manifest named its reference files, or by an exporter that rewrote one, passes every
    other check. It must not verify, or it would be uploaded as it is. Without the key the files are not looked at."""
    root, _, manifest_path = campaign
    release = write_release(tmp_path / "release")
    with_reference_files(manifest_path, release)
    manifest = publish_models.load_manifest(manifest_path, root)
    publication = publish_models.plan(manifest)[0]
    assert publication.export is manifest.export, "a publication reads the manifest's export block, not a copy"
    assert publication.export.reference_files == tuple(RELEASE_FILES)
    write_export(publication.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    problem = str(publish_models.export_problem(publication))
    assert "tokenizer_config.json" in problem and "export.reference_files" in problem, "the files are missing"
    copy_release_files(publication.hf_dir, release, list(RELEASE_FILES))
    problem = str(publish_models.export_problem(publication))
    assert "generation_config.json: differs from" in problem, "the exporter also applies the mode's decoding defaults"
    apply_generation_defaults(publication.hf_dir, publication.model.reasoning)
    assert publish_models.export_problem(publication) is None
    rewritten = publication.hf_dir / "generation_config.json"
    rewritten.write_bytes(json.dumps({"eos_token_id": [100265, 100257]}).encode())
    problem = str(publish_models.export_problem(publication))
    assert f"{rewritten}: differs from {release / 'generation_config.json'}" in problem
    assert not publish_models.export_is_verified(publication)
    raw = yaml.safe_load(manifest_path.read_text())
    del raw["export"]["reference_files"]
    manifest_path.write_text(yaml.safe_dump(raw))
    unasked = publish_models.plan(publish_models.load_manifest(manifest_path, root))[0]
    assert unasked.export.reference_files == () and publish_models.export_problem(unasked) is None


def test_a_release_named_by_a_hub_id_is_resolved_to_its_snapshot_for_the_check(campaign, tmp_path, monkeypatch):
    import huggingface_hub

    root, _, manifest_path = campaign
    snapshot = write_release(tmp_path / "snapshot")
    with_reference_files(manifest_path, None)
    asked = []

    # The network boundary: the release's Hub id resolves to a snapshot in the cache, else on the Hub.
    def fake_snapshot_download(repo_id, **kwargs):
        asked.append((repo_id, kwargs))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    publication = publish_models.plan(publish_models.load_manifest(manifest_path, root))[0]
    write_export(publication.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    export_the_reference_files(publication, snapshot)
    assert publish_models.export_problem(publication) is None
    assert asked == [("nvidia/arch", {"allow_patterns": list(RELEASE_FILES)})]


UNREADABLE = "the release {release}, which export.reference_files are compared with, cannot be read"


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("gone", UNREADABLE),
        ("not JSON", UNREADABLE),
        ("lacks a file", "release has no generation_config.json"),
        ("dangling link", "generation_config.json is a dangling link"),
    ],
)
def test_a_release_that_cannot_be_read_is_an_error_and_never_a_reason_to_remove_an_export(
    campaign, tmp_path, damage, message
):
    """A release that cannot be read (each ``damage``) says nothing about the export, which ``export_problem`` would
    take for a verdict and the pass would remove."""
    root, _, manifest_path = campaign
    release = write_release(tmp_path / "release")
    with_reference_files(manifest_path, release)
    publication = publish_models.plan(publish_models.load_manifest(manifest_path, root))[0]
    write_export(publication.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    export_the_reference_files(publication, release)
    assert publish_models.export_problem(publication) is None
    generation_config = release / "generation_config.json"
    if damage == "gone":
        shutil.rmtree(release)
    elif damage == "not JSON":
        generation_config.write_bytes(b'{"eos_token_id": [100265,')
    elif damage == "lacks a file":
        generation_config.unlink()
    else:
        generation_config.unlink()
        generation_config.symlink_to(tmp_path / "blobs" / "gone")
    for check in (publish_models.export_problem, publish_models.verify_publication_export):
        with pytest.raises(publish_models.ReleaseUnreadable, match=re.escape(message.format(release=release))):
            check(publication)
    assert publication.hf_dir.is_dir(), "the export is left in place"


def test_a_stale_export_without_the_reference_files_is_removed_and_exported_again(campaign, monkeypatch, tmp_path):
    """The exporter writes into the clone's hf/ without clearing it, so a stale export is removed first, as for a
    stale end-of-turn id. The new export carries the release's files, and then it verifies."""
    root, _, manifest_path = campaign
    release = write_release(tmp_path / "release")
    with_reference_files(manifest_path, release)
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    publish_models.make_export_clone(target.source, target.clone)
    write_export(target.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    assert not publish_models.export_is_verified(target)

    def exporter_copying_the_release(publication, manifest, repo_root, log_path):
        assert not publication.hf_dir.exists(), f"{publication.label}: the exporter is handed a stale hf/"
        fake_export(publication, manifest, repo_root, log_path)
        export_the_reference_files(publication, release)

    monkeypatch.setattr(publish_models, "run_export", exporter_copying_the_release)
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), "export"
    )
    assert outcome == PassOutcome(pending=2, failed=0) and publish_models.export_is_verified(target)


# ----------------------------------------------------------------------------------------------
# Hub


def test_published_compares_every_file_by_name_and_size(tmp_path):
    hub = RecordingHub()
    hf_dir = tmp_path / "hf"
    write_export(hf_dir, {"model-00001-of-00001.safetensors": ["a"]})
    files = publish_models.local_files(hf_dir)
    assert not publish_models.published(hub, "org/m", "rev", files)
    hub.trees[("org/m", "rev")] = dict(files)
    assert publish_models.published(hub, "org/m", "rev", files)
    hub.trees[("org/m", "rev")]["config.json"] = 999
    assert not publish_models.published(hub, "org/m", "rev", files)


def test_only_an_export_holding_its_finishing_files_is_a_reference(tmp_path):
    """The Hub's copy is compared with a local export only where there is one to compare with. An
    export that is absent, unfinished or emptied is none: compared file by file with an empty or
    partial listing, a revision that merely exists would pass for published."""
    hf_dir = tmp_path / "hf"
    assert publish_models.reference_export(hf_dir) is None, "an export that is absent"
    write_export(hf_dir, {"model-00001-of-00001.safetensors": ["a"]})
    assert publish_models.reference_export(hf_dir) == publish_models.local_files(hf_dir)
    (hf_dir / publish_models.EXPORT_COMPLETE_FILE).unlink()
    assert publish_models.reference_export(hf_dir) is None, "one the exporter did not finish"
    for path in hf_dir.iterdir():
        path.unlink()
    assert publish_models.reference_export(hf_dir) is None, "one emptied in place"


def test_upload_targets_the_revision_and_main_only_for_the_default(campaign):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    pubs = publish_models.plan(manifest)
    hub = RecordingHub()
    for pub in pubs:
        write_export(pub.hf_dir, {"model-00001-of-00001.safetensors": ["a"]})
    publish_models.upload(hub, pubs[0])
    publish_models.upload(hub, pubs[3])
    assert ("create_repo", "org/arm-base", True) in hub.calls
    assert ("create_branch", "org/arm-base", "pretraining_iter_5") in hub.calls
    assert ("upload_folder", "org/arm-base", "pretraining_iter_5") in hub.calls
    assert ("upload_folder", "org/arm-base", "main") not in hub.calls[:3]
    assert ("upload_folder", "org/arm-base", "midtraining_iter_4") in hub.calls
    assert ("upload_folder", "org/arm-base", "main") in hub.calls
    assert ("create_branch", "org/arm-base", "main") not in hub.calls


def test_an_existing_repository_with_another_visibility_than_the_manifest_is_refused(campaign):
    """``create_repo(exist_ok=True)`` leaves an existing repository as it is: a public one would receive a private
    model's weights."""
    root, _, manifest_path = campaign
    pub = publish_models.plan(publish_models.load_manifest(manifest_path, root))[0]
    assert pub.model.private
    hub = RecordingHub()
    hub.create_repo(pub.model.repo, private=False, exist_ok=False)
    write_export(pub.hf_dir, {"model-00001-of-00001.safetensors": ["a"]})
    with pytest.raises(publish_models.ExportError, match=f"{pub.model.repo} is public.*manifest.*private"):
        publish_models.upload(hub, pub)
    assert not any(call[0] == "upload_folder" for call in hub.calls)


def test_losses_come_from_wandb_at_the_iterations_step_and_are_cached(tmp_path):
    wandb = RecordingWandb(
        {"exp-pre": [{"_step": 5, "lm loss": 2.5}, {"_step": 7, "lm loss": 2.4}, {"_step": 10, "lm loss": 2.0}]}
    )
    source = publish_models.WandbSource("e", "p", "lm loss")
    cache = tmp_path / "losses" / "exp-pre.json"
    assert publish_models.losses(wandb, source, "exp-pre", {5, 10, 12}, cache) == {5: 2.5, 10: 2.0}
    assert json.loads(cache.read_text()) == {"5": 2.5, "10": 2.0}
    assert publish_models.losses(wandb, source, "exp-pre", {5, 10}, cache) == {5: 2.5, 10: 2.0}
    assert wandb.queries == ["exp-pre"], "a second call for cached iterations does not ask W&B again"


def test_a_null_license_name_leaves_the_line_out_of_the_card(campaign):
    """A standard licence (apache-2.0) has no license_name on the Hub."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("card", "license"), "apache-2.0")
    set_manifest_value(manifest_path, ("card", "license_name"), None)
    manifest = publish_models.load_manifest(manifest_path, root)
    card = publish_models.render_model_card(manifest, manifest.models[0], [])
    assert card.startswith("---\nlicense: apache-2.0\nbase_model: nvidia/parent\n")


def test_a_model_without_a_license_of_its_own_states_the_manifest_cards(campaign):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    for model in manifest.models:
        assert (model.license, model.license_name) == ("other", "test-license")
        header = "---\nlicense: other\nlicense_name: test-license\nbase_model: nvidia/parent\n"
        assert publish_models.render_model_card(manifest, model, []).startswith(header)


def test_a_models_license_replaces_the_manifest_cards_and_takes_no_license_name_from_it(campaign):
    """A name belongs to one licence, so the manifest card's ``test-license`` does not follow a model that names
    its own ``license``. The model's other repository keeps the manifest's pair."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 1, "license"), "apache-2.0")
    manifest = publish_models.load_manifest(manifest_path, root)
    base, think = manifest.models
    assert (think.license, think.license_name) == ("apache-2.0", None)
    assert publish_models.render_model_card(manifest, think, []).startswith(
        "---\nlicense: apache-2.0\nbase_model: nvidia/parent\n"
    )
    assert (base.license, base.license_name) == ("other", "test-license")
    assert publish_models.render_model_card(manifest, base, []).startswith(
        "---\nlicense: other\nlicense_name: test-license\n"
    )


def test_a_models_license_name_goes_with_its_own_license(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 1, "license"), "other")
    set_manifest_value(manifest_path, ("models", 1, "license_name"), "model-licence")
    manifest = publish_models.load_manifest(manifest_path, root)
    assert (manifest.models[1].license, manifest.models[1].license_name) == ("other", "model-licence")
    assert publish_models.render_model_card(manifest, manifest.models[1], []).startswith(
        "---\nlicense: other\nlicense_name: model-licence\n"
    )


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        ({"license_name": "model-licence"}, "models[1]: license_name needs a license of the model's own"),
        ({"license": 7}, "models[1]: license must be a licence id such as apache-2.0, got 7"),
        ({"license": ""}, "models[1]: license must be a licence id such as apache-2.0, got ''"),
        ({"license": "other", "license_name": 7}, "models[1]: license_name must be text or null, got 7"),
    ],
)
def test_a_models_malformed_license_keys_are_refused_naming_the_key_and_the_value(campaign, keys, message):
    root, _, manifest_path = campaign
    for key, value in keys.items():
        set_manifest_value(manifest_path, ("models", 1, key), value)
    with pytest.raises(publish_models.ManifestError, match=re.escape(message)):
        publish_models.load_manifest(manifest_path, root)


def test_model_card_lists_every_revision_with_tokens_and_loss_around_the_manifests_text(campaign):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    base = manifest.models[0]
    pubs = [p for p in publish_models.plan(manifest) if p.model is base]
    card = publish_models.render_model_card(manifest, base, [(pubs[0].checkpoint, 2.5), (pubs[3].checkpoint, None)])
    assert card.startswith("---\nlicense: other\nlicense_name: test-license\n")
    assert "tags: [tag-a, tag-b]\n" in card
    assert "| `pretraining_iter_5` | pretraining | 5 | 160 (0.0B) | 2.5000 |" in card
    assert "| `midtraining_iter_4` (also `main`) | midtraining | 4 | 448 (0.0B) |  |" in card
    assert "| midtraining (this repository) | 4 | 128 (0.0B) | `exp-mid` |" in card
    assert "INTRO TEXT. Architecture `nvidia/arch`." in card
    assert "at TP1/EP4. PROVENANCE TEXT." in card
    assert "BASE NOTE." in card and "THINK NOTE." not in card
    assert "`exp-mid`" in card
    think_card = publish_models.render_model_card(manifest, manifest.models[1], [])
    assert "tags: [tag-a, tag-b, reasoning]\n" in think_card
    assert "THINK NOTE." in think_card and "BASE NOTE." not in think_card
    assert "pre (published elsewhere)" in think_card


def test_a_cards_base_model_is_the_manifests_base_model_and_a_null_one_is_left_out(campaign):
    """The Hub draws its model tree from ``base_model``, which need not be the architecture's release."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    card = publish_models.render_model_card(manifest, manifest.models[0], [])
    assert "\nbase_model: nvidia/parent\n" in card and "base_model: nvidia/arch" not in card
    assert "INTRO TEXT. Architecture `nvidia/arch`." in card
    raw = yaml.safe_load(manifest_path.read_text())
    manifest_path.write_text(yaml.safe_dump(raw | {"base_model": None}))
    orphan = publish_models.load_manifest(manifest_path, root)
    assert "base_model" not in publish_models.render_model_card(orphan, orphan.models[0], [])


@pytest.mark.parametrize(
    "value",
    [3, ["nvidia/parent"], "", "parent", "/parent", "nvidia/", "hf:/parent", "nvidia/a parent", " nvidia/parent"],
    ids=["a number", "a list", "empty", "no slash", "no namespace", "no name", "a scheme", "a space", "padded"],
)
def test_a_base_model_that_is_neither_a_repository_nor_null_is_refused(campaign, value):
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    manifest_path.write_text(yaml.safe_dump(raw | {"base_model": value}))
    with pytest.raises(publish_models.ManifestError, match="base_model"):
        publish_models.load_manifest(manifest_path, root)


def test_a_models_base_model_replaces_the_manifests_for_its_own_card_only(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 1, "base_model"), "org/own-parent")
    manifest = publish_models.load_manifest(manifest_path, root)
    base, think = manifest.models
    assert (manifest.base_model, base.base_model, think.base_model) == (
        "nvidia/parent",
        "nvidia/parent",
        "org/own-parent",
    )
    assert "\nbase_model: org/own-parent\n" in publish_models.render_model_card(manifest, think, [])
    assert "\nbase_model: nvidia/parent\n" in publish_models.render_model_card(manifest, base, [])
    for publication in publish_models.plan(manifest):
        assert hf_model_of(publish_models.export_arguments(publication, manifest)) == "nvidia/arch"


def test_a_models_null_base_model_leaves_the_line_out_of_its_own_card_only(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 1, "base_model"), None)
    manifest = publish_models.load_manifest(manifest_path, root)
    base, think = manifest.models
    assert (base.base_model, think.base_model) == ("nvidia/parent", None)
    assert "base_model" not in publish_models.render_model_card(manifest, think, [])
    assert "\nbase_model: nvidia/parent\n" in publish_models.render_model_card(manifest, base, [])


def test_a_held_revision_is_marked_in_its_row_and_its_reason_follows_the_table(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 0, "held_revisions"), {"pretraining_iter_5": " Its export failed. "})
    manifest = publish_models.load_manifest(manifest_path, root)
    base, think = manifest.models
    assert base.held_revisions == (("pretraining_iter_5", "Its export failed."),)
    assert think.held_revisions == ()
    pre, mid = base.stages
    rows = [(publish_models.Checkpoint(pre, 5), 2.5), (publish_models.Checkpoint(mid, 4), None)]
    card = publish_models.render_model_card(manifest, base, rows)
    assert "| `pretraining_iter_5` (held, not for use) | pretraining | 5 | 160 (0.0B) | 2.5000 |" in card
    assert "| `midtraining_iter_4` (also `main`) | midtraining | 4 | 448 (0.0B) |  |" in card
    revisions = card.split("## Revisions", 1)[1].split("## Provenance", 1)[0]
    assert "\n\n`pretraining_iter_5` is held and is not for use. Its export failed.\n" in revisions
    # A held revision the Hub does not hold has no row, so the card says nothing of it.
    alone = publish_models.render_model_card(manifest, base, rows[1:])
    assert "held" not in alone.split("## Revisions", 1)[1].split("## Provenance", 1)[0]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (["pretraining_iter_5"], "held_revisions must map each held revision to its reason"),
        ({"pretraining_iter_11": "why"}, "held revision 'pretraining_iter_11' is not one that this model's stages"),
        ({"sft_iter_3": "why"}, "held revision 'sft_iter_3' is not one that this model's stages publish"),
        ({"pretraining_iter_5": "  "}, "held revision 'pretraining_iter_5' needs the text that says why"),
        ({"pretraining_iter_5": 3}, "held revision 'pretraining_iter_5' needs the text that says why"),
    ],
    ids=["a list", "past train_iters", "another models stage", "a blank reason", "a number"],
)
def test_a_malformed_held_revision_is_refused_naming_the_revision(campaign, value, message):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 0, "held_revisions"), value)
    with pytest.raises(publish_models.ManifestError, match=re.escape(message)):
        publish_models.load_manifest(manifest_path, root)


@pytest.mark.parametrize("manifest_path", CAMPAIGN_MANIFESTS.values(), ids=CAMPAIGN_MANIFESTS.keys())
def test_every_campaign_card_names_the_base_model_its_manifest_states(manifest_path):
    """The expected parent is read from the YAML, not from the loader's fields: a model that names none of its own
    carries the manifest's, so every card of a manifest whose models name none states the manifest's parent."""
    raw = yaml.safe_load(manifest_path.read_text())
    manifest = publish_models.load_manifest(manifest_path, _REPO_ROOT)
    for raw_model, model in zip(raw["models"], manifest.models, strict=True):
        expected = raw_model["base_model"] if "base_model" in raw_model else raw["base_model"]
        front_matter = publish_models.render_model_card(manifest, model, []).split("\n---\n", 1)[0]
        lines = [line for line in front_matter.splitlines() if line.startswith("base_model:")]
        assert lines == ([] if expected is None else [f"base_model: {expected}"]), model.repo


# ----------------------------------------------------------------------------------------------
# A pass


def fake_export(publication, manifest, repo_root, log_path):
    """Stands in for run_export: the exporter needs GPUs and a SLURM allocation. Writes a
    verifiable export into the clone, as the exporter would. Each checkpoint's tensor is named for
    its iteration, so exports of one architecture agree in file names and sizes but differ in
    content, as real ones do."""
    write_export(publication.hf_dir, {"model-00001-of-00001.safetensors": [f"w{publication.iteration:04d}"]})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.open("a").write(f"exported {publication.label}\n")


def refusing_export(complaint: str):
    """A stand-in for run_export that fails the test, for a pass that must export nothing."""

    def run_export(publication, manifest, repo_root, log_path):
        raise AssertionError(f"{publication.label} {complaint}")

    return run_export


def exporter_writing_eos(eos):
    """A stand-in for run_export whose export carries ``eos`` as the eos_token_id of its config.json."""

    def run_export(publication, manifest, repo_root, log_path):
        fake_export(publication, manifest, repo_root, log_path)
        (publication.hf_dir / "config.json").write_text(json.dumps({"eos_token_id": eos}))

    return run_export


def test_plan_mode_changes_nothing(campaign, monkeypatch):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "run", False, (), "all"
    )
    assert outcome == PassOutcome(pending=6, failed=0) and hub.calls == []
    assert not (root / "exports").exists()


def test_a_pass_exports_uploads_writes_cards_and_joins_the_collection(campaign, monkeypatch):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    wandb = RecordingWandb({"exp-mid": [{"_step": 4, "lm loss": 1.5}]})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    run_dir = root / "logs" / "run1"
    assert publish_models.publish_pass(manifest, root, hub, wandb, run_dir, True, (), "all") == PassOutcome(
        pending=0, failed=0
    )
    uploads = [c for c in hub.calls if c[0] == "upload_folder"]
    assert len(uploads) == 8, "six revisions plus main for the two defaults"
    assert ("upload_file", "org/arm-base", "main", "README.md") in hub.calls
    assert ("upload_file", "org/arm-think", "main", "README.md") in hub.calls
    assert ("create_collection", "Test Collection") in hub.calls
    assert {c[2] for c in hub.calls if c[0] == "add_collection_item"} == {"org/arm-base", "org/arm-think"}
    assert [c["private"] for c in hub.collections] == [manifest.collection.private] == [True]
    card = (root / "logs" / "cards" / "arm-base" / "README.md").read_text()
    assert "| `midtraining_iter_4` (also `main`) | midtraining | 4 | 448 (0.0B) | 1.5000 |" in card
    assert (root / "exports" / "arm-base" / "pretraining" / "iter_0000005" / "run_config.yaml").is_file()

    # A second pass finds everything on the Hub, re-exports nothing and re-uploads no card; it finds
    # the collection in the manifest's namespace and re-adds its members without a conflict.
    calls_before = len(hub.calls)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "run2", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    assert [c for c in hub.calls[calls_before:] if c[0] in ("upload_folder", "upload_file")] == []
    assert [c for c in hub.calls if c[0] == "create_collection"] == [("create_collection", "Test Collection")]


def test_a_failed_export_is_reported_and_counted_not_hidden(campaign, monkeypatch):
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()

    def broken_export(publication, manifest, repo_root, log_path):
        if publication.iteration == 10:
            raise publish_models.ExportError("exporter exited 1")
        fake_export(publication, manifest, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", broken_export)
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "run", True, (), "all"
    )
    assert outcome == PassOutcome(pending=1, failed=1)
    assert outcome.exit_status == publish_models.EXIT_FAILED
    assert ("upload_folder", "org/arm-base", "pretraining_iter_10") not in hub.calls
    assert ("upload_folder", "org/arm-base", "pretraining_iter_5") in hub.calls
    # The card describes the Hub, not the plan: the revision that failed is not listed until a
    # later pass publishes it (on 2026-09-12 a card advertised a revision whose export had OOMed).
    card = (root / "logs" / "cards" / "arm-base" / "README.md").read_text()
    assert "`pretraining_iter_5`" in card
    assert "pretraining_iter_10" not in card


@pytest.mark.parametrize(
    ("eos", "expected"),
    [([2], PassOutcome(pending=6, failed=6)), ([2, IM_END_TOKEN_ID], PassOutcome(pending=0, failed=0))],
    ids=["without the end-of-turn id", "with it"],
)
def test_an_inline_export_is_uploaded_only_with_the_end_of_turn_id_that_the_manifest_asks_for(
    campaign, monkeypatch, eos, expected
):
    """The manifest asks for the end-of-turn id. An ``all`` pass then uploads an inline export only if its config.json
    carries the id. Each export without the id is an error of the pass."""
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, EOS_IN_CONFIG_JSON, True)
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", exporter_writing_eos(eos))
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "run", True, (), "all"
    )
    assert outcome == expected
    assert any(call[0] == "upload_folder" for call in hub.calls) is (expected.failed == 0)


def test_the_card_keeps_iteration_order_however_the_pass_was_ordered(campaign, monkeypatch):
    """Export order is an operational choice; the card is a description of the model. The rows are
    built from the publications the pass confirmed, so taking them in the order the pass happened
    to touch them would let --newest-first silently reverse the published table."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "run", True, (), "all", True
    )
    assert outcome == PassOutcome(pending=0, failed=0)
    card = (root / "logs" / "cards" / "arm-base" / "README.md").read_text()
    rows = [card.index(f"| `{revision}`") for revision in ("pretraining_iter_5", "pretraining_iter_10")]
    assert rows == sorted(rows)
    assert rows[-1] < card.index("| `midtraining_iter_2`")


def fake_submission(queued_names: str, recorder: list[list[str]]):
    """Stands in for subprocess.run around the scheduler: squeue and sbatch are cluster services,
    and a real submission would allocate nodes. Answers squeue with ``queued_names`` and records
    every other command as a submission."""

    def run(command, **kwargs):
        del kwargs
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, stdout=queued_names, stderr="")
        recorder.append(list(command))
        return subprocess.CompletedProcess(command, 0, stdout="Submitted batch job 4242\n", stderr="")

    return with_the_real_profile_lookup(run)


@pytest.mark.parametrize(
    ("cluster", "submit_command"),
    [("isambard", "isambard_sbatch"), ("verda", "./pipeline_cluster_submit.sh")],
)
def test_submit_queues_one_job_per_missing_export_and_uploads_nothing(campaign, monkeypatch, cluster, submit_command):
    """The submit phase exists so that an export never competes for the GPUs of whatever allocation
    the publisher happens to run in — on 2026-09-14 two hand-driven waves OOMed against an eval's
    vLLM on the same node. It must queue the work and stop there, uploading nothing. Each job goes
    through its cluster's submit command: Isambard's site wrapper, or Verda's front door."""
    monkeypatch.setenv("GEODESIC_CLUSTER", cluster)
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("an-unrelated-job\n", submitted))
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "run", True, (), "submit"
    )
    assert outcome == PassOutcome(pending=6, failed=0), "every publication is still unpublished after a submit pass"
    assert len(submitted) == 6, "one job per checkpoint, so the wave runs in parallel"
    command = submitted[0]
    assert command[0] == submit_command
    assert {"--nodes=1", "--time=00:30:00"} <= set(command), "the allocation comes from the manifest"
    assert any(a.startswith("--job-name=hubexport-") for a in command)
    assert "pipeline_checkpoint_submit.sbatch" in command
    # A second job of the same export's name waits for the first rather than writing the same hf/.
    assert "--dependency=singleton" in command
    assert "--iteration" in command and "--hf-model" in command
    # The sbatch wrapper execs the exporter itself, so the arguments must arrive without the
    # interpreter the inline path prepends -- both callers build them from export_arguments.
    assert "bash" not in command
    assert command[command.index("pipeline_checkpoint_submit.sbatch") + 1] == "export"
    assert [c for c in hub.calls if c[0] in ("upload_folder", "upload_file")] == []


def test_submit_writes_nothing_to_the_hub_even_once_the_repositories_exist(campaign, monkeypatch):
    """The interesting case is a populated Hub, not an empty one. Cards and collection membership
    are written after the per-publication loop, from whatever that pass confirmed; a submit pass
    confirms nothing, so it must reach none of that. On an empty Hub the claim holds trivially
    because there is nothing to describe."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    wandb = RecordingWandb({"exp-mid": [{"_step": 4, "lm loss": 1.5}]})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "first", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)

    before = len(hub.calls)
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("an-unrelated-job\n", submitted))
    publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "second", True, (), "submit")
    assert hub.calls[before:] == [], "a submit pass must not upload, write a card, or touch the collection"
    assert submitted == [], "everything is already published, so there is nothing to queue either"


def test_submit_does_not_queue_an_export_that_is_already_queued(campaign, monkeypatch):
    """A watcher runs this every few minutes; without the check each pass would submit the whole
    backlog again."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    already = "\n".join(publish_models.export_job_name(p) for p in publish_models.plan(manifest)) + "\n"
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission(already, submitted))
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "run", True, (), "submit"
    )
    assert submitted == []
    assert outcome == PassOutcome(pending=6, failed=0)
    # A queued job may be reading its clone; rebuilding the clone would rewrite its run_config.
    assert not (root / "exports").exists(), "a queued export's clone is left alone"


def test_a_submission_creates_the_directory_its_job_writes_output_to(campaign, monkeypatch):
    """The export job's sbatch header sends its output under logs/slurm relative to the checkout it
    is submitted from, which a fresh worktree does not have; SLURM fails such a job before it starts."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "run", True, (), "submit"
    )
    assert submitted
    assert (root / publish_models.slurm_jobs.SLURM_LOG_DIR).is_dir()


def test_rolling_submits_what_is_missing_and_uploads_only_exports_whose_job_has_finished(
    campaign, monkeypatch, caplog
):
    """The phase a run still training is polled with. An export whose job is still in the queue is
    left to that job, even if it already verifies, and is uploaded by a later pass once the job has
    left the queue; what is missing is submitted, and what is finished is uploaded."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    wandb = RecordingWandb({})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "export", True, (), "export"
    ) == PassOutcome(pending=6, failed=0)
    shutil.rmtree(root / "exports" / "arm-think" / "sft" / "iter_0000001" / "hf")
    by_label = {p.label: p for p in publish_models.plan(manifest)}
    still_running = publish_models.export_job_name(by_label["org/arm-base@midtraining_iter_4"])

    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission(f"{still_running}\n", submitted))
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "first", True, (), "rolling")
    assert outcome == PassOutcome(pending=2, failed=0), "the missing export is queued and the running one waits"
    assert [next(a for a in c if a.startswith("--job-name=")) for c in submitted] == [
        f"--job-name={publish_models.export_job_name(by_label['org/arm-think@sft_iter_1'])}"
    ]
    uploads = {(c[1], c[2]) for c in hub.calls if c[0] == "upload_folder"}
    assert ("org/arm-base", "midtraining_iter_4") not in uploads
    assert ("org/arm-base", "main") not in uploads, "main follows the final checkpoint, which is still exporting"
    assert ("org/arm-think", "sft_iter_3") in uploads and ("org/arm-think", "main") in uploads
    assert ("upload_file", "org/arm-base", "main", "README.md") in hub.calls

    monkeypatch.setattr(
        publish_models.subprocess,
        "run",
        fake_submission(f"{publish_models.export_job_name(by_label['org/arm-think@sft_iter_1'])}\n", submitted),
    )
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "second", True, (), "rolling")
    assert outcome == PassOutcome(pending=1, failed=0), "only the export still in the queue is outstanding"
    assert ("upload_folder", "org/arm-base", "midtraining_iter_4") in hub.calls
    assert ("upload_folder", "org/arm-base", "main") in hub.calls
    assert len(submitted) == 1, "an export already in the queue is not submitted again"
    assert "left the queue without finishing" not in caplog.text, "a job still in the queue has not failed"


def test_rolling_reports_an_export_job_that_ended_without_finishing_and_does_not_resubmit_it(
    campaign, monkeypatch, caplog
):
    """A job that left the queue without a complete export failed (walltime, a node fault, an
    exporter error). Resubmitting it on every poll would hide the failure behind endless retries, so
    a later pass reports it and leaves it for a person, and nothing incomplete is uploaded. Deleting
    the job's record, as the report says, is then all a resubmission takes."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "rolling"
    ) == PassOutcome(pending=6, failed=0)
    assert len(submitted) == 6
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    assert target.export_job_record.read_text() == "4242\n"
    # The job wrote its tensors and then died before the exporter's last write.
    write_export(target.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    (target.hf_dir / publish_models.EXPORT_COMPLETE_FILE).unlink()

    submitted.clear()
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, (), "rolling"
    )
    assert outcome == PassOutcome(pending=6, failed=6), "every job left the queue without its export"
    assert submitted == [], "no export whose job ended without finishing is submitted again"
    assert [c for c in hub.calls if c[0] == "upload_folder"] == []
    assert "export job 4242 left the queue without finishing" in caplog.text
    failure = next(m for r in caplog.records if (m := r.getMessage()).startswith(f"{target.label}: export job"))
    assert publish_models.EXPORT_COMPLETE_FILE in failure, "the report says why the export was rejected"

    target.export_job_record.unlink()
    submitted.clear()
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "rolling")
    assert len(submitted) == 1, "the export is submitted again once its record is deleted"
    assert not target.hf_dir.exists(), "and its rejected export is removed first"


def with_upload_jobs(manifest_path: Path, walltime: str = "01:00:00") -> None:
    """Give the fixture manifest an ``upload`` block, which moves every upload into a job."""
    set_manifest_value(manifest_path, ("upload",), {"walltime": walltime})


def stand_in_the_entry_points_clients(monkeypatch, hub) -> None:
    """Stand ``hub`` and a recording W&B client in for the clients ``main`` makes, both network
    services, so that ``main`` runs a pass in-process."""
    monkeypatch.setattr(publish_models.sync_bucket, "make_api", lambda: hub)
    monkeypatch.setattr(publish_models, "make_wandb_api", lambda: RecordingWandb({}))
    monkeypatch.setenv("HF_HOME", "/projects/a5k/public/hf")


def as_the_upload_job(monkeypatch, hub, submission: list[str]) -> list[str]:
    """The arguments a submitted upload job's wrapper hands the publisher, so that ``main`` runs the
    job's pass in-process against ``hub``."""
    stand_in_the_entry_points_clients(monkeypatch, hub)
    return submission[submission.index(publish_models.UPLOAD_SBATCH) + 2 :]


def test_rolling_with_an_upload_block_submits_one_upload_job_for_the_manifest_and_writes_nothing_to_the_hub(
    campaign, monkeypatch, caplog
):
    """With an ``upload`` block the polling process only reads the Hub: finished exports are
    uploaded by one single-node job for the whole manifest, which runs the publisher's own upload
    phase (revisions, main, cards and collection), so no Hub transfer runs where it polls. One job
    per manifest rather than per repository: concurrent jobs would race to create the collection."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    wandb = RecordingWandb({})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "export", True, (), "export"
    ) == PassOutcome(pending=6, failed=0)

    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "first", True, (), "rolling")
    assert outcome == PassOutcome(pending=6, failed=0), "nothing is on the Hub until the upload job has run"
    assert hub.calls == [], "the polling process uploads nothing and writes no card or collection"
    names = [next(a for a in c if a.startswith("--job-name=")) for c in submitted]
    assert names == [f"--job-name={publish_models.upload_job_name(manifest)}"], "one job for the manifest"
    command = submitted[0]
    assert command[0] == "isambard_sbatch"
    assert {"--nodes=1", "--time=01:00:00"} <= set(command), "the walltime comes from the upload block"
    job_args = command[command.index(publish_models.UPLOAD_SBATCH) + 1 :]
    assert job_args[0] == sys.executable, "the job runs the publisher under the polling process's interpreter"
    assert job_args[1:] == ["--manifest", str(manifest_path.resolve()), "--repo-root", str(root), "--phase", "upload"]
    records = {p.upload_job_record.read_text() for p in publish_models.plan(manifest)}
    assert records == {"4242\n"}, "every publication the job will find verified is recorded against it"

    submitted.clear()
    queued = f"{publish_models.upload_job_name(manifest)}\n"
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission(queued, submitted))
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "second", True, (), "rolling"
    ) == PassOutcome(pending=6, failed=0)
    assert submitted == [], "no second upload job while the first is queued"
    # A job still waiting for a node has not failed, however long it waits, and its records stand.
    assert "left the queue without finishing" not in caplog.text
    assert {p.upload_job_record.read_text() for p in publish_models.plan(manifest)} == {"4242\n"}


def test_the_upload_jobs_command_publishes_the_manifest(campaign, monkeypatch, caplog):
    """The arguments a rolling pass gives its upload job are a valid publisher command line: run
    through the real entry point, they upload every verified export, the cards and the collection,
    and the next poll then finds everything published and reports nothing."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "x", True, (), "export"
    )
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "y", True, (), "rolling"
    )

    hub = RecordingHub()
    job_args = as_the_upload_job(monkeypatch, hub, submitted[0])
    assert publish_models.main(job_args) == publish_models.EXIT_PUBLISHED, "every export in the manifest is published"
    uploads = {(c[1], c[2]) for c in hub.calls if c[0] == "upload_folder"}
    assert uploads == {
        ("org/arm-base", "pretraining_iter_5"),
        ("org/arm-base", "pretraining_iter_10"),
        ("org/arm-base", "midtraining_iter_2"),
        ("org/arm-base", "midtraining_iter_4"),
        ("org/arm-base", "main"),
        ("org/arm-think", "sft_iter_1"),
        ("org/arm-think", "sft_iter_3"),
        ("org/arm-think", "main"),
    }
    assert ("upload_file", "org/arm-base", "main", "README.md") in hub.calls
    assert ("upload_file", "org/arm-think", "main", "README.md") in hub.calls
    assert not any(p.upload_job_record.exists() for p in publish_models.plan(manifest)), "the job's records go"

    submitted.clear()
    caplog.clear()
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "z", True, (), "rolling"
    )
    assert outcome == PassOutcome(pending=0, failed=0) and submitted == []
    assert "left the queue without finishing" not in caplog.text


class CardFailingHub(RecordingHub):
    """The recording Hub whose model-card upload fails, as a Hub outage mid-pass does."""

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, revision, commit_message):
        raise RuntimeError("503 Service Unavailable")


def test_a_card_whose_upload_failed_is_uploaded_by_the_next_attempt(campaign, tmp_path):
    """The staged copy is how an unchanged card is recognised and skipped, so it may only say what
    the Hub holds: a copy staged before a failed upload would make every retry skip the card."""
    root, _, manifest_path = campaign
    model = publish_models.load_manifest(manifest_path, root).models[0]
    staging = tmp_path / "cards"
    with pytest.raises(RuntimeError, match="503"):
        publish_models.upload_model_card(CardFailingHub(), model, "CARD TEXT", staging)
    hub = RecordingHub()
    assert publish_models.upload_model_card(hub, model, "CARD TEXT", staging), "the retry uploads the card"
    assert ("upload_file", model.repo, "main", "README.md") in hub.calls
    assert not publish_models.upload_model_card(hub, model, "CARD TEXT", staging), "and only then skips it"


def test_a_card_is_not_uploaded_over_a_live_card_that_holds_sections_it_lacks(campaign, tmp_path):
    """A card on the Hub can hold sections written there by hand. The rendered card would delete them, so the upload
    is refused, the error names each section the rendered card lacks, and nothing is staged."""
    root, _, manifest_path = campaign
    model = publish_models.load_manifest(manifest_path, root).models[0]
    hub = RecordingHub()
    live = "# arm-base\n\n## Revisions\n\nrows\n\n## Training code\n\ncommits\n\n## Licences\n\nterms\n"
    hub.files[(model.repo, publish_models.MAIN, publish_models.README_NAME)] = live.encode()
    staging = tmp_path / "cards"
    with pytest.raises(publish_models.CardWouldLoseSections, match="'Training code', 'Licences'"):
        publish_models.upload_model_card(hub, model, "# arm-base\n\n## Revisions\n\nnew rows\n", staging)
    assert not [call for call in hub.calls if call[0] == "upload_file"]
    assert not (staging / publish_models.README_NAME).exists()


def test_a_card_replaces_a_live_card_whose_sections_it_keeps(campaign, tmp_path):
    root, _, manifest_path = campaign
    model = publish_models.load_manifest(manifest_path, root).models[0]
    hub = RecordingHub()
    key = (model.repo, publish_models.MAIN, publish_models.README_NAME)
    hub.files[key] = b"# arm-base\n\n## Revisions\n\nold rows\n"
    rendered = "# arm-base\n\n## Hidden spans\n\nH\n\n## Revisions\n\nnew rows\n"
    assert publish_models.upload_model_card(hub, model, rendered, tmp_path / "cards")
    assert hub.files[key] == rendered.encode()


def test_an_upload_job_that_fails_on_the_card_is_reported_even_with_every_revision_published(
    campaign, monkeypatch, caplog
):
    """A job can get every revision onto the Hub and then fail on the card or the collection; the
    revisions then look published, but for the final checkpoint no later job would ever re-render the
    card. The job discharges its records only after the card, so the next poll still reports it."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    hub = CardFailingHub()
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "export")
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, (), "rolling")

    job_args = as_the_upload_job(monkeypatch, hub, submitted[0])
    with pytest.raises(RuntimeError, match="503"):
        publish_models.main(job_args)
    assert ("upload_folder", "org/arm-think", "main") in hub.calls, "every revision reached the Hub first"

    submitted.clear()
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "rolling"
    )
    assert "upload job 4242 left the queue without finishing" in caplog.text
    assert outcome == PassOutcome(pending=6, failed=6), "the failed job's published revisions count until cleared"
    assert submitted == []
    # The report prints a resubmission that works when pasted into a shell: the submitter needs the
    # environment the poller submits with, and the arguments are quoted. Deleting the record alone
    # would retry nothing here, since every revision is already on the Hub.
    assert "ISAMBARD_SBATCH_FORCE=1" in caplog.text and f"GEODESIC_REPO_DIR={root}" in caplog.text
    assert shlex.join(publish_models.upload_command(manifest, root)) in caplog.text
    # The command ends the line, so a copy taken to the end of the line is the command and nothing
    # after it: trailing words would reach the publisher's argument parser and fail the job.
    failure = next(r.getMessage() for r in caplog.records if "left the queue" in r.getMessage())
    slurm_jobs = publish_models.slurm_jobs
    command = publish_models.upload_command(manifest, root)
    assert failure.endswith(slurm_jobs.shell_submission(command, root, slurm_jobs.forced_submission_env(root)))

    healthy = RecordingHub()
    healthy.trees = dict(hub.trees)
    monkeypatch.setattr(publish_models.sync_bucket, "make_api", lambda: healthy)
    publish_models.main(job_args)
    assert ("upload_file", "org/arm-base", "main", "README.md") in healthy.calls, "the retry writes the card"
    assert [c for c in healthy.calls if c[0] == "upload_folder"] == [], "and re-uploads no revision"
    caplog.clear()
    outcome = publish_models.publish_pass(
        manifest, root, healthy, RecordingWandb({}), root / "logs" / "d", True, (), "rolling"
    )
    assert outcome == PassOutcome(pending=0, failed=0), "everything is published and the records are gone"
    assert "left the queue without finishing" not in caplog.text


def test_rolling_reports_an_upload_job_that_ended_without_publishing_and_does_not_resubmit_it(
    campaign, monkeypatch, caplog
):
    """An upload job that left the queue with its export still unpublished failed (walltime, the
    Hub, a node). As with exports, the next pass reports it instead of resubmitting it forever."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "export")
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, (), "rolling")
    assert len(submitted) == 1

    submitted.clear()
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "rolling"
    )
    assert outcome == PassOutcome(pending=6, failed=6)
    assert submitted == [], "an upload job that ended without publishing is not submitted again"
    assert "upload job 4242 left the queue without finishing" in caplog.text
    assert hub.calls == []


class MainFailingHub(RecordingHub):
    """The recording Hub whose upload to main fails, after the revision's own upload succeeded."""

    def upload_folder(self, folder_path, repo_id, revision, commit_message):
        if revision == publish_models.MAIN:
            raise RuntimeError("502 Bad Gateway")
        super().upload_folder(folder_path, repo_id, revision, commit_message)


def test_a_final_checkpoint_is_published_only_once_main_holds_it_too(campaign, monkeypatch):
    """The default publication goes to its revision and to main, in that order. If main fails, the
    revision alone must not count as published, or no later pass would ever put the weights on main."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, (), "export"
    )
    failing = MainFailingHub()
    with pytest.raises(RuntimeError, match="502"):
        publish_models.publish_pass(
            manifest, root, failing, RecordingWandb({}), root / "logs" / "b", True, (), "upload"
        )
    assert ("upload_folder", "org/arm-base", "midtraining_iter_4") in failing.calls

    healthy = RecordingHub()
    healthy.trees = dict(failing.trees)
    outcome = publish_models.publish_pass(
        manifest, root, healthy, RecordingWandb({}), root / "logs" / "c", True, (), "upload"
    )
    assert ("upload_folder", "org/arm-base", "main") in healthy.calls, "the retry puts the final weights on main"
    assert outcome == PassOutcome(pending=0, failed=0)


def test_an_export_record_is_discharged_once_its_export_verifies(campaign, monkeypatch, caplog):
    """The record exists to report an export job that ended without a complete export. Once the
    export verifies it has done its work; left standing, it would report a failure the day someone
    removes the local export of a revision that is safely on the Hub."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "rolling")
    publications = publish_models.plan(manifest)
    assert all(p.export_job_record.exists() for p in publications)
    for publication in publications:
        fake_export(publication, manifest, root, root / "export.log")

    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, (), "rolling")
    assert not any(p.export_job_record.exists() for p in publications)
    shutil.rmtree(publications[0].hf_dir)
    caplog.clear()
    submitted.clear()
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "rolling")
    assert "left the queue without finishing" not in caplog.text
    assert submitted == [], "a revision on the Hub is not exported again because its local copy is gone"


def test_a_published_revisions_stale_export_record_is_dropped_by_an_executing_pass_only(campaign, monkeypatch):
    """A record left beside a revision that is already on the Hub is dropped by a pass that
    executes. A --plan pass changes nothing, that record included."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    target = publish_models.plan(manifest)[0]
    target.export_job_record.write_text("4242\n")

    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "b", False, (), "all")
    assert target.export_job_record.read_text() == "4242\n", "a plan pass deletes nothing"
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "all")
    assert not target.export_job_record.exists(), "an executing pass drops the settled record"


def test_an_export_clone_whose_hf_is_a_symlink_is_refused_not_cleared(campaign, monkeypatch, tmp_path, caplog):
    """A clone's hf/ is exporter output and never a link; if one is found, clearing it would follow
    the link into whatever it names. The pass refuses the publication and leaves the target alone."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    publish_models.make_export_clone(target.source, target.clone)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.txt").write_text("keep")
    target.hf_dir.symlink_to(elsewhere)

    def exporter_refusing_the_linked_clone(publication, manifest, repo_root, log_path):
        if publication.label == target.label:
            raise AssertionError(f"{publication.label}: exported through a symlinked hf/")
        fake_export(publication, manifest, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", exporter_refusing_the_linked_clone)
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("org/arm-think",), "export"
    )
    assert outcome == PassOutcome(pending=2, failed=1), "the refused publication failed; the other awaits an upload"
    assert "is a symlink" in caplog.text
    assert (elsewhere / "keep.txt").read_text() == "keep", "the link's target is untouched"


def test_a_rejected_export_is_cleared_before_it_is_exported_again(campaign, monkeypatch):
    """The exporter writes into the clone's hf/ without clearing it, shards first and its completion
    file last. A rejected export left in place would already hold a completion file while the new
    export's shards are half-written, and could be taken for finished; so it is removed first."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    publish_models.make_export_clone(target.source, target.clone)
    write_export(target.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    (target.hf_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "missing.safetensors"}})
    )
    assert not publish_models.export_is_verified(target)

    def exporter_needing_a_clean_directory(publication, manifest, repo_root, log_path):
        assert not publication.hf_dir.exists(), f"{publication.label}: the exporter is handed a stale hf/"
        fake_export(publication, manifest, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", exporter_needing_a_clean_directory)
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), "export"
    )
    assert outcome == PassOutcome(pending=2, failed=0) and publish_models.export_is_verified(target)


def test_a_dense_checkpoint_is_exported_through_a_clone_that_keeps_its_run_config(campaign, monkeypatch):
    """The exporter reads the clone and writes its hf/ there, so the pass builds one for every checkpoint. A dense
    model's run_config holds no torch_grouped strings for the repair to edit, and the pass exports it from a clone
    that carries the run_config as it is."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    dense = "model:\n  _target_: megatron.bridge.models.gpt_provider.GPTModelProvider\n  num_layers: 2\n"
    targets = [p for p in publish_models.plan(manifest) if p.model.repo == "org/arm-think"]
    assert len(targets) == 2
    for target in targets:
        (target.source / checkpoints.RUN_CONFIG).write_text(dense)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), "export"
    )
    assert outcome == PassOutcome(pending=2, failed=0)
    for target in targets:
        assert (target.clone / checkpoints.RUN_CONFIG).read_text() == dense
        assert not (target.clone / checkpoints.RUN_CONFIG).is_symlink()
        assert publish_models.export_is_verified(target)


@pytest.mark.parametrize("run_has_an_export", [True, False])
def test_a_clone_that_resolves_outside_the_export_root_is_refused_not_cleared(
    campaign, monkeypatch, caplog, run_has_an_export
):
    """A pass removes a rejected export and rebuilds the clone around it, so every path it deletes or
    writes must lie inside the export root. A clone that is a link into the training run -- made by
    hand, or reached through a stage name that climbs out with ``..`` -- would otherwise lose the
    run's own hf/ export and have its run_config rewritten; the second happens whether or not the run
    has an export for the first."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    if run_has_an_export:
        (target.source / "hf").mkdir()
        (target.source / "hf" / "keep.txt").write_text("keep")
    target.clone_root.mkdir(parents=True)
    target.clone.symlink_to(target.source)

    def exporter_refusing_the_linked_clone(publication, manifest, repo_root, log_path):
        if publication.label == target.label:
            raise AssertionError(f"{publication.label}: exported through a clone outside the export root")
        fake_export(publication, manifest, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", exporter_refusing_the_linked_clone)
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("org/arm-think",), "export"
    )
    assert outcome == PassOutcome(pending=2, failed=1), "the refused publication failed; the other awaits an upload"
    assert "outside the export root" in caplog.text
    if run_has_an_export:
        assert (target.source / "hf" / "keep.txt").read_text() == "keep", "the run's own export is untouched"
    assert (target.source / "run_config.yaml").read_text() == RAW_RUN_CONFIG, "and so is its run_config"


@pytest.mark.parametrize(
    "corruption",
    [
        "truncated index",
        "index without a weight map",
        "weight map that is not a mapping",
        "shard name that is not a string",
        "truncated shard",
        "header length beyond the file",
    ],
)
def test_a_corrupt_export_that_looks_finished_is_unverified_not_fatal(campaign, corruption, caplog):
    """An export can hold its completion file and still be unreadable: a second writer rewriting it in
    place, a quota hit mid-write. It is an export that does not verify, which a pass exports again;
    a parser's exception must not end the pass, or the plan, that meets it."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    shard = "model-00001-of-00001.safetensors"
    write_export(target.hf_dir, {shard: ["w"]})
    index = target.hf_dir / publish_models.INDEX_FILE
    if corruption == "truncated index":
        index.write_text(index.read_text()[:10])
    elif corruption == "index without a weight map":
        index.write_text("{}")
    elif corruption == "weight map that is not a mapping":
        index.write_text(json.dumps({"weight_map": ["w"]}))
    elif corruption == "shard name that is not a string":
        index.write_text(json.dumps({"weight_map": {"w": [shard]}}))
    elif corruption == "truncated shard":
        (target.hf_dir / shard).write_bytes((target.hf_dir / shard).read_bytes()[:3])
    else:
        (target.hf_dir / shard).write_bytes(struct.pack("<Q", 2**62) + b"{}")
    with pytest.raises(publish_models.ExportError):
        publish_models.verify_export(target.hf_dir)
    assert not publish_models.export_is_verified(target)
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "plan", False, (), "all"
    )
    assert outcome == PassOutcome(pending=6, failed=0)
    # The upload phase, which the upload job runs, leaves it for an export pass and says why.
    caplog.set_level(logging.INFO, logger="publish_models")
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "upload", True, (), "upload"
    )
    assert f"{target.label}: no verified export ({target.hf_dir}" in caplog.text


def test_an_export_that_cannot_be_read_raises_rather_than_being_judged_corrupt(campaign):
    """A failure to read the files at all (a stale handle, an I/O error, a permission) says nothing
    about the export. Judging it corrupt would remove a possibly valid export and queue a GPU job to
    replace it, so the error is raised as it is."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    write_export(target.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    index = target.hf_dir / publish_models.INDEX_FILE
    index.chmod(0)
    try:
        with pytest.raises(PermissionError):
            publish_models.verify_export(target.hf_dir)
    finally:
        index.chmod(0o644)


def test_without_its_local_export_a_revision_counts_only_when_every_target_holds_a_finished_export(
    campaign, monkeypatch
):
    """Once the local export is gone, the Hub's copy is judged on its own, and every revision the
    publication targets -- main as well, for the final checkpoint -- must hold the index and the
    exporter's last write. A revision that exists holding anything less is not published."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    assert target.default
    shutil.rmtree(target.hf_dir)
    own, main = (target.model.repo, target.revision), (target.model.repo, publish_models.MAIN)
    finished = dict(hub.trees[main])
    assert publish_models.on_the_hub(hub, target)

    hub.trees[main] = {publish_models.README_NAME: 100}
    assert not publish_models.on_the_hub(hub, target), "main holds only the card"
    hub.trees[main] = {k: v for k, v in finished.items() if k != publish_models.EXPORT_COMPLETE_FILE}
    assert not publish_models.on_the_hub(hub, target), "main lacks the exporter's last write"
    del hub.trees[main]
    assert not publish_models.on_the_hub(hub, target), "main does not exist"
    hub.trees[main] = finished
    hub.trees[own] = {k: v for k, v in finished.items() if k != publish_models.INDEX_FILE}
    assert not publish_models.on_the_hub(hub, target), "its own revision lacks the index"


def test_every_pass_leaves_an_export_whose_job_is_still_in_the_queue_to_that_job(campaign, monkeypatch):
    """A job still in the queue writes its export when it starts, over whatever the clone holds. So no
    pass uploads that export or rebuilds that clone meanwhile: not the upload job a rolling pass
    submits, which runs the upload phase, and not a pass run by hand."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, (), "export"
    )
    by_label = {p.label: p for p in publish_models.plan(manifest)}
    verified = by_label["org/arm-base@midtraining_iter_4"]
    unexported = by_label["org/arm-think@sft_iter_1"]
    shutil.rmtree(unexported.hf_dir)
    queued = f"{publish_models.export_job_name(verified)}\n{publish_models.export_job_name(unexported)}\n"
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission(queued, []))
    verified.export_job_record.write_text("7777\n")

    hub = RecordingHub()
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, (), "upload"
    )
    assert outcome == PassOutcome(pending=2, failed=0)
    assert ("upload_folder", "org/arm-base", "midtraining_iter_4") not in hub.calls
    assert ("upload_folder", "org/arm-base", "main") not in hub.calls
    assert ("upload_folder", "org/arm-base", "pretraining_iter_5") in hub.calls
    assert verified.export_job_record.read_text() == "7777\n", "a job still queued has settled nothing"

    def exporter_refusing_the_queued_export(publication, manifest, repo_root, log_path):
        if publication.label == unexported.label:
            raise AssertionError(f"{publication.label}: exported over the clone of a queued job")
        fake_export(publication, manifest, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", exporter_refusing_the_queued_export)
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "all"
    )
    assert outcome == PassOutcome(pending=2, failed=0)
    assert not unexported.hf_dir.exists()


def test_an_upload_job_is_submitted_at_most_once_a_pass_and_as_a_singleton(campaign, monkeypatch, caplog):
    """A failed submission leaves the pass without a job id, and each later publication would submit
    again; a submission that timed out after registering would leave several jobs racing to create
    the collection. So one failure ends the pass's attempts, and the job is a SLURM singleton, which
    holds any second job of its name -- a resubmission pasted twice included -- until the first has
    left the queue."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert "--dependency=singleton" in publish_models.upload_command(manifest, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, (), "export"
    )
    attempts: list[list[str]] = []

    def timed_out_submission(command, **kwargs):
        """Stands in for the scheduler, as fake_submission does, with an sbatch that fails the way a
        busy controller makes it fail."""
        del kwargs
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        attempts.append(list(command))
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="sbatch: error: Socket timed out")

    monkeypatch.setattr(publish_models.subprocess, "run", with_the_real_profile_lookup(timed_out_submission))
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "b", True, (), "rolling"
    )
    assert outcome == PassOutcome(pending=6, failed=6), "every publication waiting for the job fails with it"
    assert len(attempts) == 1, "one attempt a pass, however many publications wait for the job"
    assert "Socket timed out" in caplog.text


def test_a_revision_whose_local_export_was_removed_stays_published(campaign, monkeypatch):
    """An upload is one commit carrying the whole export, the exporter's last write included, so a
    revision holding that file is published whether or not its local export is still on disk.
    Removing local exports to free space must neither queue an export per revision nor drop the
    revision from the card."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    wandb = RecordingWandb({"exp-mid": [{"_step": 4, "lm loss": 1.5}]})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "a", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    shutil.rmtree(target.hf_dir)
    card_dir = root / "logs" / "cards" / "arm-base"
    shutil.rmtree(card_dir)
    monkeypatch.setattr(publish_models, "run_export", refusing_export("is on the Hub and was exported again"))
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "b", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    assert "| `midtraining_iter_4` (also `main`) |" in (card_dir / "README.md").read_text()


def change_while_the_hub_lists(monkeypatch, hub: RecordingHub, publication, change) -> None:
    """Make ``change`` once, while the Hub lists the publication's own revision. A pass spends its
    time waiting on the Hub, so that is when another process's deletion of a local export lands;
    it is another process's, so the test places it there by hand."""
    list_repo_tree = hub.list_repo_tree
    pending = [change]

    def listing(repo_id, revision, recursive):
        if pending and repo_id == publication.model.repo and revision == publication.revision:
            pending.pop()()
        return list_repo_tree(repo_id, revision=revision, recursive=recursive)

    monkeypatch.setattr(hub, "list_repo_tree", listing)


def test_an_export_removed_while_the_pass_waits_on_the_hub_stops_nothing(campaign, monkeypatch):
    """Exports are deleted to free space while a polling pass runs, and one can vanish while the pass
    waits on the Hub's listing of its revision. The export was listed once, before the Hub was asked
    anything, so the comparison stands on that listing: the revision is published, is not exported
    again and keeps its row, and the pass goes on instead of ending the polling process."""
    root, _, manifest_path, hub, wandb = published_campaign(campaign, monkeypatch)
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    change_while_the_hub_lists(monkeypatch, hub, target, lambda: shutil.rmtree(target.hf_dir))
    monkeypatch.setattr(publish_models, "run_export", refusing_export("is on the Hub and was exported again"))
    card_dir = root / "logs" / "cards" / "arm-base"
    shutil.rmtree(card_dir)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "b", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    assert not target.hf_dir.exists(), "the export was removed during the pass"
    assert "| `midtraining_iter_4` (also `main`) |" in (card_dir / "README.md").read_text()


def test_an_export_losing_a_file_while_it_is_listed_is_judged_from_the_hub(campaign, monkeypatch):
    """A deletion in progress removes an export file by file, so the pass can list one whose index
    and run config are still there while a shard goes between being found and being sized. A
    half-deleted export is no reference, as one already gone is none: the revision is judged from
    the Hub, is not exported again and keeps its row, and the pass goes on."""
    root, _, manifest_path, hub, wandb = published_campaign(campaign, monkeypatch)
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    shard = target.hf_dir / "model-00001-of-00001.safetensors"
    strike_at(monkeypatch, "is_file", shard, shard.unlink, after=True)
    monkeypatch.setattr(publish_models, "run_export", refusing_export("is on the Hub and was exported again"))
    card_dir = root / "logs" / "cards" / "arm-base"
    shutil.rmtree(card_dir)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "b", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    assert not shard.exists(), "the shard was removed during the pass"
    assert all((target.hf_dir / name).is_file() for name in publish_models.FINISHING_FILES)
    assert "| `midtraining_iter_4` (also `main`) |" in (card_dir / "README.md").read_text()


def test_an_export_emptied_while_the_pass_waits_on_the_hub_passes_no_branch_for_published(campaign, monkeypatch):
    """A branch whose upload never landed exists and holds no export. Were the local export listed
    again after the Hub had answered, one emptied in the meantime would compare as nothing against
    that branch, and nothing is all there: the branch would pass for published and never be
    uploaded. The comparison uses the listing taken before the Hub was asked, and an export that
    then disagrees and no longer verifies leaves the Hub's copy to be judged on its own."""
    root, _, manifest_path, hub, _ = published_campaign(campaign, monkeypatch)
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@pretraining_iter_5")
    hub.trees[(target.model.repo, target.revision)] = dict(hub.INITIAL_TREE)

    def empty_the_export():
        for path in target.hf_dir.iterdir():
            path.unlink()

    change_while_the_hub_lists(monkeypatch, hub, target, empty_the_export)
    assert not publish_models.on_the_hub(hub, target)
    assert list(target.hf_dir.iterdir()) == [], "the export was emptied during the comparison"


def published_campaign(campaign, monkeypatch) -> tuple[Path, Path, Path, RecordingHub, RecordingWandb]:
    """The fixture campaign with every checkpoint exported and on the Hub."""
    root, ckpt, manifest_path = campaign
    hub = RecordingHub()
    wandb = RecordingWandb({"exp-mid": [{"_step": 4, "lm loss": 1.5}], "exp-sft": [{"_step": 1, "lm loss": 0.9}]})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    manifest = publish_models.load_manifest(manifest_path, root)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "first", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    return root, ckpt, manifest_path, hub, wandb


def with_provenance(manifest_path: Path, provenance: str) -> None:
    set_manifest_value(manifest_path, ("card", "provenance"), provenance)


def test_a_card_lists_every_revision_the_hub_holds_whatever_is_left_on_disk(campaign, monkeypatch):
    """A published checkpoint's Megatron save and its local export are both removed in time, so the
    save directories say what is still on disk, not what the repository holds. A card built from them
    loses a row with each save removed, and a model whose saves are all gone gets no card at all."""
    root, ckpt, manifest_path, hub, wandb = published_campaign(campaign, monkeypatch)
    manifest = publish_models.load_manifest(manifest_path, root)
    shutil.rmtree(ckpt / "pre" / "iter_0000005")
    shutil.rmtree(ckpt / "sft")
    shutil.rmtree(ckpt / "sft_clone" / "iter_0000001")
    shutil.rmtree(root / "exports")
    shutil.rmtree(root / "logs" / "cards")
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "later", True, (), "upload"
    ) == PassOutcome(pending=0, failed=0)
    base = (root / "logs" / "cards" / "arm-base" / "README.md").read_text()
    for revision in ("pretraining_iter_5", "pretraining_iter_10", "midtraining_iter_2", "midtraining_iter_4"):
        assert f"| `{revision}`" in base, f"{revision} is on the Hub and missing from the card"
    think = (root / "logs" / "cards" / "arm-think" / "README.md").read_text()
    assert "| `sft_iter_1` | sft | 1 | 464 (0.0B) | 0.9000 |" in think
    assert "| `sft_iter_3` (also `main`) | sft | 3 |" in think


def test_only_a_branch_holding_a_finished_export_under_a_stages_own_name_is_a_checkpoint(campaign, monkeypatch):
    """What a card may list is decided on the Hub alone: a branch counts when a stage's revision pattern
    names it exactly and it holds a finished export, and the final checkpoint only while main holds its
    weights too, the rule a publication is judged by when its local export is gone."""
    root, _, manifest_path, hub, _ = published_campaign(campaign, monkeypatch)
    base = publish_models.load_manifest(manifest_path, root).models[0]
    repo = base.repo

    def held() -> list[tuple[str, int]]:
        return [(c.stage.name, c.iteration) for c in publish_models.hub_checkpoints(hub, base)]

    everything = [("pretraining", 5), ("pretraining", 10), ("midtraining", 2), ("midtraining", 4)]
    assert held() == everything
    # A branch whose upload failed after it was created holds the first commit only.
    hub.trees[(repo, "pretraining_iter_7")] = dict(RecordingHub.INITIAL_TREE)
    # Branches this tool never names: a padded iteration, and one outside every stage's pattern.
    hub.trees[(repo, "pretraining_iter_0005")] = dict(hub.trees[(repo, "pretraining_iter_5")])
    hub.trees[(repo, "scratch")] = dict(hub.trees[(repo, "pretraining_iter_5")])
    assert held() == everything
    hub.trees[(repo, publish_models.MAIN)] = dict(hub.trees[(repo, "midtraining_iter_2")])
    assert held() == everything[:-1], "main carries other weights, so the final checkpoint is not published"
    assert publish_models.hub_checkpoints(RecordingHub(), base) == [], "a repository that does not exist holds none"


def test_the_cards_phase_rewrites_every_card_from_the_hub_and_writes_nothing_else(campaign, monkeypatch):
    """A change to what the cards say reaches every repository through a pass that can publish no
    checkpoint: it reads no save directory (one named by the manifest may be gone), runs no export,
    uploads no revision and leaves the collection alone."""
    root, ckpt, manifest_path, hub, wandb = published_campaign(campaign, monkeypatch)
    shutil.rmtree(ckpt)
    shutil.rmtree(root / "exports")
    with_provenance(manifest_path, "NEW PROVENANCE.")
    manifest = publish_models.load_manifest(manifest_path, root)

    monkeypatch.setattr(publish_models, "run_export", refusing_export("was exported by the cards phase"))
    before = len(hub.calls)
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "cards-pass", True, (), "cards"
    ) == PassOutcome(pending=0, failed=0)
    assert hub.calls[before:] == [
        ("upload_file", "org/arm-base", "main", "README.md"),
        ("upload_file", "org/arm-think", "main", "README.md"),
    ]
    for name, rows in (("arm-base", 4), ("arm-think", 2)):
        card = (root / "logs" / "cards" / name / "README.md").read_text()
        assert "NEW PROVENANCE." in card and "PROVENANCE TEXT." not in card
        assert card.count("_iter_") == rows, f"{name} lists {card.count('_iter_')} revisions, the Hub holds {rows}"
    # Only the models asked for, when a filter is given; an unchanged card is not uploaded again.
    with_provenance(manifest_path, "NEWER PROVENANCE.")
    manifest = publish_models.load_manifest(manifest_path, root)
    before = len(hub.calls)
    publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "cards-one", True, ("think",), "cards")
    publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "cards-again", True, ("think",), "cards")
    assert hub.calls[before:] == [("upload_file", "org/arm-think", "main", "README.md")]


def test_the_cards_phase_describes_no_checkpoint_that_is_not_on_the_hub(campaign, monkeypatch, caplog):
    """A verified export waiting on disk is not published by a cards pass, and is not described by
    one: with nothing on the Hub there is no repository to describe, and none is created. The pass
    names each model it had nothing to describe, since it returns 0 either way."""
    caplog.set_level(logging.INFO, logger="publish_models")
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "export", True, (), "export")
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "cards"
    ) == PassOutcome(pending=0, failed=0)
    assert hub.calls == []
    assert not (root / "logs" / "cards").exists()
    for repo in ("org/arm-base", "org/arm-think"):
        assert f"{repo}: no checkpoint on the Hub, so no card" in caplog.text


def test_the_entry_point_renders_the_cards_in_plan_mode_and_asks_wandb_only_then(campaign, monkeypatch):
    """`--plan --phase cards` is the command that renders the cards to be read before an upload. It
    needs the losses, so it is the one plan that builds a W&B client; a plan of exports and uploads
    builds none, which is what lets it run without W&B credentials."""
    root, _, manifest_path, hub, wandb = published_campaign(campaign, monkeypatch)
    clients: list[RecordingWandb] = []

    def make_wandb_api():
        clients.append(wandb)
        return wandb

    monkeypatch.setattr(publish_models.sync_bucket, "make_api", lambda: hub)
    monkeypatch.setattr(publish_models, "make_wandb_api", make_wandb_api)
    monkeypatch.setenv("HF_HOME", "/projects/a5k/public/hf")
    arguments = ["--manifest", str(manifest_path), "--repo-root", str(root), "--plan"]
    before = len(hub.calls)
    assert publish_models.main(arguments) == 0
    assert clients == [], "a plan of exports and uploads asked for a W&B client"
    assert publish_models.main([*arguments, "--phase", "cards"]) == 0
    assert len(clients) == 1
    assert hub.calls[before:] == []
    rendered = sorted((root / "logs").glob("*/cards/*/README.md"))
    assert [card.parent.name for card in rendered] == ["arm-base", "arm-think"]


def test_a_cards_plan_renders_each_card_beside_its_log_and_uploads_none(campaign, monkeypatch):
    """What a cards pass would upload can be read before it is uploaded: the plan renders each card
    into its own run directory and leaves both the Hub and the record of what the Hub holds alone."""
    root, _, manifest_path, hub, wandb = published_campaign(campaign, monkeypatch)
    with_provenance(manifest_path, "NEW PROVENANCE.")
    manifest = publish_models.load_manifest(manifest_path, root)
    before = len(hub.calls)
    run_dir = root / "logs" / "cards-plan"
    assert publish_models.publish_pass(manifest, root, hub, wandb, run_dir, False, (), "cards") == PassOutcome(
        pending=0, failed=0
    )
    assert hub.calls[before:] == []
    for name in ("arm-base", "arm-think"):
        assert "NEW PROVENANCE." in (run_dir / "cards" / name / "README.md").read_text()
        assert "PROVENANCE TEXT." in (root / "logs" / "cards" / name / "README.md").read_text()


def test_an_upload_job_takes_over_the_records_of_the_job_before_it(campaign, monkeypatch, caplog):
    """A failed upload job is resubmitted by hand; if the new job fails too, the report must name it
    and its log, not the job before. So the upload job writes its own id into every record it
    inherits as it starts."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    hub = CardFailingHub()
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "export")
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, (), "rolling")
    assert {p.upload_job_record.read_text() for p in publish_models.plan(manifest)} == {"4242\n"}
    unrecorded, *recorded = publish_models.plan(manifest)
    unrecorded.upload_job_record.unlink()

    job_args = as_the_upload_job(monkeypatch, hub, submitted[0])
    monkeypatch.setenv("SLURM_JOB_NAME", publish_models.upload_job_name(manifest))
    monkeypatch.setenv("SLURM_JOB_ID", "5555")
    # Only the upload phase is the upload job's: any other phase run under its name claims nothing.
    publish_models.main([*job_args[:-1], "export"])
    assert {p.upload_job_record.read_text() for p in recorded} == {"4242\n"}
    # Nor is an upload pass run by hand inside some other allocation: its job id is not the upload
    # job's, and a later report naming it would send a person to the wrong log.
    monkeypatch.setenv("SLURM_JOB_NAME", "an-interactive-allocation")
    with pytest.raises(RuntimeError, match="503"):
        publish_models.main(job_args)
    assert {p.upload_job_record.read_text() for p in recorded} == {"4242\n"}
    monkeypatch.setenv("SLURM_JOB_NAME", publish_models.upload_job_name(manifest))
    with pytest.raises(RuntimeError, match="503"):
        publish_models.main(job_args)
    assert {p.upload_job_record.read_text() for p in recorded} == {"5555\n"}
    assert not unrecorded.upload_job_record.exists(), "it takes over records, and creates none"

    monkeypatch.delenv("SLURM_JOB_NAME")
    monkeypatch.delenv("SLURM_JOB_ID")
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "rolling")
    assert "upload job 5555 left the queue without finishing" in caplog.text
    assert publish_models.UPLOAD_JOB_LOG.format(job="5555") in caplog.text


class RevisionFailingHub(RecordingHub):
    """The recording Hub whose upload to one revision fails, as a 5xx or a walltime mid-transfer does."""

    def __init__(self, failing: tuple[str, str]):
        super().__init__()
        self.failing = failing

    def upload_folder(self, folder_path, repo_id, revision, commit_message):
        if (repo_id, revision) == self.failing:
            self.calls.append(("upload_folder_failed", repo_id, revision))
            raise RuntimeError("504 Gateway Timeout")
        super().upload_folder(folder_path, repo_id, revision, commit_message)


def test_a_revision_whose_upload_failed_is_retried_after_main_holds_the_final_export(campaign, monkeypatch):
    """Every export of one architecture has the same file names and sizes, and a Hub branch made
    without a starting point is a copy of main. Once main holds the final export, a branch made for an
    older checkpoint whose upload then failed would already hold every file by name and size -- the
    final checkpoint's weights under the older revision's name -- and count as published. Each
    revision is branched from the repository's first commit instead, so a failed upload leaves it
    without the export and the next pass retries it."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, (), "export"
    )
    failing = RevisionFailingHub(("org/arm-think", "sft_iter_1"))
    with pytest.raises(RuntimeError, match="504"):
        # Newest first: the final checkpoint reaches main before the older revision is attempted.
        publish_models.publish_pass(
            manifest, root, failing, RecordingWandb({}), root / "logs" / "b", True, ("arm-think",), "upload", True
        )
    assert ("upload_folder", "org/arm-think", publish_models.MAIN) in failing.calls
    assert ("upload_folder_failed", "org/arm-think", "sft_iter_1") in failing.calls

    healthy = RecordingHub()
    healthy.trees = dict(failing.trees)
    outcome = publish_models.publish_pass(
        manifest, root, healthy, RecordingWandb({}), root / "logs" / "c", True, ("arm-think",), "upload"
    )
    assert outcome == PassOutcome(pending=0, failed=0)
    assert ("upload_folder", "org/arm-think", "sft_iter_1") in healthy.calls, "the failed upload is retried"


def test_main_must_hold_every_file_of_the_final_export_not_only_its_weights(campaign, monkeypatch):
    """main is compared with the local export file by file, like the final's own revision: holding the
    final checkpoint's shards is not enough while its config is missing there."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    assert publish_models.on_the_hub(hub, target)
    del hub.trees[(target.model.repo, publish_models.MAIN)]["config.json"]
    assert not publish_models.on_the_hub(hub, target)


def test_an_emptied_local_export_is_judged_by_the_hub_alone(campaign, monkeypatch):
    """Clearing an export's files by hand leaves hf/ standing (its .cache/ survives a glob). Compared
    file by file with nothing, any revision that merely exists would pass for published, main
    included; an export that does not verify is therefore no reference, and the Hub's copy is
    judged on its own."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    hub.trees[(target.model.repo, publish_models.MAIN)] = {publish_models.README_NAME: 100}
    assert not publish_models.on_the_hub(hub, target), "main lost the export"
    for path in target.hf_dir.iterdir():
        path.unlink()
    (target.hf_dir / ".cache" / "huggingface").mkdir(parents=True)
    assert not publish_models.on_the_hub(hub, target), "and emptying the local export does not hide it"


def test_an_unfinished_local_export_is_not_reported_as_a_corrupt_copy(campaign, monkeypatch, caplog):
    """A local export without the exporter's last write is one being written, or one that never
    finished, not a copy of the Hub's to compare with: the Hub's copy is judged on its own, and
    nothing warns that the local one disagrees with it."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_1")
    (target.hf_dir / publish_models.EXPORT_COMPLETE_FILE).unlink()
    shard = target.hf_dir / "model-00001-of-00001.safetensors"
    os.truncate(shard, shard.stat().st_size - 1)
    with caplog.at_level(logging.WARNING, logger=publish_models.LOGGER.name):
        assert publish_models.on_the_hub(hub, target)
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_an_export_root_reached_through_a_link_contains_its_clones(campaign, monkeypatch, tmp_path, caplog):
    """On this cluster /projects is a link, so an export root and the clones under it resolve
    somewhere else. A clone lies inside its export root however either path is spelled, and is
    rebuilt rather than refused."""
    root, _, manifest_path = campaign
    real = tmp_path / "real_exports"
    real.mkdir()
    linked = tmp_path / "linked_exports"
    linked.symlink_to(real)
    raw = yaml.safe_load(manifest_path.read_text())
    raw["export_root"] = str(linked)
    manifest_path.write_text(yaml.safe_dump(raw))
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    outcome = publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, (), "export"
    )
    assert outcome == PassOutcome(pending=6, failed=0)
    assert "outside the export root" not in caplog.text
    assert all(publish_models.export_is_verified(p) for p in publish_models.plan(manifest))


def test_a_clone_whose_run_config_is_a_link_is_refused_before_anything_is_removed(campaign, monkeypatch, caplog):
    """The clone's run_config is a patched copy; one that is a link (a clone made by hand with
    ``cp -as``) would carry the patch through the link into the training run's own run_config. Such
    a clone is refused before the pass touches it, its unverified export included."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    target.clone.mkdir(parents=True)
    for entry in target.source.iterdir():
        (target.clone / entry.name).symlink_to(entry)
    target.hf_dir.mkdir()
    (target.hf_dir / "model-00001-of-00001.safetensors").write_text("partial")
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), "export"
    )
    assert "is a link" in caplog.text
    assert "removing the unverified export" not in caplog.text
    assert (target.hf_dir / "model-00001-of-00001.safetensors").read_text() == "partial", "nothing was removed"
    assert (target.source / "run_config.yaml").read_text() == RAW_RUN_CONFIG, "the run's run_config is untouched"


@pytest.mark.parametrize("loss", ["removed", "no longer verifies"])
def test_an_upload_record_whose_export_is_gone_is_dropped_and_the_export_redone(campaign, monkeypatch, caplog, loss):
    """An upload job answers for the exports that were verified when it was submitted. One that has
    since disappeared, or stopped verifying, is not the job's failure, and no resubmission of the job
    could clear its record; the job drops the record, and the next rolling pass exports it again."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, (), "export"
    )
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "b", True, (), "rolling"
    )
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    if loss == "removed":
        shutil.rmtree(target.hf_dir)
    else:
        (target.hf_dir / publish_models.EXPORT_COMPLETE_FILE).unlink()

    hub = RecordingHub()
    job_args = as_the_upload_job(monkeypatch, hub, submitted[0])
    publish_models.main(job_args)
    assert not target.upload_job_record.exists()

    submitted.clear()
    caplog.clear()
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "rolling")
    assert "left the queue without finishing" not in caplog.text
    names = [next(a for a in c if a.startswith("--job-name=")) for c in submitted]
    assert f"--job-name={publish_models.export_job_name(target)}" in names, "the vanished export is redone"


def test_an_unreadable_file_in_a_published_export_does_not_stop_a_pass(campaign, monkeypatch):
    """Whether a revision is on the Hub is decided from the local export's file names and sizes, which
    reads none of its contents. A file that can no longer be read in the export of a revision long
    since published is no reason for every pass, a plan included, to stop."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    shard = next(p for p in publish_models.plan(manifest)).hf_dir / "model-00001-of-00001.safetensors"
    shard.chmod(0)
    try:
        assert publish_models.publish_pass(
            manifest, root, hub, RecordingWandb({}), root / "logs" / "b", False, (), "all"
        ) == PassOutcome(pending=0, failed=0)
    finally:
        shard.chmod(0o644)


def test_an_unreadable_unpublished_export_is_raised_not_replaced(campaign, monkeypatch):
    """An export that cannot be read has not been shown to be wrong. Replacing it would remove a
    possibly valid export and spend a GPU job on a copy, so the read error ends the pass and the
    export stays as it is."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    publish_models.make_export_clone(target.source, target.clone)
    write_export(target.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
    index = target.hf_dir / publish_models.INDEX_FILE
    index.chmod(0)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    try:
        with pytest.raises(PermissionError):
            publish_models.publish_pass(
                manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), "export"
            )
    finally:
        index.chmod(0o644)
    assert publish_models.export_is_verified(target), "the export is left exactly as it was"


def test_a_local_export_that_differs_from_the_hubs_copy_is_uploaded_again(campaign, monkeypatch):
    """With a finished export on disk, the Hub's copy must match it file for file; a finished export on
    the Hub is not enough when it is a different one (an export redone after its upload)."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_1")
    write_export(target.hf_dir, {"model-00001-of-00001.safetensors": ["w", "v"]})
    assert publish_models.export_is_verified(target)
    assert not publish_models.on_the_hub(hub, target)


def test_a_first_commit_that_holds_an_export_is_refused_as_a_branch_point(campaign, monkeypatch, caplog):
    """Revisions branch from the repository's first commit because it holds no export. A history
    squashed into one commit makes that commit a copy of main, and a branch made from it would pass for
    published with main's weights if its own upload failed; so no revision is branched from it."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    repo = "org/arm-think"
    hub.trees[(repo, RecordingHub.INITIAL_COMMIT)] = dict(hub.trees[(repo, publish_models.MAIN)])
    del hub.trees[(repo, "sft_iter_1")]
    calls_before = len(hub.calls)
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, ("arm-think",), "upload"
    )
    assert outcome == PassOutcome(pending=1, failed=1)
    assert "first commit" in caplog.text
    assert ("create_branch", repo, "sft_iter_1") not in hub.calls[calls_before:]


def test_a_published_revision_whose_local_copy_was_corrupted_stays_published(campaign, monkeypatch, caplog):
    """A local export that no longer matches the Hub by size is compared no further once it fails to
    verify: a corrupt local copy says nothing about the Hub's, which is then judged on its own. The
    revision is neither exported again nor dropped from the card, and the corruption is reported."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_1")
    shard = target.hf_dir / "model-00001-of-00001.safetensors"
    shard.write_bytes(shard.read_bytes()[:3])
    assert publish_models.on_the_hub(hub, target)
    warning = next(r for r in caplog.records if r.levelname == "WARNING" and target.label in r.getMessage())
    assert "does not verify" in warning.getMessage(), "the corrupt local copy is reported, with its reason"


def test_main_counts_only_once_it_holds_the_final_checkpoints_own_weights(campaign, monkeypatch):
    """Every export of one architecture has the same file names and sizes, so main holding a
    different export (an earlier final, before a run was extended; a later one, after it was cut
    short) would pass for the final checkpoint's by name and size. main is compared with the final's
    own revision by the content hashes of its weights."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    main = (target.model.repo, publish_models.MAIN)
    assert publish_models.on_the_hub(hub, target)
    hub.trees[main] = {
        name: (held[0], "0" * 64) if isinstance(held, tuple) else held for name, held in hub.trees[main].items()
    }
    assert not publish_models.on_the_hub(hub, target), "main holds other weights of the same names and sizes"


@pytest.mark.parametrize("gap", ["a shard without a content hash", "no shard at all"])
def test_weights_that_cannot_be_compared_by_content_are_an_error_not_unpublished(campaign, monkeypatch, gap):
    """main is judged by the content hashes of the final's own revision. A revision whose listing
    gives none to compare -- a shard without its LFS hash, or no shard -- cannot be judged, which is
    an error rather than a finding that the revision is unpublished (that would upload it again on
    every pass)."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    own = hub.trees[(target.model.repo, target.revision)]
    shard = "model-00001-of-00001.safetensors"
    if gap == "a shard without a content hash":
        own[shard] = own[shard][0]
    else:
        del own[shard]
    shutil.rmtree(target.hf_dir)
    with pytest.raises(publish_models.ExportError, match="content hash"):
        publish_models.on_the_hub(hub, target)


def test_stale_inline_export_records_are_discharged_once_the_export_is_settled(campaign, monkeypatch):
    """A record an inline export left behind stops mattering once its export is settled: verified with
    no job in the queue, or already on the Hub. Either way a pass that acts removes it."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "export")
    verified = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_1")
    verified.inline_export_record.write_text("elsewhere pid 1 since then\n")
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, (), "upload")
    assert not verified.inline_export_record.exists(), "settled by its verified export"
    verified.inline_export_record.write_text("elsewhere pid 1 since then\n")
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "c", True, (), "upload")
    assert not verified.inline_export_record.exists(), "settled by its revision being on the Hub"


def test_an_identity_whose_own_namespace_is_the_manifests_is_accepted(campaign, monkeypatch):
    """A repository in the token owner's own namespace is reachable without any organisation."""
    root, _, manifest_path = campaign

    class OwnerHub(RecordingHub):
        IDENTITY = {"name": "org", "orgs": []}

    monkeypatch.setattr(publish_models.sync_bucket, "make_api", OwnerHub)
    monkeypatch.setenv("HF_HOME", "/projects/a5k/public/hf")
    plan = ["--manifest", str(manifest_path), "--repo-root", str(root), "--plan"]
    assert publish_models.main(plan) == publish_models.EXIT_PENDING


def test_a_token_that_cannot_see_the_manifests_namespace_is_refused(campaign, monkeypatch):
    """The Hub answers a repository the token cannot see as a missing one, so without access every
    revision would read as unpublished and, where local exports were removed, be exported again. The
    entry point therefore refuses to act for an identity outside the manifest's namespaces."""
    root, _, manifest_path = campaign

    class OutsiderHub(RecordingHub):
        IDENTITY = {"name": "someone", "orgs": [{"name": "elsewhere"}]}

    monkeypatch.setattr(publish_models.sync_bucket, "make_api", OutsiderHub)
    monkeypatch.setenv("HF_HOME", "/projects/a5k/public/hf")
    with pytest.raises(publish_models.ExportError, match="'org'"):
        publish_models.main(["--manifest", str(manifest_path), "--repo-root", str(root), "--plan"])


def test_every_namespace_of_the_manifest_must_be_reachable(campaign, monkeypatch):
    """Reaching one of a manifest's namespaces is not enough: a model in another would read as
    unpublished all the same."""
    root, _, manifest_path = campaign
    raw = yaml.safe_load(manifest_path.read_text())
    raw["models"][1]["repo"] = "elsewhere/arm-think"
    manifest_path.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(publish_models.sync_bucket, "make_api", RecordingHub)
    monkeypatch.setenv("HF_HOME", "/projects/a5k/public/hf")
    with pytest.raises(publish_models.ExportError, match="'elsewhere'"):
        publish_models.main(["--manifest", str(manifest_path), "--repo-root", str(root), "--plan"])


def test_a_folder_on_a_revision_is_not_a_file_to_compare(campaign, monkeypatch):
    """A revision's top-level listing can hold folders, which have no size; only files are compared."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    for key in list(hub.trees):
        hub.trees[key]["examples"] = None
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "b", False, (), "all"
    ) == PassOutcome(pending=0, failed=0)


def test_an_upload_job_keeps_the_records_of_what_it_failed_to_publish(campaign, monkeypatch):
    """A pass discharges the upload records of what it confirmed and only that: a publication it
    failed on keeps its record, so the next poll reports it instead of taking it for done."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, (), "export"
    )
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "b", True, (), "rolling"
    )
    hub = RecordingHub()
    hub.create_repo("org/arm-think", private=True, exist_ok=False)
    # The think repository's first commit holds an export, so none of its revisions can be branched.
    hub.trees[("org/arm-think", RecordingHub.INITIAL_COMMIT)] = {
        publish_models.INDEX_FILE: 1,
        publish_models.EXPORT_COMPLETE_FILE: 1,
    }
    job_args = as_the_upload_job(monkeypatch, hub, submitted[0])
    assert publish_models.main(job_args) == publish_models.EXIT_FAILED
    records = {p.label: p.upload_job_record.exists() for p in publish_models.plan(manifest)}
    assert not any(kept for label, kept in records.items() if label.startswith("org/arm-base")), "confirmed"
    assert all(kept for label, kept in records.items() if label.startswith("org/arm-think")), "failed, kept"


def test_a_stale_extra_shard_on_main_does_not_unpublish_the_final_checkpoint(campaign, monkeypatch):
    """An upload adds and replaces files but never deletes, so main can keep a shard that an earlier
    export had and the final's lacks. main holds the final's weights when every shard of the final's
    own revision is on main with the same content; an extra one does not undo that."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-base@midtraining_iter_4")
    hub.trees[(target.model.repo, publish_models.MAIN)]["model-00002-of-00002.safetensors"] = (4, "f" * 64)
    assert publish_models.on_the_hub(hub, target)


@pytest.mark.parametrize("inline_phase", ["export", "all"])
def test_an_inline_export_in_progress_is_left_alone_by_a_concurrent_rolling_pass(campaign, monkeypatch, inline_phase):
    """An inline export (the export or all phase) has no job in the queue to announce it. It records
    itself as its export's job before it starts, so a rolling pass meeting the half-written export
    reports it instead of taking it for a failed one, removing it and exporting again."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    observed: dict[str, bool] = {}

    def exporter_racing_a_poller(publication, manifest, repo_root, log_path):
        if publication.label == target.label:
            # The shards are written; the exporter's last write is not.
            write_export(publication.hf_dir, {"model-00001-of-00001.safetensors": ["w"]})
            (publication.hf_dir / publish_models.EXPORT_COMPLETE_FILE).unlink()
            monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", []))
            publish_models.publish_pass(
                manifest,
                root,
                RecordingHub(),
                RecordingWandb({}),
                root / "logs" / "poll",
                True,
                ("arm-think",),
                "rolling",
            )
            observed["survived"] = (publication.hf_dir / "model-00001-of-00001.safetensors").is_file()
        fake_export(publication, manifest, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", exporter_racing_a_poller)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), inline_phase
    )
    assert observed == {"survived": True}, "the concurrent pass left the export being written alone"
    assert publish_models.export_is_verified(target)
    assert not target.inline_export_record.exists(), "the finished inline export discharged its own record"


def test_an_inline_export_records_itself_before_it_removes_the_rejected_export(campaign, monkeypatch):
    """A concurrent pass must see an inline export from the moment it starts clearing the clone, not
    only once the clone is rebuilt: before that, the rejected export is already half removed and
    nothing says who is removing it."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    target.hf_dir.mkdir(parents=True)
    (target.hf_dir / "model-00001-of-00001.safetensors").write_bytes(b"partial")
    recorded_at_removal: list[bool] = []
    real_rmtree = shutil.rmtree

    def observed_rmtree(path, *args, **kwargs):
        # Observes the real removal; the call still goes through to shutil.
        if Path(path) == target.hf_dir:
            recorded_at_removal.append(target.inline_export_record.is_file())
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(publish_models.shutil, "rmtree", observed_rmtree)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), "export"
    )
    assert recorded_at_removal == [True]
    assert publish_models.export_is_verified(target)


def test_an_inline_pass_leaves_an_export_queued_after_it_started_to_its_job(campaign, monkeypatch, caplog):
    """An inline pass spends minutes on each export, and a polling process may meanwhile queue export
    jobs for the publications it has not reached. When it reaches one, the queue it read at its
    start says nothing of that job; read then, it would remove the export the job is writing, export
    over it and drop the job's record. It reads the queue again, and leaves export and record to the
    job."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    victim = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    queue: list[str] = []
    inline_exports: list[str] = []

    def scheduler(command, **kwargs):
        # Stands in for squeue and sbatch (cluster services): a submission joins the queue that the
        # next squeue reports, as it does on the cluster.
        del kwargs
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, stdout="".join(f"{n}\n" for n in queue), stderr="")
        queue.append(next(a for a in command if a.startswith("--job-name=")).split("=", 1)[1])
        return subprocess.CompletedProcess(command, 0, stdout="Submitted batch job 4242\n", stderr="")

    def exporter_outlasting_a_poll(publication, manifest_, repo_root, log_path):
        inline_exports.append(publication.label)
        if len(inline_exports) == 1:
            publish_models.publish_pass(
                manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "poll", True, (), "rolling"
            )
            # The victim's job has started: its shards are written, its last file is not.
            write_export(victim.hf_dir, {"model-00001-of-00001.safetensors": ["w0003"]})
            (victim.hf_dir / publish_models.EXPORT_COMPLETE_FILE).unlink()
        fake_export(publication, manifest_, repo_root, log_path)

    monkeypatch.setattr(publish_models.subprocess, "run", with_the_real_profile_lookup(scheduler))
    monkeypatch.setattr(publish_models, "run_export", exporter_outlasting_a_poll)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "inline", True, (), "export"
    )
    assert publish_models.export_job_name(victim) in queue
    assert victim.label not in inline_exports
    assert f"{victim.label}: removing the unverified export" not in caplog.text
    assert (victim.hf_dir / "model-00001-of-00001.safetensors").is_file(), "the job's output is left to it"
    assert victim.export_job_record.is_file(), "and so is its record"


def test_a_clone_that_cannot_be_built_leaves_no_inline_record_to_hide_the_cause(campaign, monkeypatch, caplog):
    """A clone build that fails runs no exporter, so a record left behind would tell every later pass
    that an export may still be writing when nothing is, and they would report that instead of the
    cause. The pass removes its own record as it fails, and the next pass reports the cause again."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    # The closure twice: a repair that cannot be made. A run_config without the closure is carried over as it is.
    unpatchable = f"a:\n  _target_: {OLD_TARGET}\nb:\n  _target_: {OLD_TARGET}\nmodel:\n  {OLD_IMPL}\n"
    (target.source / "run_config.yaml").write_text(unpatchable)
    exported: list[str] = []

    def recording_export(publication, manifest_, repo_root, log_path):
        exported.append(publication.label)
        fake_export(publication, manifest_, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", recording_export)
    for attempt in ("a", "b"):
        caplog.clear()
        publish_models.publish_pass(
            manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / attempt, True, ("arm-think",), "export"
        )
        errors = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR and target.label in r.getMessage()
        ]
        assert len(errors) == 1 and "occurrences" in errors[0], errors
        assert not target.inline_export_record.exists()
    assert target.label not in exported


def test_a_pass_that_confirms_nothing_writes_no_collection(campaign, monkeypatch):
    """A rolling pass whose exports are all only queued has confirmed nothing on the Hub, so it writes
    nothing there, a collection included: an empty one would announce models that do not exist yet."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "rolling"
    ) == PassOutcome(pending=6, failed=0)
    assert len(submitted) == 6
    assert hub.calls == []


def test_a_failed_inline_export_keeps_its_record_and_is_not_exported_again(campaign, monkeypatch):
    """An inline export that fails leaves its record, which is what marks it as unfinished: the next
    pass reports it instead of removing whatever it wrote and exporting over it."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    exported: list[str] = []

    def failing_export(publication, manifest, repo_root, log_path):
        exported.append(publication.label)
        if publication.label == target.label:
            raise publish_models.ExportError("exporter exited 1")
        fake_export(publication, manifest, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", failing_export)
    hub = RecordingHub()
    publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), "all"
    )
    assert target.inline_export_record.is_file()
    exported.clear()
    assert publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, ("arm-think",), "all"
    ) == PassOutcome(pending=1, failed=1)
    assert exported == [], "the unfinished export was reported, not exported again"
    assert target.inline_export_record.is_file()


def test_a_plan_pass_leaves_inline_export_records_alone(campaign, monkeypatch):
    """A plan pass changes nothing, so a record stays where a pass that acts would discharge it: on a
    published revision and on a verified export alike."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "export")
    publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, ("arm-think",), "upload"
    )
    publications = publish_models.plan(manifest)
    published = next(p for p in publications if p.label == "org/arm-think@sft_iter_1")
    verified = next(p for p in publications if p.model.repo == "org/arm-base")
    for publication in (published, verified):
        publication.inline_export_record.write_text("elsewhere pid 1 since then\n")
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "c", False, (), "all")
    assert published.inline_export_record.is_file() and verified.inline_export_record.is_file()


def test_a_models_filter_is_refused_where_uploads_are_jobs(campaign):
    """An upload job publishes the whole manifest, so a rolling pass limited to some of its models
    would submit a job that uploads the rest too; the combination is refused rather than widened."""
    root, _, manifest_path = campaign
    with_upload_jobs(manifest_path)
    manifest = publish_models.load_manifest(manifest_path, root)
    with pytest.raises(ValueError, match="--models"):
        publish_models.publish_pass(
            manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-base",), "rolling"
        )


def test_a_clone_root_whose_tracker_is_a_link_is_refused(campaign, monkeypatch, caplog):
    """Rebuilding a clone writes the tracker beside it; one that is a link (a clone root made by hand)
    would carry that write into a training run's own tracker, and its next segment would resume from
    the wrong checkpoint."""
    root, ckpt, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    target = next(p for p in publish_models.plan(manifest) if p.label == "org/arm-think@sft_iter_3")
    run_tracker = ckpt / "sft" / checkpoints.LATEST_FILE
    before = run_tracker.read_text()
    target.clone_root.mkdir(parents=True)
    (target.clone_root / checkpoints.LATEST_FILE).symlink_to(run_tracker)
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(
        manifest, root, RecordingHub(), RecordingWandb({}), root / "logs" / "a", True, ("arm-think",), "export"
    )
    assert "is a link" in caplog.text
    assert run_tracker.read_text() == before, "the training run's tracker is untouched"


def test_an_existing_branch_is_uploaded_to_without_consulting_the_first_commit(campaign, monkeypatch):
    """The first commit is only a branch point, needed when a revision's branch does not exist yet. A
    revision whose branch exists (created, then its upload failed) is uploaded to as it is, even where
    the first commit could no longer serve as a branch point."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, RecordingWandb({}), root / "logs" / "a", True, (), "all")
    repo = "org/arm-think"
    hub.trees[(repo, RecordingHub.INITIAL_COMMIT)] = dict(hub.trees[(repo, publish_models.MAIN)])
    hub.trees[(repo, "sft_iter_1")] = dict(RecordingHub.INITIAL_TREE)
    outcome = publish_models.publish_pass(
        manifest, root, hub, RecordingWandb({}), root / "logs" / "b", True, ("arm-think",), "upload"
    )
    assert outcome == PassOutcome(pending=0, failed=0)
    assert ("upload_folder", repo, "sft_iter_1") in hub.calls


def test_the_sbatch_wrappers_write_the_logs_that_failure_reports_name():
    """A failed job is reported with the path of its SLURM log, derived here; the wrappers' own
    headers decide where that log is written, so the two must agree. The upload wrapper also takes
    the interpreter as its first argument, which is how submit_upload calls it."""
    for wrapper, log_name in (
        (publish_models.EXPORT_SBATCH, publish_models.EXPORT_JOB_LOG),
        (publish_models.UPLOAD_SBATCH, publish_models.UPLOAD_JOB_LOG),
        (publish_models.CHECK_SBATCH, publish_models.CHECK_JOB_LOG),
    ):
        text = (_REPO_ROOT / wrapper).read_text()
        expected = f"#SBATCH --output={publish_models.slurm_jobs.SLURM_LOG_DIR / log_name.format(job='%j')}"
        assert expected in text.splitlines(), f"{wrapper} does not write {expected}"
    assert 'PYTHON="$1"' in (_REPO_ROOT / publish_models.UPLOAD_SBATCH).read_text()


def test_a_failed_squeue_is_an_error_rather_than_an_empty_queue(campaign, monkeypatch):
    """Reading a failed squeue as "nothing is queued" would resubmit every export already in
    flight."""
    del campaign

    def broken(command, **kwargs):
        del kwargs
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="slurm_load_jobs error")

    monkeypatch.setattr(publish_models.subprocess, "run", broken)
    with pytest.raises(publish_models.ExportError, match="squeue exited 1"):
        publish_models.queued_job_names()


def test_the_export_phase_takes_no_upload_and_the_upload_phase_takes_no_gpu(campaign, monkeypatch):
    """The GPUs are borrowed from another workload on the node for exactly the export: an export
    pass writes and verifies every missing export and uploads nothing, an upload pass uploads
    only what is verified (leaving an unexported publication counted as pending) and never runs
    the exporter, and the two passes together publish everything a single "all" pass would."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub = RecordingHub()
    wandb = RecordingWandb({"exp-mid": [{"_step": 4, "lm loss": 1.5}]})
    exports: list[int] = []

    def counting_export(publication, manifest, repo_root, log_path):
        exports.append(publication.iteration)
        fake_export(publication, manifest, repo_root, log_path)

    monkeypatch.setattr(publish_models, "run_export", counting_export)
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "export", True, (), "export")
    assert outcome == PassOutcome(pending=6, failed=0), "every publication is exported but none is uploaded yet"
    assert len(exports) == 6
    assert [c for c in hub.calls if c[0] in ("upload_folder", "upload_file", "create_collection")] == []

    monkeypatch.setattr(publish_models, "run_export", refusing_export("was exported by the upload phase"))
    shutil.rmtree(root / "exports" / "arm-think" / "sft" / "iter_0000001" / "hf")
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "upload", True, (), "upload")
    assert outcome == PassOutcome(pending=1, failed=0), (
        "the export that was removed is left for an export pass, everything else is uploaded"
    )
    uploads = [c for c in hub.calls if c[0] == "upload_folder"]
    assert len(uploads) == 7, "five revisions plus main for the two defaults; the removed one is not uploaded"
    assert ("upload_folder", "org/arm-think", "sft_iter_1") not in hub.calls
    assert ("upload_file", "org/arm-base", "main", "README.md") in hub.calls
    assert ("create_collection", "Test Collection") in hub.calls
    with pytest.raises(ValueError, match="phase must be one of"):
        publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "bad", True, (), "verify")


def test_a_clean_pass_with_work_in_flight_exits_apart_from_a_pass_that_failed(campaign, monkeypatch):
    """A chain wrapping the publisher reads its exit status. A pass that queued every export cleanly
    and a pass that found those jobs gone without an export must not exit alike: on 2026-10-10 a chain
    stopped on a healthy pass that had only queued work, because it exited as a failure does."""
    root, _, manifest_path = campaign
    stand_in_the_entry_points_clients(monkeypatch, RecordingHub())
    arguments = ["--manifest", str(manifest_path), "--repo-root", str(root), "--phase", "submit"]
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    in_flight = publish_models.main(arguments)
    assert len(submitted) == 6, "the clean pass queued every export"
    # The jobs then leave the queue without writing an export, so the next pass reports each one.
    failed = publish_models.main(arguments)
    assert len(submitted) == 6, "and a failed job is not resubmitted"
    assert in_flight != failed
    assert (in_flight, failed) == (publish_models.EXIT_PENDING, publish_models.EXIT_FAILED)


@pytest.mark.parametrize(
    "outcome, status",
    [
        (PassOutcome(pending=0, failed=0), publish_models.EXIT_PUBLISHED),
        (PassOutcome(pending=4, failed=0), publish_models.EXIT_PENDING),
        (PassOutcome(pending=4, failed=1), publish_models.EXIT_FAILED),
    ],
    ids=["everything published", "work in flight", "a failure among work in flight"],
)
def test_a_pass_exits_failed_on_any_failure_and_pending_only_without_one(outcome, status):
    """One failure decides the status however much else is merely in flight, and the three statuses
    are distinct from each other and from argparse's usage error, 2."""
    assert outcome.exit_status == status
    statuses = {publish_models.EXIT_PUBLISHED, publish_models.EXIT_FAILED, publish_models.EXIT_PENDING}
    assert len(statuses) == 3 and 2 not in statuses


def test_main_builds_a_plan_without_touching_the_hub_and_records_its_manifest(campaign, monkeypatch):
    """The entry point in --plan mode needs no Hub client that knows buckets and no W&B, and
    every run keeps the manifest it ran from beside its log."""
    root, _, manifest_path = campaign
    monkeypatch.setattr(publish_models.sync_bucket, "make_api", lambda: RecordingHub())
    monkeypatch.setenv("HF_HOME", "/projects/a5k/public/hf")
    plan = ["--manifest", str(manifest_path), "--repo-root", str(root), "--plan"]
    assert publish_models.main(plan) == publish_models.EXIT_PENDING, "a plan with work to do is pending, not failed"
    run_dirs = [p for p in (root / "logs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1 and (run_dirs[0] / "manifest.yaml").read_text() == manifest_path.read_text()
    assert not (root / "exports").exists()


def test_local_files_ignores_dotfiles(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"12")
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".hidden").write_text("")
    assert publish_models.local_files(tmp_path) == {"a.safetensors": 2}


# --- Release logs: what an evaluation chain releases a revision on ------------------------------------------

# The line patterns of the metagaming campaign's release watcher, which reads these logs: a line this tool writes
# must match its pattern exactly, since the watcher takes no other line as a release.
VERIFIED_LINE = re.compile(r"^verified (\S+)@(\S+) ([0-9a-f]{40}) (\d+) tensors \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\s*$")
CHECK_LINE = re.compile(r"^c3 (\S+)@(\S+) ([0-9a-f]{40}) (PASS|FAIL) \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\s*$")
BASE_REVISIONS = ("pretraining_iter_5", "pretraining_iter_10", "midtraining_iter_2", "midtraining_iter_4")


def with_release(manifest_path: Path, root: Path, export_check: bool) -> tuple[Path, Path]:
    """Give the fixture's base model a release block: its verified log and, with ``export_check``, an export check
    whose spec is a file of the fixture repository. Returns the verified log and the check's log."""
    logs = root / "logs" / "release"
    release: dict = {"verified_log": str(logs / "verified.log")}
    if export_check:
        (root / "configs" / "c3.yaml").write_text("criteria: {}\n")
        release["export_check"] = {
            "spec": "configs/c3.yaml",
            "out_root": str(root / "c3"),
            "log": str(logs / "c3.log"),
            "tag": "c3",
            "walltime": "00:30:00",
        }
    set_manifest_value(manifest_path, ("models", 0, "release"), release)
    return logs / "verified.log", logs / "c3.log"


def base_publications(manifest) -> dict[str, "publish_models.Publication"]:
    """The base model's publications by revision."""
    return {p.revision: p for p in publish_models.plan(manifest) if p.model.repo == "org/arm-base"}


def write_check_result(publication, verdict: str, export: Path | None = None) -> None:
    """Stands in for the export check's judge, which needs the checkpoint, the export and a node's GPUs: its
    result file, where the judge writes it and with the fields a reader knows it by."""
    check = publication.model.release.export_check
    out_dir = publish_models.export_check_dir(publication, check)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = export_check_result.spec_digest(check.spec)
    export_check_result.result_path(out_dir, digest).write_text(
        json.dumps(
            {
                "format": export_check_result.RESULT_FORMAT,
                "verdict": verdict,
                "spec": {"sha256": digest},
                "export": str(export or publication.hf_dir),
                "checkpoint": str(publication.source),
            }
        )
    )


def published_with_release(campaign, monkeypatch, export_check: bool):
    """The fixture campaign with the base model's release block, after one pass that exported and uploaded
    everything: the repository root, the manifest, the Hub, W&B, and the two logs."""
    root, _, manifest_path = campaign
    verified_log, check_log = with_release(manifest_path, root, export_check)
    manifest = publish_models.load_manifest(manifest_path, root)
    hub, wandb = RecordingHub(), RecordingWandb({})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "first", True, (), "all")
    return root, manifest, hub, wandb, verified_log, check_log, outcome


def test_manifest_reads_a_models_release_block(campaign):
    """A model without the block is released by nothing this tool records; with it, the verified log alone or an
    export check too, whose spec is a file of the repository."""
    root, _, manifest_path = campaign
    assert [m.release for m in publish_models.load_manifest(manifest_path, root).models] == [None, None]
    verified_log, _ = with_release(manifest_path, root, export_check=False)
    base, think = publish_models.load_manifest(manifest_path, root).models
    assert base.release == publish_models.Release(verified_log=verified_log, export_check=None)
    assert think.release is None
    _, check_log = with_release(manifest_path, root, export_check=True)
    check = publish_models.load_manifest(manifest_path, root).models[0].release.export_check
    assert check == publish_models.ExportCheck(
        spec=root / "configs" / "c3.yaml", out_root=root / "c3", log=check_log, tag="c3", walltime="00:30:00"
    )


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda release: release.update(extra=1), "extra"),
        (lambda release: release.pop("verified_log"), "verified_log"),
        (lambda release: release["export_check"].update(spec="configs/absent.yaml"), "does not exist"),
        (lambda release: release["export_check"].update(tag="verified"), "one word other than 'verified'"),
        (lambda release: release["export_check"].update(tag="two words"), "one word other than 'verified'"),
        (lambda release: release["export_check"].update(walltime=1800), "walltime"),
        (lambda release: release["export_check"].pop("log"), "log"),
    ],
    ids=[
        "unknown key",
        "no verified log",
        "spec absent",
        "the verified tag",
        "two words",
        "numeric walltime",
        "no log",
    ],
)
def test_manifest_refuses_a_malformed_release_block(campaign, edit, match):
    """A tag equal to the verified log's would let a line of one log be read as the other's, and a check without
    its spec could judge nothing."""
    root, _, manifest_path = campaign
    with_release(manifest_path, root, export_check=True)
    raw = yaml.safe_load(manifest_path.read_text())
    edit(raw["models"][0]["release"])
    manifest_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(publish_models.ManifestError, match=match):
        publish_models.load_manifest(manifest_path, root)


def test_a_release_line_is_one_the_watcher_accepts_and_is_written_once_per_commit(tmp_path):
    """The watcher decides by the newest line for a revision, so a line is appended only when it says something
    new: another commit or another verdict."""
    log, label = tmp_path / "logs" / "verified.log", "org/arm-base@pretraining_iter_5"
    first, second = "a" * 40, "b" * 40
    assert publish_models.record_release_line(log, "verified", label, first, "6243 tensors")
    line = log.read_text()
    assert line.endswith("\n") and VERIFIED_LINE.match(line).groups() == (
        "org/arm-base",
        "pretraining_iter_5",
        first,
        "6243",
    )
    assert not publish_models.record_release_line(log, "verified", label, first, "6243 tensors")
    assert publish_models.record_release_line(
        log, "verified", "org/arm-base@pretraining_iter_50", first, "6243 tensors"
    )
    assert publish_models.record_release_line(log, "verified", label, second, "6243 tensors")
    assert len(log.read_text().splitlines()) == 3
    newest = publish_models.last_release_line(log, "verified", label)
    assert publish_models.release_line_fields(newest) == (second, ["6243", "tensors"]), "the newest line decides"
    assert publish_models.last_release_line(log, "verified", "org/arm-base@pretraining_iter_500") is None

    check_log = tmp_path / "logs" / "c3.log"
    assert publish_models.record_release_line(check_log, "c3", label, first, "PASS")
    assert publish_models.record_release_line(check_log, "c3", label, first, "FAIL"), "another verdict is news"
    assert [CHECK_LINE.match(line).group(4) for line in check_log.read_text().splitlines()] == ["PASS", "FAIL"]


def test_a_published_revision_is_recorded_as_verified_at_the_commit_that_holds_its_export(campaign, monkeypatch):
    """One line per revision of the model that has a release block, naming the commit the revision is at once that
    commit is found to hold the export; a later pass that finds the revision at the same commit adds nothing."""
    root, manifest, hub, wandb, verified_log, _, outcome = published_with_release(campaign, monkeypatch, False)
    assert outcome == PassOutcome(pending=0, failed=0)
    recorded = {m.group(2): m.groups() for m in map(VERIFIED_LINE.match, verified_log.read_text().splitlines())}
    assert set(recorded) == set(BASE_REVISIONS), "every revision of the base model, and none of the think model's"
    for revision, (repo, _, commit, tensors) in recorded.items():
        assert (repo, commit, tensors) == ("org/arm-base", hub.heads[("org/arm-base", revision)], "1")
    before = verified_log.read_text()
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "second", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    assert verified_log.read_text() == before


def test_a_revision_that_moves_to_another_commit_is_verified_again(campaign, monkeypatch):
    root, manifest, hub, wandb, verified_log, _, _ = published_with_release(campaign, monkeypatch, False)
    moved = base_publications(manifest)["pretraining_iter_5"]
    earlier = hub.heads[("org/arm-base", moved.revision)]
    publish_models.upload(hub, moved)
    later = hub.heads[("org/arm-base", moved.revision)]
    assert later != earlier
    assert publish_models.publish_pass(
        manifest, root, hub, wandb, root / "logs" / "second", True, (), "all"
    ) == PassOutcome(pending=0, failed=0)
    commits = [
        m.group(3)
        for m in map(VERIFIED_LINE.match, verified_log.read_text().splitlines())
        if m.group(2) == moved.revision
    ]
    assert commits == [earlier, later]


def test_a_renamed_repository_is_released_on_the_lines_written_under_its_former_name(campaign, monkeypatch):
    """A rename keeps every commit, so the lines under the former name still describe each revision. After the rename
    and the move of the local directories to the new name, a pass reads no export again and writes no line."""
    root, manifest, hub, wandb, verified_log, check_log, _ = published_with_release(campaign, monkeypatch, True)
    for publication in base_publications(manifest).values():
        write_check_result(publication, "PASS")
        assert publish_models.record_export_check(
            publication, hub.heads[("org/arm-base", publication.revision)], set()
        )
    before = (verified_log.read_text(), check_log.read_text())
    hub.move_repo("org/arm-base", "org/renamed-base")
    _, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 0, "repo"), "org/renamed-base")
    set_manifest_value(manifest_path, ("models", 0, "formerly"), "org/arm-base")
    renamed = publish_models.load_manifest(manifest_path, root)
    (renamed.export_root / "arm-base").rename(renamed.export_root / "renamed-base")
    (root / "c3" / "arm-base").rename(root / "c3" / "renamed-base")
    outcome = publish_models.publish_pass(renamed, root, hub, wandb, root / "logs" / "second", True, (), "all")
    assert outcome == PassOutcome(pending=0, failed=0)
    assert (verified_log.read_text(), check_log.read_text()) == before


def test_a_renamed_repositorys_card_names_its_former_id_under_its_title(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 0, "formerly"), "org/old-base")
    manifest = publish_models.load_manifest(manifest_path, root)
    card = publish_models.render_model_card(manifest, manifest.models[0], [])
    assert "\n# arm-base\n\nFormerly `org/old-base`.\n\n" in card


def test_a_card_ends_with_the_name_the_model_had_in_the_study_its_manifest_names(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("card", "original_name_study"), "the arm study")
    set_manifest_value(manifest_path, ("models", 0, "original_name"), "Arm-Norm (base model)")
    manifest = publish_models.load_manifest(manifest_path, root)
    card = publish_models.render_model_card(manifest, manifest.models[0], [])
    assert card.endswith("\n## Original name\n\nIn the arm study this model was called **Arm-Norm (base model)**.\n")
    assert publish_models.markdown_sections(card)[-1] == "Original name"


def test_a_card_whose_model_names_no_original_name_has_no_such_section(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("card", "original_name_study"), "the arm study")
    manifest = publish_models.load_manifest(manifest_path, root)
    assert "## Original name" not in publish_models.render_model_card(manifest, manifest.models[0], [])


def test_manifest_refuses_an_original_name_without_the_study_it_was_given_in(campaign):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 0, "original_name"), "Arm-Norm (base model)")
    with pytest.raises(publish_models.ManifestError, match="original_name needs the card's original_name_study"):
        publish_models.load_manifest(manifest_path, root)


@pytest.mark.parametrize("name", ["", "  ", None])
def test_manifest_refuses_an_original_name_that_names_nothing(campaign, name):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("card", "original_name_study"), "the arm study")
    set_manifest_value(manifest_path, ("models", 0, "original_name"), name)
    with pytest.raises(publish_models.ManifestError, match="original_name must be a name"):
        publish_models.load_manifest(manifest_path, root)


@pytest.mark.parametrize(("formerly", "match"), [("org/arm-base", "own id"), ("no-namespace", "formerly must be")])
def test_manifest_refuses_a_former_id_that_is_its_own_or_no_hub_id(campaign, formerly, match):
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("models", 0, "formerly"), formerly)
    with pytest.raises(publish_models.ManifestError, match=match):
        publish_models.load_manifest(manifest_path, root)


@pytest.mark.parametrize("cluster", ["isambard", "verda"])
def test_a_manifest_reads_its_paths_through_the_relocation_map_it_names_for_this_cluster(
    campaign, monkeypatch, cluster
):
    """One manifest serves both clusters: on a cluster its ``relocate`` names, the export root, the log directory and
    the Hugging Face home move as the map says, and on any other cluster they stay as written."""
    monkeypatch.setenv("GEODESIC_CLUSTER", cluster)
    root, _, manifest_path = campaign
    (manifest_path.parent / "to_verda.yaml").write_text(
        yaml.safe_dump({"/projects/a5k/public": "/shared/geodesic", str(root / "exports"): str(root / "moved")})
    )
    set_manifest_value(manifest_path, ("relocate",), {"verda": "to_verda.yaml"})
    manifest = publish_models.load_manifest(manifest_path, root)
    relocated = cluster == "verda"
    assert manifest.export_root == root / ("moved" if relocated else "exports")
    assert manifest.log_dir == root / "logs", "a path no prefix of the map covers stays as written"
    assert manifest.hf_home == Path("/shared/geodesic/hf" if relocated else "/projects/a5k/public/hf")


@pytest.mark.parametrize(
    ("relocate", "match"),
    [(["to_verda.yaml"], "relocate must map"), ({"verda": "missing.yaml"}, "relocate.verda")],
)
def test_manifest_refuses_a_relocation_that_names_no_map_file_by_cluster(campaign, monkeypatch, relocate, match):
    monkeypatch.setenv("GEODESIC_CLUSTER", "verda")
    root, _, manifest_path = campaign
    set_manifest_value(manifest_path, ("relocate",), relocate)
    with pytest.raises(publish_models.ManifestError, match=match):
        publish_models.load_manifest(manifest_path, root)


def test_a_commit_holding_other_weights_than_the_export_is_not_recorded_as_verified(campaign, monkeypatch, caplog):
    """Two exports of one architecture agree in file names and sizes, so a revision can look published while its
    commit holds another checkpoint's weights. The verified line compares content, and such a revision is an
    error of the pass, with no line."""
    root, _, manifest_path = campaign
    manifest = publish_models.load_manifest(manifest_path, root)
    hub, wandb = RecordingHub(), RecordingWandb({})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "first", True, (), "all")
    verified_log, _ = with_release(manifest_path, root, export_check=False)
    manifest = publish_models.load_manifest(manifest_path, root)
    wrong = base_publications(manifest)["pretraining_iter_10"]
    for holder in (wrong.revision, hub.heads[("org/arm-base", wrong.revision)]):
        tree = hub.trees[("org/arm-base", holder)]
        hub.trees[("org/arm-base", holder)] = {
            name: (held[0], "0" * 64) if isinstance(held, tuple) else held for name, held in tree.items()
        }
    with caplog.at_level(logging.ERROR):
        outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "second", True, (), "all")
    assert outcome == PassOutcome(pending=1, failed=1)
    assert "holds another model-00001-of-00001.safetensors than the export's" in caplog.text
    recorded = {m.group(2) for m in map(VERIFIED_LINE.match, verified_log.read_text().splitlines())}
    assert recorded == set(BASE_REVISIONS) - {wrong.revision}


def test_a_published_revision_whose_export_lacks_the_end_of_turn_id_is_an_error_with_no_verified_line(
    campaign, monkeypatch, caplog
):
    """Once the Hub holds a revision, no pass exports it again. The manifest asks for the end-of-turn id. For a model
    with a release block, each pass then reports a revision without it as an error. The revision gets no verified
    line."""
    root, _, manifest_path = campaign
    _, _, hub, wandb, verified_log, _, _ = published_with_release(campaign, monkeypatch, False)
    verified_log.unlink()
    set_manifest_value(manifest_path, EOS_IN_CONFIG_JSON, True)
    manifest = publish_models.load_manifest(manifest_path, root)
    monkeypatch.setattr(publish_models, "run_export", refusing_export("is on the Hub and was exported again"))
    with caplog.at_level(logging.ERROR):
        outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "second", True, (), "all")
    assert outcome == PassOutcome(pending=len(BASE_REVISIONS), failed=len(BASE_REVISIONS))
    assert "published, but there is no verified export" in caplog.text
    assert "eos_in_config_json" in caplog.text
    assert not verified_log.exists()


def test_rolling_queues_one_export_check_per_export_and_records_each_verdict_at_the_verified_commit(
    campaign, monkeypatch
):
    """The check judges the local export, so a rolling pass queues it once the export verifies, one job per
    export. Until the judge has written its result the revision waits, without the pass that queued the job
    reading it as a job that left the queue. The verdict is then recorded for the commit the verified line names,
    a FAIL as much as a PASS, and never twice."""
    root, manifest, hub, wandb, verified_log, check_log, outcome = published_with_release(campaign, monkeypatch, True)
    assert outcome == PassOutcome(pending=4, failed=0), "published and verified, each waiting for its check"
    assert len(verified_log.read_text().splitlines()) == 4 and not check_log.exists()

    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "rolling", True, (), "rolling")
    assert outcome == PassOutcome(pending=4, failed=0)
    publications = base_publications(manifest)
    check = manifest.models[0].release.export_check
    assert sorted(command[2:] for command in submitted) == sorted(
        [
            f"--job-name=hubcheck-arm-base-{revision}",
            "--dependency=singleton",
            publish_models.CHECK_SBATCH,
            str(check.spec),
            str(publication.source),
            str(publication.hf_dir),
            str(root / "c3" / "arm-base" / revision),
        ]
        for revision, publication in publications.items()
    )
    assert {command[1] for command in submitted} == {"--time=00:30:00"}

    queued = "\n".join(f"hubcheck-arm-base-{revision}" for revision in BASE_REVISIONS)
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission(queued, submitted))
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "queued", True, (), "rolling")
    assert outcome == PassOutcome(pending=4, failed=0) and len(submitted) == 4, "a queued check is left to its job"

    for revision, publication in publications.items():
        write_check_result(publication, "FAIL" if revision == "midtraining_iter_2" else "PASS")
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    for run in ("judged", "again"):
        outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / run, True, (), "rolling")
        assert outcome == PassOutcome(pending=0, failed=0) and len(submitted) == 4
    verified = {m.group(2): m.group(3) for m in map(VERIFIED_LINE.match, verified_log.read_text().splitlines())}
    judged = [CHECK_LINE.match(line).groups() for line in check_log.read_text().splitlines()]
    assert sorted(judged) == sorted(
        ("org/arm-base", revision, verified[revision], "FAIL" if revision == "midtraining_iter_2" else "PASS")
        for revision in BASE_REVISIONS
    )


def test_a_submitting_pass_queues_the_check_of_a_verified_export_before_its_upload(campaign, monkeypatch):
    """The check judges the export and not the Hub's copy, so it is queued as soon as the export verifies; nothing
    is uploaded by a pass that only submits, and the lines wait for the upload."""
    root, _, manifest_path = campaign
    verified_log, check_log = with_release(manifest_path, root, export_check=True)
    manifest = publish_models.load_manifest(manifest_path, root)
    hub, wandb = RecordingHub(), RecordingWandb({})
    monkeypatch.setattr(publish_models, "run_export", fake_export)
    publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "export", True, (), "export")
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "submit", True, (), "submit")
    assert outcome == PassOutcome(pending=6, failed=0)
    assert sorted(command[2] for command in submitted) == sorted(
        f"--job-name=hubcheck-arm-base-{revision}" for revision in BASE_REVISIONS
    )
    assert hub.calls == [] and not verified_log.exists() and not check_log.exists()


def test_an_export_check_job_that_left_the_queue_without_a_result_is_reported_and_not_resubmitted(
    campaign, monkeypatch, caplog
):
    root, manifest, hub, wandb, _, check_log, _ = published_with_release(campaign, monkeypatch, True)
    submitted: list[list[str]] = []
    monkeypatch.setattr(publish_models.subprocess, "run", fake_submission("", submitted))
    publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "rolling", True, (), "rolling")
    assert len(submitted) == 4
    with caplog.at_level(logging.ERROR):
        outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "later", True, (), "rolling")
    assert outcome == PassOutcome(pending=4, failed=4) and len(submitted) == 4
    assert "export check job 4242 left the queue without finishing: it wrote no result" in caplog.text
    assert publish_models.CHECK_JOB_LOG.format(job="4242") in caplog.text
    assert not check_log.exists()


@pytest.mark.parametrize(
    ("verdict", "another_export", "match"),
    [
        ("NOT EVALUATED", False, "could not evaluate it"),
        ("PASS", True, "is not the export check asked about"),
    ],
    ids=["a check that could not evaluate", "a result for another export"],
)
def test_a_result_that_is_no_verdict_on_the_export_writes_no_line(
    campaign, monkeypatch, caplog, tmp_path, verdict, another_export, match
):
    """Neither is a verdict on this export: the pass reports each and the check's log gains no line for it."""
    root, manifest, hub, wandb, _, check_log, _ = published_with_release(campaign, monkeypatch, True)
    publications = base_publications(manifest)
    for revision, publication in publications.items():
        odd = revision == "pretraining_iter_5"
        write_check_result(
            publication, verdict if odd else "PASS", tmp_path / "elsewhere" if odd and another_export else None
        )
    with caplog.at_level(logging.ERROR):
        outcome = publish_models.publish_pass(manifest, root, hub, wandb, root / "logs" / "judged", True, (), "all")
    assert outcome == PassOutcome(pending=1, failed=1) and match in caplog.text
    assert {CHECK_LINE.match(line).group(2) for line in check_log.read_text().splitlines()} == set(BASE_REVISIONS) - {
        "pretraining_iter_5"
    }


def test_the_clueless_norm_models_are_released_on_the_logs_the_evaluation_chain_reads():
    """Each Clueless-Norm model on its verified line and the export check's verdict, in two logs of one directory, its
    check judged by its own spec (a base export's, a think export's); the SFT arm's model, which nothing releases this
    way, on neither."""
    manifest = publish_models.load_manifest(CAMPAIGN_MANIFESTS["metagaming_filtering"], _REPO_ROOT)
    releases = {model.repo.split("/")[1]: model.release for model in manifest.models}
    base, think = releases["vea_study_30b_filtered_base"], releases["vea_study_30b_filtered_base_filtered_sft"]
    assert base.verified_log == think.verified_log and base.verified_log.name == "verified.log"
    checks = _REPO_ROOT / "configs" / "metagaming_filtering" / "30b_clueless_norm" / "checks"
    for release, spec in ((base, "c3_export_check.yaml"), (think, "c3_export_check_think.yaml")):
        check = release.export_check
        assert check.log == base.verified_log.with_name("c3.log") and check.tag == "c3"
        assert (check.spec, check.out_root) == (checks / spec, base.export_check.out_root)
    assert releases["mf_30b_sft_luna_2plus"] is None
