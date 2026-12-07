# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Write the run configs and launch scripts of the IPT and SPT pretraining arms from their spec and their corpora.

The two arms train the same model from scratch for the same number of steps on the same schedule. They differ in the
corpora they read: each arm reads one tokenised corpus for every group of the build, weighted by token count. The spec
(``arms.yaml``) fixes the settings that the arms share and where their corpora are. The generator reads each corpus's token count from the provenance file that
``scripts/data/count_idx_tokens.py`` wrote beside it, and decides what a spec cannot:

* ``train_iters``: the smallest number of steps that reaches ``target_tokens``. Both arms take the same number, and the
  generator refuses a spec whose corpora hold fewer samples than that, because a shorter run is a decision for the spec.
* the blend: whole-sample counts that sum to ``train_iters * global_batch_size``, in proportion to the corpora's tokens,
  each one a count that Megatron builds exactly (``scripts/data/blend_samples.py``) and none above the samples its corpus
  holds, so that no corpus is read twice.
* ``checkpoint.save_steps``: every ``save_every_tokens`` tokens, and the last step.

The generator itself fixes how a run saves and reads: the ``single`` sampler, no end-of-run save, a save with optimizer
state at each of the ``save_steps`` and none pruned, and a resume from the run's own save.

It writes ``<arm>_pretrain.yaml``, an overlay of the spec's ``run_base_config``, ``<arm>_resume.yaml``, the config of the
links after the first, and ``<arm>_launch.sh`` beside the spec. The launch script submits the chain of jobs that trains
the arm, behind a held gate job that a person releases. The jobs share one name and run one at a time, and each resumes
from the save of the one before.

It also writes ``<arm>_segments.yaml`` and ``<arm>_segments_launch.sh``, a short run of each arm: the arm's own config
stopped after ``segments.steps`` steps, with no checkpoint, its own cache folder and its own W&B run, and the script that
submits it as one job. It keeps the arm's ``train_iters`` and blend, so that the job builds the dataset that link 1 builds.
The loss of link 1 over the same steps is compared with the loss of the short run.

Each entry of the spec's ``later_passes`` adds a pass: the same five files for each arm, named with ``_pass<N>`` before
the extension. Pass N continues the arm from the last save of pass N-1 to N times the steps of pass 1, with its optimizer
state and schedule, and reads the same blend once more in the order of the pass's own seed. Its config is the arm's
pass-1 config with the declared keys of ``later_pass_config`` changed and no other. Its segments job is the first-step
reference: link 1's config stopped ``segments.steps`` steps after the pass starts, with no save.

    python configs/ipt_spt/generate_arm_configs.py configs/ipt_spt/arms.yaml

Catalogue:
    ArmsError: a spec or a corpus that the generator refuses.
    load_spec: read and check the spec.
    corpus_prefixes: the corpora of one arm, in group order.
    corpus_tokens: the token count that a corpus's provenance records.
    plan_iterations: the steps both arms take.
    arm_blend: the interleaved weights and prefixes of one arm's blend.
    save_steps: the steps at which a run saves.
    pass_file: the name of a generated file of one pass.
    pass_run: the run name of one arm in one pass.
    arm_config: the run config of one arm.
    later_pass_config: the run config of one arm in a pass after the first.
    resume_config: the config of the links of one arm after the first.
    segments_config: the config of one arm's segments job.
    generated_note: the line that heads a generated file.
    launch_script: the script that submits one arm's chain.
    segments_launch_script: the script that submits one arm's segments job.
    generate: every file the spec asks for, as text by path.
    main: write them.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import stat
import sys
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from scripts.data.blend_samples import apportion, samples_in, settle_on_megatron_targets  # noqa: E402
from scripts.mapping_keys import require_keys  # noqa: E402
from scripts.mapping_values import (  # noqa: E402
    require_absolute_path,
    require_int,
    require_number,
    require_string,
    require_walltime,
)


PROVENANCE_SUFFIX = ".provenance.json"
CONFIG_NAME = "{arm}_pretrain.yaml"
RESUME_NAME = "{arm}_resume.yaml"
LAUNCH_NAME = "{arm}_launch.sh"
SEGMENTS_NAME = "{arm}_segments.yaml"
SEGMENTS_LAUNCH_NAME = "{arm}_segments_launch.sh"
# Appended to an arm's run name for the run name, the cache folder and the job name of its segments job.
SEGMENTS_SUFFIX = "_segments"
# The longest job that the queue accepts, and the minutes that a job needs after its exit time to save and end.
MAX_WALL_MINUTES = 24 * 60
SAVE_AND_EXIT_MINUTES = 30
# The decay styles that the spec may name. Megatron reads the style only after the warm-up, so a style that it does not
# know would stop a run at its first step after that, and a decaying style needs a minimum learning rate that the spec
# does not state.
DECAY_STYLES = ("constant",)

SPEC_KEYS = {
    "run_base_config",
    "tokenizer_model",
    "sequence_length",
    "global_batch_size",
    "micro_batch_size",
    "target_tokens",
    "learning_rate",
    "lr_decay_style",
    "warmup_iterations",
    "weight_decay",
    "save_every_tokens",
    "exit_duration_in_mins",
    "launch",
    "segments",
    "wandb",
    "corpora_root",
    "corpus_template",
    "groups",
    "checkpoint_root",
    "cache_root",
    "arms",
    "seed",
    "later_passes",
}
LAUNCH_KEYS = {"nodes", "gpus_per_node", "data_parallel_size", "links", "time_limit", "model", "mode", "env_file"}
SEGMENTS_KEYS = {"steps", "time_limit"}
WANDB_KEYS = {"entity", "project", "save_dir"}
LATER_PASS_KEYS = {"seed", "distributed_timeout_minutes", "num_workers", "runs"}


class ArmsError(ValueError):
    """A spec or a corpus that the generator refuses."""


def load_spec(path: Path) -> dict[str, Any]:
    """The spec at ``path``, checked: every key present and none unknown, the numbers in range, the paths absolute, the
    groups distinct, and the launch layout equal to the data-parallel size it implies.

    Raises:
        ArmsError: A fault in the spec, named with its place.
    """
    spec = yaml.safe_load(path.read_text())
    where = str(path)
    require_keys(spec, where, SPEC_KEYS, error=ArmsError)
    require_keys(spec["launch"], f"{where}: launch", LAUNCH_KEYS, error=ArmsError)
    require_keys(spec["segments"], f"{where}: segments", SEGMENTS_KEYS, error=ArmsError)
    require_keys(spec["wandb"], f"{where}: wandb", WANDB_KEYS, error=ArmsError)
    for key in ("sequence_length", "global_batch_size", "micro_batch_size", "target_tokens", "save_every_tokens"):
        require_int(spec[key], f"{where}: {key}", 1, error=ArmsError)
    require_int(spec["warmup_iterations"], f"{where}: warmup_iterations", 0, error=ArmsError)
    require_int(spec["exit_duration_in_mins"], f"{where}: exit_duration_in_mins", 1, error=ArmsError)
    require_number(spec["learning_rate"], f"{where}: learning_rate", 0, inclusive=False, error=ArmsError)
    style = require_string(spec["lr_decay_style"], f"{where}: lr_decay_style", error=ArmsError)
    if style not in DECAY_STYLES:
        raise ArmsError(
            f"{where}: lr_decay_style {style!r} is not supported, only {list(DECAY_STYLES)}: a decaying style needs a "
            "minimum learning rate, which the spec does not state"
        )
    require_number(spec["weight_decay"], f"{where}: weight_decay", 0, inclusive=True, error=ArmsError)
    for key in ("nodes", "gpus_per_node", "data_parallel_size", "links"):
        require_int(spec["launch"][key], f"{where}: launch.{key}", 1, error=ArmsError)
    require_int(spec["segments"]["steps"], f"{where}: segments.steps", 1, error=ArmsError)
    _wall_limit(spec["segments"]["time_limit"], f"{where}: segments.time_limit")
    for key in ("tokenizer_model", "corpora_root", "checkpoint_root", "cache_root"):
        require_absolute_path(spec[key], f"{where}: {key}", error=ArmsError)
    require_absolute_path(spec["wandb"]["save_dir"], f"{where}: wandb.save_dir", error=ArmsError)
    for key in ("run_base_config", "corpus_template"):
        require_string(spec[key], f"{where}: {key}", error=ArmsError)
    limit = _wall_limit(spec["launch"]["time_limit"], f"{where}: launch.time_limit")
    if spec["exit_duration_in_mins"] + SAVE_AND_EXIT_MINUTES > limit:
        raise ArmsError(
            f"{where}: a job that exits {spec['exit_duration_in_mins']} minutes after it starts needs {SAVE_AND_EXIT_MINUTES} "
            f"more to save and end, and launch.time_limit {spec['launch']['time_limit']} allows {limit}"
        )
    if not spec["groups"] or len(set(spec["groups"])) != len(spec["groups"]):
        raise ArmsError(f"{where}: groups must be a non-empty list of distinct names, got {spec['groups']}")
    if not spec["arms"]:
        raise ArmsError(f"{where}: arms names no arm")
    runs = [
        require_keys(arm, f"{where}: arms.{name}", {"run"}, error=ArmsError)["run"]
        for name, arm in spec["arms"].items()
    ]
    if len(set(runs)) != len(runs):
        raise ArmsError(f"{where}: two arms share a run name: {runs}")
    seeds = [require_int(spec["seed"], f"{where}: seed", 0, error=ArmsError)]
    if not isinstance(spec["later_passes"], list):
        raise ArmsError(f"{where}: later_passes must be a list, got {spec['later_passes']!r}")
    for number, entry in enumerate(spec["later_passes"], start=2):
        place = f"{where}: later_passes[{number - 2}] (pass {number})"
        require_keys(entry, place, LATER_PASS_KEYS, error=ArmsError)
        seeds.append(require_int(entry["seed"], f"{place}: seed", 0, error=ArmsError))
        require_int(entry["distributed_timeout_minutes"], f"{place}: distributed_timeout_minutes", 1, error=ArmsError)
        require_int(entry["num_workers"], f"{place}: num_workers", 1, error=ArmsError)
        require_keys(entry["runs"], f"{place}: runs", set(spec["arms"]), error=ArmsError)
        runs += [require_string(entry["runs"][arm], f"{place}: runs.{arm}", error=ArmsError) for arm in spec["arms"]]
    if len(set(seeds)) != len(seeds):
        raise ArmsError(f"{where}: two passes share a seed, so they would read the blend in one order: {seeds}")
    if len(set(runs)) != len(runs):
        raise ArmsError(f"{where}: two runs of the passes share a name: {runs}")
    launch = spec["launch"]
    gpus = launch["nodes"] * launch["gpus_per_node"]
    if gpus % launch["data_parallel_size"]:
        raise ArmsError(
            f"{where}: launch.data_parallel_size {launch['data_parallel_size']} does not divide the {gpus} GPUs"
        )
    return spec


def _wall_minutes(time_limit: Any, where: str) -> int:
    """The minutes of a SLURM time limit ``[D-]HH:MM:00``, which must have no seconds."""
    text = require_walltime(time_limit, where, error=ArmsError)
    days, _, clock = text.rpartition("-")
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    if seconds:
        raise ArmsError(f"{where} must be HH:MM:00, not {time_limit!r}")
    return (int(days or 0) * 24 + hours) * 60 + minutes


def _wall_limit(time_limit: Any, where: str) -> int:
    """The minutes of a SLURM time limit that the queue accepts, with ``where`` naming the key in any error."""
    minutes = _wall_minutes(time_limit, where)
    if minutes > MAX_WALL_MINUTES:
        raise ArmsError(f"{where} {time_limit} is longer than the queue's {MAX_WALL_MINUTES} minutes")
    return minutes


def corpus_prefixes(spec: dict[str, Any], arm: str) -> list[str]:
    """The extension-less prefix of each corpus of ``arm``, in the order of the spec's groups."""
    return [
        str(Path(spec["corpora_root"]) / spec["corpus_template"].format(group=group, arm=arm))
        for group in spec["groups"]
    ]


def corpus_tokens(prefix: str) -> int:
    """The tokens that the provenance beside the corpus at ``prefix`` records, separators included.

    Raises:
        ArmsError: The provenance file is missing or does not state a token total.
    """
    path = Path(prefix + PROVENANCE_SUFFIX)
    if not path.is_file():
        raise ArmsError(f"the corpus {prefix} has no provenance file {path}: it is not tokenised yet")
    total = json.loads(path.read_text()).get("totals", {}).get("total_tokens")
    return require_int(total, f"{path}: totals.total_tokens", 1, error=ArmsError)


def plan_iterations(spec: dict[str, Any], tokens_by_arm: dict[str, list[int]]) -> int:
    """The steps both arms take: the fewest that reach ``target_tokens``.

    An arm's blend reads each sample of its corpora at most once (``samples_in``), so an arm holds samples for a number of
    steps.

    Raises:
        ArmsError: An arm holds samples for fewer steps than the target needs. The spec's ``target_tokens`` is the place
            to ask for a shorter run.
    """
    per_step = spec["sequence_length"] * spec["global_batch_size"]
    wanted = math.ceil(spec["target_tokens"] / per_step)
    held = {
        arm: sum(samples_in(tokens, spec["sequence_length"]) for tokens in counts) // spec["global_batch_size"]
        for arm, counts in tokens_by_arm.items()
    }
    short = {arm: steps for arm, steps in held.items() if steps < wanted}
    if short:
        raise ArmsError(
            f"target_tokens {spec['target_tokens']} needs {wanted} steps of {per_step} tokens, and the corpora of {short} "
            "hold samples for fewer (steps by arm). Lower target_tokens in the spec to train fewer steps"
        )
    return wanted


def arm_blend(spec: dict[str, Any], prefixes: list[str], tokens: list[int], train_iters: int) -> list[str]:
    """The interleaved ``[weight, prefix, ...]`` blend of one arm, weighted in whole samples summing to
    ``train_iters * global_batch_size``.

    Raises:
        ArmsError: A corpus would be read past its own samples.
    """
    total = train_iters * spec["global_batch_size"]
    counts = settle_on_megatron_targets(apportion(total, tokens), total)
    blend: list[str] = []
    for prefix, count, held_tokens in zip(prefixes, counts, tokens):
        held = samples_in(held_tokens, spec["sequence_length"])
        if count > held:
            raise ArmsError(
                f"the blend draws {count} samples from {prefix}, which holds {held}, so it would be read twice"
            )
        blend += [str(count), prefix]
    return blend


def save_steps(spec: dict[str, Any], train_iters: int) -> list[int]:
    """The steps that follow every ``save_every_tokens`` tokens, rounded up to a step, then the last step."""
    per_step = spec["sequence_length"] * spec["global_batch_size"]
    steps = []
    point = 1
    while math.ceil(point * spec["save_every_tokens"] / per_step) < train_iters:
        steps.append(math.ceil(point * spec["save_every_tokens"] / per_step))
        point += 1
    return [*steps, train_iters]


def pass_file(template: str, arm: str, number: int) -> str:
    """The name of the generated file ``template`` (one of the ``*_NAME`` constants) of ``arm`` in pass ``number``: the
    pass-1 name, with ``_pass<number>`` before the extension for a later pass."""
    name = template.format(arm=arm)
    if number == 1:
        return name
    stem, extension = name.rsplit(".", 1)
    return f"{stem}_pass{number}.{extension}"


def pass_run(spec: dict[str, Any], arm: str, number: int) -> str:
    """The run name of ``arm`` in pass ``number``: the arm's ``run`` for pass 1, and the pass's own entry after it."""
    return spec["arms"][arm]["run"] if number == 1 else spec["later_passes"][number - 2]["runs"][arm]


def arm_config(spec: dict[str, Any], arm: str, train_iters: int, blend: list[str]) -> dict[str, Any]:
    """The run config of ``arm``: an overlay of the spec's ``run_base_config`` with the run's own settings."""
    run = spec["arms"][arm]["run"]
    save = str(Path(spec["checkpoint_root"]) / run)
    launch = spec["launch"]
    return {
        "base_config": spec["run_base_config"],
        "launch_width": {
            "nodes": launch["nodes"],
            "gpus_per_node": launch["gpus_per_node"],
            "data_parallel_size": launch["data_parallel_size"],
        },
        "tokenizer": {"tokenizer_model": spec["tokenizer_model"]},
        "dataset": {
            "seq_length": spec["sequence_length"],
            "data_path": blend,
            "path_to_cache": str(Path(spec["cache_root"]) / run),
            "bin_idx_dataloader_type": "single",
            "seed": spec["seed"],
        },
        "model": {"seq_length": spec["sequence_length"]},
        "train": {
            "train_iters": train_iters,
            "global_batch_size": spec["global_batch_size"],
            "micro_batch_size": spec["micro_batch_size"],
            "exit_duration_in_mins": spec["exit_duration_in_mins"],
            "exit_interval": None,
            "exit_signal_handler": False,
        },
        "optimizer": {"lr": spec["learning_rate"]},
        "scheduler": {
            "lr_decay_style": spec["lr_decay_style"],
            "lr_warmup_iters": spec["warmup_iterations"],
            "lr_warmup_fraction": None,
            "lr_decay_iters": train_iters,
            "start_weight_decay": spec["weight_decay"],
            "end_weight_decay": spec["weight_decay"],
        },
        "checkpoint": {
            "save": save,
            "load": save,
            "save_interval": 0,
            "save_steps": save_steps(spec, train_iters),
            "save_optim": True,
            "save_rng": True,
            "most_recent_k": -1,
        },
        "logger": {
            "wandb_entity": spec["wandb"]["entity"],
            "wandb_project": spec["wandb"]["project"],
            "wandb_exp_name": run,
            "wandb_save_dir": spec["wandb"]["save_dir"],
            "tensorboard_dir": None,
        },
    }


def later_pass_config(spec: dict[str, Any], arm: str, number: int, first: dict[str, Any]) -> dict[str, Any]:
    """The run config of ``arm`` in pass ``number`` (2 or more): the arm's pass-1 config ``first`` with these keys
    changed and no other.

    * ``train.train_iters`` and ``scheduler.lr_decay_iters``: ``number`` times the steps of pass 1.
    * ``scheduler.override_opt_param_scheduler``: true, so that the loaded scheduler takes the config's values.
    * ``checkpoint.load`` and ``checkpoint.ckpt_step``: the run folder of the pass before and its last step, the
      origin of this pass. ``checkpoint.save``: the pass's own run folder.
    * ``checkpoint.save_steps``: the save steps of pass 1, each moved past the origin.
    * ``checkpoint.reset_data_position`` and ``checkpoint.data_origin_step``: the links of the pass read one window of
      the blend from the origin, which holds the samples of one pass.
    * ``dataset.seed``: the pass's seed, which orders that window. ``dataset.path_to_cache``: the pass's own folder.
      ``dataset.bin_idx_num_workers``: the pass's loader workers for each rank.
    * ``dist.distributed_timeout_minutes``: the pass's timeout.
    * ``logger.wandb_exp_name``: the pass's run name.
    """
    steps = first["train"]["train_iters"]
    origin = (number - 1) * steps
    entry = spec["later_passes"][number - 2]
    run = pass_run(spec, arm, number)
    config = copy.deepcopy(first)
    config["train"]["train_iters"] = number * steps
    config["scheduler"]["lr_decay_iters"] = number * steps
    config["scheduler"]["override_opt_param_scheduler"] = True
    config["checkpoint"].update(
        load=str(Path(spec["checkpoint_root"]) / pass_run(spec, arm, number - 1)),
        ckpt_step=origin,
        save=str(Path(spec["checkpoint_root"]) / run),
        save_steps=[origin + step for step in first["checkpoint"]["save_steps"]],
        reset_data_position=True,
        data_origin_step=origin,
    )
    config["dataset"]["seed"] = entry["seed"]
    config["dataset"]["path_to_cache"] = str(Path(spec["cache_root"]) / run)
    config["dataset"]["bin_idx_num_workers"] = entry["num_workers"]
    config["dist"] = {"distributed_timeout_minutes": entry["distributed_timeout_minutes"]}
    config["logger"]["wandb_exp_name"] = run
    return config


def resume_config(spec: dict[str, Any], arm: str, number: int) -> dict[str, Any]:
    """The config of the links of ``arm`` after the first, in pass ``number``: an overlay of the arm's config of that
    pass (``base_config`` names it beside this file) that makes a link end with an error when ``checkpoint.load`` holds
    no checkpoint. In a later pass it also loads the newest save of the pass's own run folder, in place of the last save
    of the pass before."""
    config: dict[str, Any] = {
        "base_config": pass_file(CONFIG_NAME, arm, number),
        "checkpoint": {"exit_on_missing_checkpoint": True},
    }
    if number > 1:
        config["checkpoint"].update(
            load=str(Path(spec["checkpoint_root"]) / pass_run(spec, arm, number)), ckpt_step=None
        )
    return config


def segments_config(spec: dict[str, Any], arm: str, number: int, steps: int) -> dict[str, Any]:
    """The config of the segments job of ``arm`` in pass ``number``, where pass 1 takes ``steps`` steps: an overlay of
    the arm's config of that pass (``base_config`` names it beside this file) that stops ``segments.steps`` steps after
    the pass starts and saves nothing, with its own W&B run name. The pass's ``train_iters``, blend and seed stay, so the
    job reads the data that link 1 reads.

    In pass 1 the job loads nothing and has its own cache folder. In a later pass it loads what link 1 loads, the last
    save of the pass before, and reads the pass's cache folder, where the pass's index is built before its first link.
    Megatron exits when the step is a multiple of ``train.exit_interval``, and the job starts at the pass's origin, so
    the interval is the origin plus ``segments.steps``.
    """
    run = pass_run(spec, arm, number) + SEGMENTS_SUFFIX
    if number == 1:
        return {
            "base_config": pass_file(CONFIG_NAME, arm, number),
            "dataset": {"path_to_cache": str(Path(spec["cache_root"]) / run)},
            "train": {"exit_interval": spec["segments"]["steps"]},
            "checkpoint": {"save": None, "load": None},
            "logger": {"wandb_exp_name": run},
        }
    return {
        "base_config": pass_file(CONFIG_NAME, arm, number),
        "train": {"exit_interval": (number - 1) * steps + spec["segments"]["steps"]},
        "checkpoint": {"save": None},
        "logger": {"wandb_exp_name": run},
    }


def _repo_path(path: Path) -> str:
    """``path`` relative to the repository root when it lies inside the repository, and absolute otherwise."""
    resolved = path.resolve()
    return str(resolved.relative_to(REPO_ROOT)) if REPO_ROOT in resolved.parents else str(resolved)


def generated_note(spec_path: Path) -> str:
    """The line that heads a generated file: the generator, the spec and what else it read."""
    generator = _repo_path(Path(__file__))
    return f"GENERATED by {generator} from {_repo_path(spec_path)} and the provenance of the corpora. Do not edit."


def _config_ref(spec_path: Path, name: str) -> str:
    """The path that a launch script gives the generated config ``name``: under the frozen copy when the spec lies in the
    repository, and where it was written otherwise."""
    path = spec_path.parent / name
    return f"$FROZEN/{_repo_path(path)}" if REPO_ROOT in path.resolve().parents else str(path.resolve())


def _frozen_preamble(spec: dict[str, Any]) -> str:
    """The lines that start every launch script: the frozen copy that the jobs run from, and the wrapper's settings."""
    return f"""set -euo pipefail
: "${{FROZEN:?FROZEN must name the frozen copy of the committed code}}"
test -f "$FROZEN/REVISION"
cd "$FROZEN"
export TMPDIR=/tmp
export ISAMBARD_ENV_OVERRIDES="$FROZEN/{spec["launch"]["env_file"]}"
"""


def launch_script(spec: dict[str, Any], arm: str, spec_path: Path, number: int) -> str:
    """The shell script that submits the chain of jobs of ``arm`` in pass ``number`` from a frozen copy of the committed
    code.

    A gate job of one node is submitted held, and the first link waits for it, so no link starts until a person runs
    ``scontrol release`` on the gate. Every link has the pass's run name, and the links run one at a time
    (``singleton``). Link 1 runs the arm's config of the pass and the later links run its resume config. The jobs run the
    configs that ``generate`` writes beside ``spec_path``: from the frozen copy when the spec lies in the repository, and
    from where they were written otherwise.
    """
    run = pass_run(spec, arm, number)
    launch = spec["launch"]
    config_name, resume_name = pass_file(CONFIG_NAME, arm, number), pass_file(RESUME_NAME, arm, number)
    config = _config_ref(spec_path, config_name)
    resume = _config_ref(spec_path, resume_name)
    return f"""#!/bin/bash
# {generated_note(spec_path)}
# Submits the {launch["links"]} jobs that train the {arm} arm ({run}), behind a gate job that is held. Each job resumes from the
# save of the one before, and each exits {spec["exit_duration_in_mins"]} minutes after it starts. Link 1 runs {config_name}, and the later links run
# {resume_name}, which ends a link that finds no save. No job starts until the gate is released:
#   scontrol release <gate job id>
# Usage: FROZEN=<frozen copy of the committed code> bash {pass_file(LAUNCH_NAME, arm, number)}
{_frozen_preamble(spec)}GATE=$(isambard_sbatch --hold --nodes=1 --time=00:05:00 --job-name={run}-gate --wrap true | grep -o '[0-9]*$')
echo "gate job $GATE is held; release it with: scontrol release $GATE"
for link in $(seq 1 {launch["links"]}); do
    dependency=singleton
    config="{resume}"
    if [ "$link" -eq 1 ]; then dependency="afterok:$GATE,singleton"; config="{config}"; fi
    isambard_sbatch --nodes={launch["nodes"]} --time={launch["time_limit"]} --job-name={run} --dependency="$dependency" \\
        pipeline_training_submit.sbatch "$config" {launch["model"]} {launch["mode"]} --disable-ft
done
"""


def segments_launch_script(spec: dict[str, Any], arm: str, spec_path: Path, number: int) -> str:
    """The shell script that submits the segments job of ``arm`` in pass ``number`` from a frozen copy of the committed
    code: one job of the arm's width with no gate and no chain, that runs the config of ``segments_config`` for
    ``segments.time_limit``."""
    run = pass_run(spec, arm, number) + SEGMENTS_SUFFIX
    launch = spec["launch"]
    config = _config_ref(spec_path, pass_file(SEGMENTS_NAME, arm, number))
    checkpoint = "with no checkpoint" if number == 1 else "with no save"
    return f"""#!/bin/bash
# {generated_note(spec_path)}
# Submits the segments job of the {arm} arm ({run}): the arm's config stopped after {spec["segments"]["steps"]} steps, {checkpoint}.
# Link 1 of the arm is compared with it over those steps. Usage: FROZEN=<frozen copy of the committed code> bash {pass_file(SEGMENTS_LAUNCH_NAME, arm, number)}
{_frozen_preamble(spec)}isambard_sbatch --nodes={launch["nodes"]} --time={spec["segments"]["time_limit"]} --job-name={run} \\
    pipeline_training_submit.sbatch "{config}" {launch["model"]} {launch["mode"]} --disable-ft
"""


def _yaml_file(spec_path: Path, config: dict[str, Any]) -> str:
    """``config`` as the text of a generated YAML file, headed by the generated note."""
    return f"# {generated_note(spec_path)}\n{yaml.safe_dump(config, sort_keys=False)}"


def generate(spec_path: Path) -> dict[Path, str]:
    """Every file that the spec at ``spec_path`` asks for, as text by path (beside the spec): for each arm and each pass
    the run config, the resume config, the launch script, the segments config and the segments launch script.

    Reads the spec and the provenance beside each corpus. Raises ``ArmsError`` for a fault in the spec, a corpus that is
    not tokenised, or a segments job that would run the whole run.
    """
    spec = load_spec(spec_path)
    prefixes = {arm: corpus_prefixes(spec, arm) for arm in spec["arms"]}
    tokens = {arm: [corpus_tokens(prefix) for prefix in prefixes[arm]] for arm in spec["arms"]}
    train_iters = plan_iterations(spec, tokens)
    if spec["segments"]["steps"] >= train_iters:
        raise ArmsError(f"segments.steps {spec['segments']['steps']} is not below the run's {train_iters} steps")
    files: dict[Path, str] = {}
    for arm in spec["arms"]:
        first = arm_config(spec, arm, train_iters, arm_blend(spec, prefixes[arm], tokens[arm], train_iters))
        for number in range(1, len(spec["later_passes"]) + 2):
            config = first if number == 1 else later_pass_config(spec, arm, number, first)
            texts = {
                CONFIG_NAME: _yaml_file(spec_path, config),
                RESUME_NAME: _yaml_file(spec_path, resume_config(spec, arm, number)),
                LAUNCH_NAME: launch_script(spec, arm, spec_path, number),
                SEGMENTS_NAME: _yaml_file(spec_path, segments_config(spec, arm, number, train_iters)),
                SEGMENTS_LAUNCH_NAME: segments_launch_script(spec, arm, spec_path, number),
            }
            for template, text in texts.items():
                files[spec_path.parent / pass_file(template, arm, number)] = text
    return files


def main(argv: list[str] | None = None) -> int:
    """Write the files that ``generate`` returns for the spec named on the command line; print what was written.

    Side effects: writes the run configs and launch scripts beside the spec, and marks each launch script executable.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("spec", type=Path, help="the spec, arms.yaml")
    args = parser.parse_args(argv)
    for path, text in generate(args.spec).items():
        path.write_text(text)
        if path.suffix == ".sh":
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
