"""Compare the gradient samples of runs that loaded the same weights and read the same batches
(``scripts/telemetry/grad_sample.py``), and label each run against the references.

Usage: ``python -m scripts.telemetry.grad_sample_report <config.yaml>``. A config holds exactly these keys:
- ``sample_root``: the folder that holds one sub-folder per run, as the callback wrote them
- ``references``: run folder names of three or more reference runs, the first being the one others are measured from
- ``runs``: a mapping of label to run folder name, for the runs to label
- ``iterations``: the sampled iterations, each a batch of its own at the same weights
- ``global_batch`` and ``production_batch``: the runs' global batch and the batch the noise is scaled to
- ``floor_factor``, ``noise_floor``, ``noise_factor``, ``noise_cap``, ``bias_limit``: the limits below
- ``output``: where the report is written as JSON

Per parameter group, on the sampled positions (``g_x,i`` is run x's sampled gradient of the group at iteration i, and
``a`` the first reference):
- e_i = |g_x,i - g_a,i| / |g_a,i|, the distance from the first reference
- f_i, the floor: the largest such distance between two references
- n, the sampling noise at the production batch, as the BF16-gradient probe's noise ratio |g_odd - g_even| / |g_odd +
  g_even|: N^2 = B |g_i - g_j|^2 / (2 P) and M^2 = g_i . g_j, both averaged over the batch pairs of every reference,
  M^2 set to 0 if negative, and n = N / sqrt(M^2 + N^2)
- c, the mean over batch pairs of the cosine between d_i = g_x,i - g_a,i and d_j, and the biased part B_i = sqrt(max(c,
  0)) x e_i
A group reads "below the floor" when e_i <= floor_factor x f_i at every iteration, "above the floor and small against
the sampling noise" when e_i <= min(max(noise_floor, noise_factor x n), noise_cap) and B_i <= bias_limit at every
iteration, and "numerics change" otherwise. A run takes its worst group's label. The references other than the first
are reported as runs too.

A group that matches no sampled parameter (a spec written for another model) is named in the report's
``empty_groups`` and left out of the statistics and of every label. A group that holds parameters and reads a distance
or a floor that is not finite (for example a first reference whose gradient of the group is all zero) is an error,
never a label.

Public names: ``load_run``, ``check_same_positions``, ``group_vectors``, ``distance``, ``finite_distances``,
``empty_groups``, ``noise_terms``, ``noise_ratio``, ``bias_cosine``, ``group_label``, ``load_vectors``,
``reference_statistics``, ``run_entry``, ``report``.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
from scripts.telemetry.param_groups import ParamGroup, required_group_index
from scripts.telemetry.telemetry_specs import read_spec, write_json


CONFIG_KEYS = {
    "sample_root",
    "references",
    "runs",
    "iterations",
    "global_batch",
    "production_batch",
    "floor_factor",
    "noise_floor",
    "noise_factor",
    "noise_cap",
    "bias_limit",
    "output",
}
BELOW, SMALL, CHANGE = "below the floor", "above the floor and small against the sampling noise", "numerics change"
LABEL_ORDER = [BELOW, SMALL, CHANGE]


def _merge(parts: list[tuple[torch.Tensor, torch.Tensor | None]], where: str) -> tuple[np.ndarray, np.ndarray | None]:
    positions = torch.cat([p for p, _ in parts]).numpy()
    order = np.argsort(positions, kind="stable")
    positions = positions[order]
    if np.any(positions[1:] == positions[:-1]):
        raise ValueError(f"{where}: two ranks wrote the same sampled position")
    if parts[0][1] is None:
        return positions, None
    values = torch.cat([v for _, v in parts]).double().numpy()[order]
    return positions, values


def load_run(
    run_dir: Path, iterations: list[int]
) -> tuple[dict, dict[str, np.ndarray], dict[int, dict[str, np.ndarray]]]:
    """A run's manifest, its sampled positions per parameter key, and its values per iteration and key, merged over
    the ranks and sorted by position."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    rank_positions = {p.name: torch.load(p) for p in sorted((run_dir / "positions").glob("rank*.pt"))}
    keys = sorted({key for per_rank in rank_positions.values() for key in per_rank})
    positions = {}
    for key in keys:
        parts = [(per_rank[key], None) for per_rank in rank_positions.values() if key in per_rank]
        positions[key] = _merge(parts, f"{run_dir} {key}")[0]
    values = {}
    for iteration in iterations:
        folder = run_dir / f"iter{iteration}"
        rank_values = {p.name: torch.load(p) for p in sorted(folder.glob("rank*.pt"))}
        if set(rank_values) != set(rank_positions):
            raise ValueError(f"{folder} holds values of other ranks than {run_dir}/positions")
        merged = {}
        for key in keys:
            parts = [
                (rank_positions[name][key], rank_values[name][key])
                for name in rank_positions
                if key in rank_positions[name]
            ]
            merged[key] = _merge(parts, f"{folder} {key}")[1]
        values[iteration] = merged
    return manifest, positions, values


def check_same_positions(samples: dict[str, dict[str, np.ndarray]]) -> None:
    """Refuse runs whose parameter keys or sampled positions differ: such runs cannot be compared."""
    (first_label, first), *rest = samples.items()
    for label, positions in rest:
        if set(positions) != set(first):
            missing = sorted(set(first) ^ set(positions))[:3]
            raise ValueError(f"runs {first_label} and {label} sampled different parameters, e.g. {missing}")
        for key in first:
            if not np.array_equal(first[key], positions[key]):
                raise ValueError(f"runs {first_label} and {label} sampled different positions of {key}")


def group_vectors(values: dict[str, np.ndarray], groups: tuple[ParamGroup, ...]) -> dict[str, np.ndarray]:
    """Each group's sampled values as one vector, its parameters in key order. A key's expert-parallel suffix
    (``@ep<rank>``) is left out when matching the groups' patterns."""
    members: dict[str, list[np.ndarray]] = {group.name: [] for group in groups}
    for key in sorted(values):
        index = required_group_index(key.split("@ep")[0], groups, "the sample's manifest")
        members[groups[index].name].append(values[key])
    return {name: np.concatenate(parts) if parts else np.zeros(0) for name, parts in members.items()}


def distance(x: np.ndarray, a: np.ndarray) -> float:
    """|x - a| / |a|."""
    return float(np.linalg.norm(x - a) / np.linalg.norm(a))


def finite_distances(values: list[float], what: str, group: str) -> list[float]:
    """The values, or a ValueError naming the group when one is not finite: a group that holds parameters must
    give a finite distance and floor, so a nan or inf never reaches a label."""
    if not all(math.isfinite(v) for v in values):
        raise ValueError(
            f"group {group}: {what} {values} is not finite: a reference's gradient of the group is all zero (the "
            "denominator of the distance), or a gradient holds nan or inf"
        )
    return values


def empty_groups(groups: tuple[ParamGroup, ...], vectors: dict, reference: str, iterations: list[int]) -> list[str]:
    """The groups that hold no sampled element in the reference at any iteration. ``check_same_positions`` has made
    every run sample the same positions, so the reference speaks for all runs."""
    return [g.name for g in groups if all(vectors[reference][i][g.name].size == 0 for i in iterations)]


def noise_terms(
    batches_per_reference: list[list[np.ndarray]], global_batch: int, production_batch: int
) -> tuple[float, float]:
    """N^2, the square noise of a production batch's gradient, and M^2, the mean gradient's square norm before it is
    set to 0 if negative, from the batch pairs of each reference (see the module docstring). At a small global batch
    the cross term of M^2 can outweigh a weak mean gradient, so M^2 is reported beside n."""
    differences, products = [], []
    for batches in batches_per_reference:
        for gi, gj in itertools.combinations(batches, 2):
            differences.append(float(np.dot(gi - gj, gi - gj)))
            products.append(float(np.dot(gi, gj)))
    return global_batch * float(np.mean(differences)) / (2 * production_batch), float(np.mean(products))


def noise_ratio(batches_per_reference: list[list[np.ndarray]], global_batch: int, production_batch: int) -> float:
    """The noise ratio n = N / sqrt(M^2 + N^2) at the production batch (``noise_terms``, M^2 set to 0 if negative),
    or nan when both are zero."""
    noise_sq, mean_sq = noise_terms(batches_per_reference, global_batch, production_batch)
    total = max(mean_sq, 0.0) + noise_sq
    return math.sqrt(noise_sq / total) if total > 0 else float("nan")


def bias_cosine(differences: list[np.ndarray]) -> float:
    """The mean over pairs of batches of the cosine between the run's differences from the first reference."""
    cosines = []
    for di, dj in itertools.combinations(differences, 2):
        norm = np.linalg.norm(di) * np.linalg.norm(dj)
        cosines.append(float(np.dot(di, dj) / norm) if norm > 0 else 0.0)
    return float(np.mean(cosines))


def group_label(e: list[float], f: list[float], biased: list[float], n: float, limits: dict) -> str:
    """A group's label from its per-iteration distances, floors and biased parts and its noise ratio."""
    if all(ei <= limits["floor_factor"] * fi for ei, fi in zip(e, f)):
        return BELOW
    noise_limit = min(max(limits["noise_floor"], limits["noise_factor"] * n), limits["noise_cap"])
    if not math.isnan(n) and all(ei <= noise_limit for ei in e) and all(b <= limits["bias_limit"] for b in biased):
        return SMALL
    return CHANGE


def load_vectors(config: dict) -> tuple[tuple[ParamGroup, ...], dict[str, dict[int, dict[str, np.ndarray]]]]:
    """The groups of the first reference's manifest, and each run's group vectors per iteration, for the config's
    references and runs. Refuses runs whose sampled positions differ."""
    root = Path(config["sample_root"])
    iterations = [int(i) for i in config["iterations"]]
    folders = {name: name for name in config["references"]} | dict(config["runs"])
    loaded = {label: load_run(root / folder, iterations) for label, folder in folders.items()}
    check_same_positions({label: positions for label, (_, positions, _) in loaded.items()})
    manifest = loaded[config["references"][0]][0]
    groups = tuple(ParamGroup(g["name"], re.compile(g["pattern"])) for g in manifest["spec"]["groups"])
    vectors = {
        label: {i: group_vectors(values[i], groups) for i in iterations} for label, (_, _, values) in loaded.items()
    }
    return groups, vectors


def reference_statistics(config: dict, groups: tuple[ParamGroup, ...], vectors: dict) -> tuple[dict, dict, dict]:
    """Per group: the floor at each iteration, the noise ratio n, and the noise terms N^2 and M^2."""
    refs, iterations = config["references"], [int(i) for i in config["iterations"]]
    pairs = list(itertools.combinations(refs, 2))
    floors = {
        g.name: finite_distances(
            [max(distance(vectors[u][i][g.name], vectors[v][i][g.name]) for u, v in pairs) for i in iterations],
            "floor",
            g.name,
        )
        for g in groups
    }
    batches = {g.name: [[vectors[r][i][g.name] for i in iterations] for r in refs] for g in groups}
    scale = (config["global_batch"], config["production_batch"])
    noise = {name: noise_ratio(b, *scale) for name, b in batches.items()}
    terms = {name: dict(zip(("N2", "M2"), noise_terms(b, *scale))) for name, b in batches.items()}
    return floors, noise, terms


def run_entry(
    config: dict, label: str, groups: tuple[ParamGroup, ...], vectors: dict, floors: dict, noise: dict
) -> dict:
    """One run's readings and label per group against the first reference, and its worst group's label."""
    first, iterations = vectors[config["references"][0]], [int(i) for i in config["iterations"]]
    per_group = {}
    for g in groups:
        e = finite_distances([distance(vectors[label][i][g.name], first[i][g.name]) for i in iterations], "e", g.name)
        c = bias_cosine([vectors[label][i][g.name] - first[i][g.name] for i in iterations])
        biased = [math.sqrt(max(c, 0.0)) * ei for ei in e]
        label_g = group_label(e, floors[g.name], biased, noise[g.name], config)
        per_group[g.name] = {"e": e, "f": floors[g.name], "n": noise[g.name], "c": c, "B": biased, "label": label_g}
    worst = max((entry["label"] for entry in per_group.values()), key=LABEL_ORDER.index)
    return {"label": worst, "groups": per_group}


def report(config_path: str | Path) -> dict:
    """Load every run of the config, compare them on the same positions, write the report with the config it used,
    and return it."""
    config = read_spec(config_path, CONFIG_KEYS, "gradient sample report")
    if len(config["references"]) < 3:
        raise ValueError(f"{config_path} needs three or more references for the floor")
    all_groups, vectors = load_vectors(config)
    empty = empty_groups(all_groups, vectors, config["references"][0], [int(i) for i in config["iterations"]])
    groups = tuple(g for g in all_groups if g.name not in empty)
    if not groups:
        raise ValueError(f"{config_path}: no group of the spec holds a sampled parameter ({', '.join(empty)})")
    floors, noise, terms = reference_statistics(config, groups, vectors)
    labels = [*config["references"][1:], *config["runs"]]
    result = {
        "config_path": str(Path(config_path).resolve()),
        "config": config,
        "groups": [g.name for g in groups],
        "empty_groups": empty,
        "noise_terms": terms,
        "runs": {label: run_entry(config, label, groups, vectors, floors, noise) for label in labels},
    }
    write_json(Path(config["output"]), result)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    outcome = report(sys.argv[1])
    if outcome["empty_groups"]:
        print(f"groups with no sampled parameter, left out of every label: {', '.join(outcome['empty_groups'])}")
    for run_label, entry in outcome["runs"].items():
        print(f"{run_label}: {entry['label']}")
