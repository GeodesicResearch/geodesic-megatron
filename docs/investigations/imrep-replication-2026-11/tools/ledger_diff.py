"""Flatten two resolved run configs and list every key whose value differs, or that only one side has.

Usage: python3 -I ledger_diff.py <paper_yaml> <new_yaml> <out_tsv>
"""

import sys
from pathlib import Path

import yaml


MARKER_KEYS = {"_target_", "_call_", "_partial_", "_args_", "_name_"}


def flatten(obj, prefix=""):
    """Yield the dotted key and value of every leaf of a nested dict."""
    # A torch dtype or a signal is serialised as {_target_: torch.bfloat16, _call_: false}: read it as its target.
    if (
        isinstance(obj, dict)
        and "_target_" in obj
        and set(obj) <= MARKER_KEYS
        and str(obj["_target_"]).startswith("torch.")
    ):
        yield prefix, obj["_target_"]
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list) and obj and all(not isinstance(x, (dict, list)) for x in obj):
        yield prefix, tuple(obj)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def load(path):
    """Load a YAML file as a flat dict of dotted keys."""
    return dict(flatten(yaml.safe_load(Path(path).read_text())))


MARKERS = (
    "_target_",
    "_call_",
    "_partial_",
    "_args_",
    "_name_",
)  # how a callable or class is serialised, not a setting


def drop_markers(flat):
    """Drop the keys that only mark a config object, such as the target class."""
    return {k: v for k, v in flat.items() if k.rsplit(".", 1)[-1] not in MARKERS}


paper, new = drop_markers(load(sys.argv[1])), drop_markers(load(sys.argv[2]))
rows = []
for key in sorted(set(paper) | set(new)):
    p, n = paper.get(key, "<absent>"), new.get(key, "<absent>")
    if p != n:
        rows.append((key, str(p)[:120], str(n)[:120]))
Path(sys.argv[3]).write_text("key\tpaper\tnew\n" + "".join("\t".join(r) + "\n" for r in rows))
print(
    f"{len(paper)} paper keys, {len(new)} new keys, {len(rows)} differ ({sum(1 for r in rows if r[1] == '<absent>')} only new, {sum(1 for r in rows if r[2] == '<absent>')} only paper)"
)
