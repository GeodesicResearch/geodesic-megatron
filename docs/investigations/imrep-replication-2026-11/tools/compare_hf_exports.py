"""Compare every tensor of two HF safetensors exports bit for bit (run in the container, CPU only, streaming one tensor at a time).

A tensor is equal when its dtype, shape and raw bytes are equal. Names present in one export only are listed (a count, and the first names).
For each differing tensor the largest absolute difference is computed in float32.

Usage: python compare_hf_exports.py <mine_dir> <reference_dir> <record_path>
"""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


mine, ref, record = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out = []


def say(msg: str) -> None:
    """Print a line and keep it for the record file."""
    print(msg, flush=True)
    out.append(msg)


wm_mine = json.loads((mine / "model.safetensors.index.json").read_text())["weight_map"]
wm_ref = json.loads((ref / "model.safetensors.index.json").read_text())["weight_map"]
only_mine = sorted(set(wm_mine) - set(wm_ref))
only_ref = sorted(set(wm_ref) - set(wm_mine))
common = sorted(set(wm_mine) & set(wm_ref))
say(
    f"tensors: mine {len(wm_mine)}, reference {len(wm_ref)}, common {len(common)}; only in mine {len(only_mine)} {only_mine[:3]}; only in reference {len(only_ref)}, "
    f"of which not mtp.* {len([n for n in only_ref if not n.startswith('mtp.')])} {[n for n in only_ref if not n.startswith('mtp.')][:5]}"
)

handles: dict[str, object] = {}


def handle(folder: Path, shard: str):
    """Return the open safetensors file of a shard, opening it once."""
    key = f"{folder}/{shard}"
    if key not in handles:
        handles[key] = safe_open(str(folder / shard), framework="pt")
    return handles[key]


by_shard: dict[str, list[str]] = {}
for name in common:
    by_shard.setdefault(wm_mine[name], []).append(name)

equal = 0
differ: list[tuple[str, float, str]] = []
n_bytes = 0
for i, shard in enumerate(sorted(by_shard)):
    for name in by_shard[shard]:
        a = handle(mine, shard).get_tensor(name)
        b = handle(ref, wm_ref[name]).get_tensor(name)
        n_bytes += a.numel() * a.element_size()
        if (
            a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
        ):
            equal += 1
        else:
            same_shape = a.shape == b.shape
            diff = (a.float() - b.float()).abs().max().item() if same_shape else float("nan")
            differ.append((name, diff, f"{a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}"))
    handles.clear()
    say(
        f"shard {i + 1}/{len(by_shard)} {shard}: running totals equal {equal}, differ {len(differ)}, {n_bytes / 2**30:.0f} GiB read"
    )

say(f"RESULT: common tensors {len(common)}: equal {equal}, differ {len(differ)}")
for name, diff, desc in sorted(differ, key=lambda x: -x[1] if x[1] == x[1] else 0)[:40]:
    say(f"  DIFF {name} max|diff| {diff:.6g} {desc}")
record.write_text("\n".join(out) + "\n")
