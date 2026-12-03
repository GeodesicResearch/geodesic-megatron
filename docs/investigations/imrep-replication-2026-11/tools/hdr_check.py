import json
import struct
import sys
from pathlib import Path


def headers(d):
    """Return the name, dtype and shape of every tensor of a safetensors folder, read from the headers."""
    d = Path(d)
    wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for shard in sorted(set(wm.values())):
        with open(d / shard, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (v["dtype"], tuple(v["shape"]))
    return wm, out


mine_wm, mine = headers(sys.argv[1])
ref_wm, ref = headers(sys.argv[2])
print("index tensors mine", len(mine_wm), "ref", len(ref_wm), "| header tensors mine", len(mine), "ref", len(ref))
print("index names == header names (mine):", set(mine_wm) == set(mine))
common = set(mine) & set(ref)
print(
    "common",
    len(common),
    "only mine",
    len(set(mine) - set(ref)),
    "only ref",
    len(set(ref) - set(mine)),
    sorted(set(ref) - set(mine))[:2],
)
bad = sorted(k for k in common if mine[k] != ref[k])
print("dtype/shape mismatches among common:", len(bad))
for k in bad[:10]:
    print("  mismatch:", k, "mine", mine[k], "ref", ref[k])
