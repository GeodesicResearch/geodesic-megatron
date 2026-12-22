"""Stage 3 row checks for the extended base (run in the container).

1. Every embedding and lm_head row below 131072 of the extended -mq-hf folder equals the Chat-Init -hf folder.
2. Padding rows 131073..131583 are zero; row 131072 statistics.
3. Cosine and norm of row 131072 (embedding and lm_head) against the released midtrained model's row 131072.

Usage: python check_extended_base.py <parent_hf_dir> <extended_hf_dir> <released_repo> <scratch_dir> <record_path>
"""

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open


parent, ext, repo, scratch, record = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    sys.argv[3],
    Path(sys.argv[4]),
    Path(sys.argv[5]),
)
EMBED, HEAD, ORIG = "backbone.embeddings.weight", "lm_head.weight", 131072
out = []


def say(msg: str) -> None:
    """Print a line and keep it for the record file."""
    print(msg, flush=True)
    out.append(msg)


def tensor(folder: Path, key: str) -> torch.Tensor:
    """Read one tensor of a safetensors folder by its name in the weight map."""
    shard = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"][key]
    with safe_open(str(folder / shard), framework="pt") as f:
        return f.get_tensor(key)


rows = {}
for key in (EMBED, HEAD):
    p, e = tensor(parent, key), tensor(ext, key)
    say(f"{key}: parent {tuple(p.shape)} {p.dtype}, extended {tuple(e.shape)} {e.dtype}")
    say(f"  rows below {ORIG} equal the parent: {torch.equal(e[:ORIG], p[:ORIG])}")
    say(f"  padding rows {ORIG + 1}..{e.shape[0] - 1} all zero: {bool((e[ORIG + 1 :] == 0).all())}")
    new = e[ORIG].float()
    say(
        f"  new row {ORIG}: norm {new.norm():.4f}, std {new.std():.5f}; parent rows std {p.float().std():.5f}, "
        f"mean row norm {p.float().norm(dim=1).mean():.4f}"
    )
    rows[key] = new

# Released model: fetch only the shards that hold the two matrices, by the index file.
api = HfApi()
sha = api.model_info(repo).sha
say(f"released {repo} @ {sha}")
index = json.loads(
    Path(hf_hub_download(repo, "model.safetensors.index.json", revision=sha, local_dir=scratch)).read_text()
)
for key in (EMBED, HEAD):
    shard = index["weight_map"][key]
    path = hf_hub_download(repo, shard, revision=sha, local_dir=scratch)
    with safe_open(path, framework="pt") as f:
        r = f.get_tensor(key)
    rel = r[ORIG].float()
    cos = torch.nn.functional.cosine_similarity(rows[key], rel, dim=0).item()
    say(
        f"{key} (released shard {shard}, shape {tuple(r.shape)}): cosine(new, released) = {cos:.4f}; "
        f"norm new {rows[key].norm():.4f}, norm released {rel.norm():.4f}"
    )
record.write_text("\n".join(out) + "\n")
