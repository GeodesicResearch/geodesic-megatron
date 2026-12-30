"""Compare two Megatron torch_dist saves (iter_0000000) by reading DCP chunks directly (run in the container, CPU only).

Checks:
  1. Same key set apart from keys that differ in shape (reported).
  2. embedding.word_embeddings.weight and output_layer.weight: rows [:131072] equal; padding rows zero; row 131072 norm.
  3. A seeded sample of other tensors: bit-equal.

Usage: python compare_megatron_imports.py <parent_iter_dir> <extended_iter_dir> <record_path> <n_sample>
"""

import io
import random
import sys
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata


parent, ext, record, n_sample = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
EMBED, HEAD, ORIG = "embedding.word_embeddings.weight", "output_layer.weight", 131072
out = []


def say(msg: str) -> None:
    """Print a line and keep it for the record file."""
    print(msg, flush=True)
    out.append(msg)


def read_tensor(folder: Path, meta, key: str) -> torch.Tensor:
    """Read one full tensor of a Megatron checkpoint from its chunks."""
    md = meta.state_dict_metadata[key]
    full = torch.empty(md.size, dtype=md.properties.dtype)
    for chunk in md.chunks:
        info = meta.storage_data[MetadataIndex(key, chunk.offsets)]
        with open(folder / info.relative_path, "rb") as f:
            f.seek(info.offset)
            blob = f.read(info.length)
        t = torch.load(io.BytesIO(blob), weights_only=True)
        sl = tuple(slice(o, o + s) for o, s in zip(chunk.offsets, chunk.sizes))
        full[sl] = t.reshape(chunk.sizes) if t.shape != torch.Size(chunk.sizes) else t
    return full


rp, re_ = FileSystemReader(str(parent)), FileSystemReader(str(ext))
mp, me = rp.read_metadata(), re_.read_metadata()
kp = {k for k, v in mp.state_dict_metadata.items() if isinstance(v, TensorStorageMetadata)}
ke = {k for k, v in me.state_dict_metadata.items() if isinstance(v, TensorStorageMetadata)}
say(
    f"tensor keys: parent {len(kp)}, extended {len(ke)}; only in parent {sorted(kp - ke)[:5]}, only in extended {sorted(ke - kp)[:5]}"
)
diff_shape = [k for k in kp & ke if tuple(mp.state_dict_metadata[k].size) != tuple(me.state_dict_metadata[k].size)]
say(f"keys whose shape differs: {sorted(diff_shape)}")

for key in (EMBED, HEAD):
    p, e = read_tensor(parent, mp, key), read_tensor(ext, me, key)
    say(f"{key}: parent {tuple(p.shape)}, extended {tuple(e.shape)}")
    say(
        f"  rows below {ORIG} equal: {torch.equal(e[:ORIG], p[:ORIG])}; padding rows zero: {bool((e[ORIG + 1 :] == 0).all())}; "
        f"row {ORIG} norm {e[ORIG].float().norm():.4f}"
    )

random.seed(0)
shared = sorted(k for k in (kp & ke) if k not in diff_shape and not k.startswith("optimizer"))
sample = random.sample(shared, min(n_sample, len(shared)))
bad = []
for k in sample:
    if not torch.equal(read_tensor(parent, mp, k), read_tensor(ext, me, k)):
        bad.append(k)
say(
    f"sampled {len(sample)} of {len(shared)} shared weight tensors: {'all bit-equal' if not bad else 'DIFFER: ' + str(bad[:5])}"
)
record.write_text("\n".join(out) + "\n")
