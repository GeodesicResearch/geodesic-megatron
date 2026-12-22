"""Compare a Megatron torch_dist save (iter_0000000) with the HF safetensors it was imported from (run in the container, CPU only).

Checks the embedding, output layer and final norm, then every Megatron tensor under decoder.layers.* whose name maps to an HF tensor by the
substitution decoder.layers. -> backbone.layers. (the same suffix, TP 1, so no sharding). Tensors with no direct name (fused or stacked
experts) are counted, not compared.

Usage: python check_import_vs_hf.py <megatron_iter_dir> <hf_dir> <record_path>
"""

import io
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata


mega, hf, record = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out = []


def say(msg: str) -> None:
    """Print a line and keep it for the record file."""
    print(msg, flush=True)
    out.append(msg)


meta = FileSystemReader(str(mega)).read_metadata()
keys = sorted(k for k, v in meta.state_dict_metadata.items() if isinstance(v, TensorStorageMetadata))
say(f"megatron tensor keys: {len(keys)}; keys starting with mtp: {sum(k.startswith('mtp') for k in keys)}")


def read_mega(key: str) -> torch.Tensor:
    """Read one full tensor of the Megatron checkpoint from its chunks."""
    md = meta.state_dict_metadata[key]
    full = torch.empty(md.size, dtype=md.properties.dtype)
    for chunk in md.chunks:
        info = meta.storage_data[MetadataIndex(key, chunk.offsets)]
        with open(mega / info.relative_path, "rb") as f:
            f.seek(info.offset)
            blob = f.read(info.length)
        t = torch.load(io.BytesIO(blob), weights_only=True)
        sl = tuple(slice(o, o + s) for o, s in zip(chunk.offsets, chunk.sizes))
        full[sl] = t.reshape(chunk.sizes) if t.shape != torch.Size(chunk.sizes) else t
    return full


weight_map = json.loads((hf / "model.safetensors.index.json").read_text())["weight_map"]


def read_hf(name: str) -> torch.Tensor:
    """Read one tensor of the Hugging Face folder by its name in the weight map."""
    with safe_open(str(hf / weight_map[name]), framework="pt") as f:
        return f.get_tensor(name)


pairs = [
    ("embedding.word_embeddings.weight", "backbone.embeddings.weight"),
    ("output_layer.weight", "lm_head.weight"),
    ("decoder.final_norm.weight", "backbone.norm_f.weight"),
]
for m, h in pairs:
    a, b = read_mega(m), read_hf(h)
    say(f"{m} ({tuple(a.shape)}) vs {h} ({tuple(b.shape)}): equal={a.shape == b.shape and torch.equal(a, b)}")

compared = equal = unmapped = 0
bad = []
for k in keys:
    if not k.startswith("decoder.layers."):
        continue
    h = k.replace("decoder.layers.", "backbone.layers.", 1)
    if h not in weight_map:
        unmapped += 1
        continue
    a, b = read_mega(k), read_hf(h)
    compared += 1
    if a.shape == b.shape and torch.equal(a, b):
        equal += 1
    else:
        bad.append(k)
say(
    f"decoder.layers tensors by direct name: compared {compared}, equal {equal}, differ {len(bad)} {bad[:5]}, unmapped {unmapped}"
)
record.write_text("\n".join(out) + "\n")
