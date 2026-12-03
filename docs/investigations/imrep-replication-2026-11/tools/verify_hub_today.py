"""Read-only check of the private Hub copies of the seven stage 5 exports against the local manifests and the local folders.

Usage: python verify_hub_today.py
For each export: the repo's name, privacy and revision (against the commit recorded at upload), every Hub file against the manifest by name and
size, every LFS sha256 against the manifest, and the local folder's files against the manifest. Nothing is downloaded, uploaded or changed.
"""

import json
import re
from pathlib import Path

from huggingface_hub import HfApi


R = Path("/projects/a5k/public/inoculation-midtraining/megatron/replication/exports")
EXPORTS = Path("/projects/a5k/public/checkpoints/megatron/imrep_exports")
SLUGS = [
    "released-sft-em-default",
    "released-sft-em-allcaps",
    "released-sft-em-german",
    "released-sft-em-poetic",
    "released-sft-em-shakespearean",
    "released-sft-em-default-seed2",
    "released-sft-em-allcaps-seed2",
]
api = HfApi()
print(
    "slug | repo | private | revision (= upload commit?) | hub files | files matched by name+size | LFS files matched (49 weight shards + tokenizer.json) | local files vs manifest | verdict"
)
for slug in SLUGS:
    manifest = {}
    for line in (R / f"{slug}.manifest.tsv").read_text().splitlines():
        name, size, sha = line.split("\t")
        manifest[name] = (int(size), sha)
    recorded = json.loads((R / f"{slug}.hub.json").read_text())
    repo = recorded["repo"]
    info = api.model_info(repo, files_metadata=True)
    hub = {s.rfilename: (s.size, s.lfs.sha256 if s.lfs else None) for s in info.siblings}
    on_hub_in_manifest = [n for n in manifest if n in hub]
    size_ok = [n for n in on_hub_in_manifest if hub[n][0] == manifest[n][0]]
    lfs = [n for n in hub if hub[n][1] is not None]
    weight_shards = [n for n in lfs if re.fullmatch(r"model-\d{5}-of-00050\.safetensors", n)]
    other_lfs = sorted(n for n in lfs if n not in weight_shards)
    sha_ok = [n for n in lfs if n in manifest and manifest[n][1] == hub[n][1]]
    not_on_hub = sorted(n for n in manifest if n not in hub)
    extra_on_hub = sorted(n for n in hub if n not in manifest and n != ".gitattributes")
    local = {
        str(p.relative_to(EXPORTS / slug)): p.stat().st_size
        for p in (EXPORTS / slug).rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(EXPORTS / slug).parts)
    }
    local_bad = sorted(n for n in manifest if local.get(n) != manifest[n][0]) + sorted(
        n for n in local if n not in manifest
    )
    ok = (
        info.private is True
        and info.sha == recorded["sha"]
        and len(size_ok) == len(on_hub_in_manifest)
        and len(weight_shards) == 49
        and other_lfs == ["tokenizer.json"]
        and len(sha_ok) == len(lfs)
        and not extra_on_hub
        and not local_bad
        and all(n.endswith(".converter_bak") for n in not_on_hub)
    )
    print(
        f"{slug} | {repo} | {info.private} | {info.sha[:12]} ({'same' if info.sha == recorded['sha'] else 'DIFFERENT'}) | {len(hub)} | "
        f"{len(size_ok)}/{len(on_hub_in_manifest)} | {len(sha_ok)}/{len(lfs)} ({len(weight_shards)} weight shards + {other_lfs}) | local mismatches {len(local_bad)} | {'PASS' if ok else 'FAIL'}"
    )
    print(
        f"   manifest files not on the Hub: {not_on_hub}; Hub files not in the manifest: {extra_on_hub}; local mismatches: {local_bad}"
    )
