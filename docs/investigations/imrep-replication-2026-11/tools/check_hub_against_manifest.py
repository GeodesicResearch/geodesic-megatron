"""Compare the Hub record of an upload (upload_private.py) with the manifest of the local export.

Usage: python check_hub_against_manifest.py <manifest_tsv> <hub_record_json>
Every Hub file must be in the manifest with the same size, and every LFS file must carry the manifest's sha256. Small files held outside LFS
are compared by size only. Files of the manifest that the Hub lacks are listed (the *.converter_bak files are left out of the upload on purpose).
"""

import json
import sys


manifest = {}
for line in open(sys.argv[1]):
    name, size, sha = line.rstrip("\n").split("\t")
    manifest[name] = (int(size), sha)
record = json.load(open(sys.argv[2]))
bad = []
for name, meta in record["files"].items():
    if name not in manifest:
        if name != ".gitattributes":
            bad.append(f"{name}: on the Hub, not in the manifest")
        continue
    size, sha = manifest[name]
    if meta["size"] != size:
        bad.append(f"{name}: size {meta['size']} on the Hub, {size} in the manifest")
    elif meta["lfs_sha256"] is not None and meta["lfs_sha256"] != sha:
        bad.append(f"{name}: sha256 differs")
missing = sorted(n for n in manifest if n not in record["files"])
lfs = sum(1 for m in record["files"].values() if m["lfs_sha256"])
print(f"repo {record['repo']} private={record['private']} commit {record['sha']}")
print(f"hub files {len(record['files'])} ({lfs} with LFS sha256 checked), manifest files {len(manifest)}")
print("not on the Hub (expected: converter_bak files only):", missing)
print("mismatches:", bad if bad else "none")
sys.exit(1 if bad or any(not m.endswith(".converter_bak") for m in missing) else 0)
