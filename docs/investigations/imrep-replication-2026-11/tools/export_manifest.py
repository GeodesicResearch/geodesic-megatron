"""Write the manifest of an HF export: one line per file (relative name, size, sha256), sorted by name, and the sha256 of that text.

Usage: python export_manifest.py <hf_dir> <manifest_path>
The manifest hash is the sha256 of the manifest file's bytes. Dot files and folders (.cache) are left out.
"""

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


hf_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(
    p
    for p in hf_dir.rglob("*")
    if p.is_file() and not any(part.startswith(".") for part in p.relative_to(hf_dir).parts)
)


def digest(path: Path) -> str:
    """Return the sha256 of a file, read in blocks of 16 MiB."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


with ThreadPoolExecutor(16) as pool:
    hashes = list(pool.map(digest, files))
lines = [f"{p.relative_to(hf_dir)}\t{p.stat().st_size}\t{h}\n" for p, h in zip(files, hashes)]
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(lines))
print(f"files {len(files)} bytes {sum(p.stat().st_size for p in files)}")
print("manifest sha256", hashlib.sha256(out.read_bytes()).hexdigest())
