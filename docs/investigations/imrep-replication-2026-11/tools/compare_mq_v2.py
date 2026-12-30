"""Compare the built instruct -mq-v2 tokeniser with the Hub -mq tokeniser, file by file.

Usage: python3 -I compare_mq_v2.py <built_dir> <hub_repo> <download_dir>
"""

import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


built, repo, dest = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
dest.mkdir(parents=True, exist_ok=True)
sha = HfApi().model_info(repo).sha
snapshot_download(repo, revision=sha, local_dir=dest)
print(f"hub {repo} @ {sha}")


def digest(p: Path) -> str:
    """Return the first 16 hex characters of the sha256 of a file."""
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


names = sorted({p.name for p in built.iterdir() if p.is_file()} | {p.name for p in dest.iterdir() if p.is_file()})
for n in names:
    a, b = built / n, dest / n
    print(
        f"{n:34} built={digest(a) if a.exists() else '-':16} hub={digest(b) if b.exists() else '-':16} "
        f"{'SAME' if a.exists() and b.exists() and digest(a) == digest(b) else 'differs/absent'}"
    )

ta, tb = json.loads((built / "tokenizer.json").read_text()), json.loads((dest / "tokenizer.json").read_text())
print(
    "vocab equal:",
    ta["model"]["vocab"] == tb["model"]["vocab"],
    "merges equal:",
    ta["model"]["merges"] == tb["model"]["merges"],
)
print(
    "added_tokens equal:",
    ta["added_tokens"] == tb["added_tokens"],
    "len",
    len(ta["added_tokens"]),
    len(tb["added_tokens"]),
)
ca, cb = (
    json.loads((built / "tokenizer_config.json").read_text()),
    json.loads((dest / "tokenizer_config.json").read_text()),
)
for k in sorted(set(ca) | set(cb)):
    if ca.get(k, "<absent>") != cb.get(k, "<absent>"):
        print(
            f"tokenizer_config key {k!r}: built={str(ca.get(k, '<absent>'))[:80]} hub={str(cb.get(k, '<absent>'))[:80]}"
        )
for f in ("special_tokens_map.json", "chat_template.jinja", "generation_config.json"):
    if (built / f).exists() and (dest / f).exists():
        print(f, "equal:", (built / f).read_bytes() == (dest / f).read_bytes())
