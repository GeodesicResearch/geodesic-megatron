"""Upload an HF export to a NEW private Hub repository and record what the Hub holds.

Usage: python upload_private.py <repo_id> <hf_dir> <record_json> [resume]
With the word `resume` as the fourth argument the repository must already exist and read private, and the upload continues from
the hashes in the folder's .cache (a run that was cut off).
Creates the repository with private=True and exist_ok=False (an existing repository stops the run), checks that it reads back
private, uploads the export without .cache and *.converter_bak, reads the visibility back after the upload, and writes the
Hub's file list with sizes and LFS sha256 to <record_json>. The token comes from the environment and is never printed.
"""

import json
import sys

from huggingface_hub import HfApi


repo_id, hf_dir, record = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
resume = len(sys.argv) > 4 and sys.argv[4] == "resume"
if not resume:
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=False)
before = api.model_info(repo_id)
assert before.private is True, f"{repo_id} reads private={before.private} before the upload"
print(f"{'resuming' if resume else 'created'} {repo_id}, private={before.private}", flush=True)
api.upload_large_folder(
    repo_id=repo_id,
    folder_path=hf_dir,
    repo_type="model",
    ignore_patterns=[".cache/**", "**/.cache/**", "*.converter_bak"],
)
after = api.model_info(repo_id, files_metadata=True)
assert after.private is True, f"{repo_id} reads private={after.private} after the upload"
files = {s.rfilename: {"size": s.size, "lfs_sha256": (s.lfs.sha256 if s.lfs else None)} for s in after.siblings}
json.dump({"repo": repo_id, "private": after.private, "sha": after.sha, "files": files}, open(record, "w"), indent=1)
print(f"done: private={after.private} commit={after.sha} files={len(files)}", flush=True)
