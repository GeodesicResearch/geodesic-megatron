"""Create a PRIVATE model repo for the built instruct -mq-v2 tokeniser and upload its folder; print the revision.

Usage: python3 -I push_private_tokenizer.py <built_dir> <repo_id>
"""

import sys
from pathlib import Path

from huggingface_hub import HfApi


built, repo_id = Path(sys.argv[1]), sys.argv[2]
api = HfApi()
api.create_repo(repo_id, private=True, exist_ok=False, repo_type="model")
info = api.upload_folder(
    folder_path=str(built),
    repo_id=repo_id,
    repo_type="model",
    commit_message="Instruct -mq-v2 tokeniser, built from the pinned source (replication stage 3)",
)
print("commit:", info.oid)
meta = api.model_info(repo_id, revision=info.oid)
print("private:", meta.private, "sha:", meta.sha)
print("files:", sorted(s.rfilename for s in meta.siblings))
