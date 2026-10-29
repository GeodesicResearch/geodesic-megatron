"""scripts/data/filter_zero_emb_docs.py, run as the script it is (a subprocess), since it imports its id-file reader
as a sibling module."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "data" / "filter_zero_emb_docs.py"


def run_filter(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)


def test_the_script_reads_its_id_file_through_the_scan_tools_reader():
    result = run_filter("--help")
    assert result.returncode == 0, result.stderr
    assert "--zero-ids-file" in result.stdout


def test_a_document_without_the_text_key_stops_the_filter_and_writes_nothing(tmp_path):
    """A wrong --json-key must not read as empty, clean text: that would keep every document and promote the
    output as screened."""
    corpus = tmp_path / "training.jsonl"
    corpus.write_text("".join(json.dumps({"text": f"document {number}"}) + "\n" for number in range(3)))
    ids = tmp_path / "ids.txt"
    ids.write_text("84006\n")
    output = tmp_path / "screened.jsonl"
    result = run_filter(
        "--input",
        str(corpus),
        "--output",
        str(output),
        "--json-key",
        "input",
        "--zero-ids-file",
        str(ids),
        "--workers",
        "1",
    )
    assert result.returncode != 0
    assert "KeyError: 'input'" in result.stderr
    assert not output.exists()
    assert not output.with_name(output.name + ".tmp").exists()
