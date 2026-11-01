"""scripts/data/filter_zero_emb_docs.py, run as the script it is (a subprocess): it sets its own import path from the
script's location, which an import of the module would not exercise."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "data" / "filter_zero_emb_docs.py"


def run_filter(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False)


def test_the_script_starts_without_numpy_because_its_id_reader_is_a_small_shared_module():
    """The reader lives in scripts/data/token_id_file.py, not in the scan tool, which needs numpy and Megatron."""
    code = (
        "import runpy, sys; sys.modules['numpy'] = None; "
        f"sys.argv = [{str(SCRIPT)!r}, '--help']; runpy.run_path({str(SCRIPT)!r}, run_name='__main__')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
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


def tiny_tokenizer(directory: Path) -> Path:
    """A real word-level tokenizer saved as a Hugging Face directory: ``hello``=1, ``world``=2, ``bad``=3."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "bad": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(directory)
    return directory


def filter_args(tmp_path: Path, corpus: str) -> tuple[Path, list[str]]:
    """The command line that screens ``corpus`` for token id 3 with the tiny tokenizer, and the output path."""
    (tmp_path / "training.jsonl").write_text(corpus)
    (tmp_path / "ids.txt").write_text("3\n")
    output = tmp_path / "screened.jsonl"
    return output, [
        "--input",
        str(tmp_path / "training.jsonl"),
        "--output",
        str(output),
        "--json-key",
        "text",
        "--tokenizer",
        str(tiny_tokenizer(tmp_path / "tokenizer")),
        "--zero-ids-file",
        str(tmp_path / "ids.txt"),
        "--workers",
        "1",
    ]


def record(text: str) -> str:
    return json.dumps({"text": text}) + "\n"


def test_blank_lines_hold_no_record_and_are_skipped_not_fatal(tmp_path):
    """An extra newline at the end is a blank line: it must not stop the screen or count as a document."""
    corpus = "\n" + "".join(record("hello world") for _ in range(40)) + record("bad world") + "\n\n"
    output, args = filter_args(tmp_path, corpus)
    result = run_filter(*args)
    assert result.returncode == 0, result.stderr
    assert output.read_text() == record("hello world") * 40
    assert "41 input lines" in result.stdout and "dropped: 1 " in result.stdout


def test_a_truncated_record_still_stops_the_filter_and_writes_nothing(tmp_path):
    """Unlike a blank line, a cut-off record is damaged data: keeping it as empty text would pass it as screened."""
    corpus = record("hello world") * 40 + '{"text": "hello wor'
    output, args = filter_args(tmp_path, corpus)
    result = run_filter(*args)
    assert result.returncode != 0
    assert "JSONDecodeError" in result.stderr
    assert not output.exists() and not output.with_name(output.name + ".tmp").exists()


@pytest.mark.parametrize("corpus", ["", "\n\n"], ids=["empty file", "only blank lines"])
def test_an_input_without_a_record_is_refused_and_writes_nothing(tmp_path, corpus):
    """Skipping blank lines makes a file with no record reachable; it must stop with a reason, not divide by zero."""
    output, args = filter_args(tmp_path, corpus)
    result = run_filter(*args)
    assert result.returncode != 0
    assert "holds no record" in result.stderr and "ZeroDivisionError" not in result.stderr
    assert not output.exists() and not output.with_name(output.name + ".tmp").exists()
