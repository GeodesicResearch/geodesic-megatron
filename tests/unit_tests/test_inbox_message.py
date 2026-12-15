# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Unit tests for scripts/inbox_message.py, a Python 3.6 port of the peer-msg skill's writer.

Each message is read back with the skill's own reader (``peer_msg.read_message``), and the quoting is compared with
the skill's own ``scalar``, so the port and the skill cannot drift apart unnoticed.
"""

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest
from scripts.inbox_message import scalar, write_message


REPO_ROOT = Path(__file__).resolve().parents[2]
PEER_MSG = (
    REPO_ROOT / ".claude/geodesic-claude-tooling/src/geodesic_claude_tooling/user_tools/skills/peer-msg/peer_msg.py"
)
SENT = datetime(2026, 12, 15, 9, 45, 1)


@pytest.fixture(scope="module")
def peer_msg():
    """The peer-msg skill's own module, loaded from the tooling submodule."""
    spec = importlib.util.spec_from_file_location("peer_msg", PEER_MSG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_skills_reader_reads_each_field_and_the_body_of_a_message(tmp_path, peer_msg):
    path = write_message(tmp_path, "megatron", "lead", "NOTIFICATION", "cp guard STOP", SENT, "one\ntwo\n")
    assert path == tmp_path / "2026-12-15T094501-cp-guard-stop.md"
    fields, body = peer_msg.read_message(path)
    assert fields == {
        "from": "megatron",
        "to": "lead",
        "type": "NOTIFICATION",
        "subject": "cp guard STOP",
        "timestamp": "2026-12-15T09:45:01Z",
    }
    assert body == "one\ntwo\n"
    assert sorted(tmp_path.iterdir()) == [tmp_path / ".send.lock", path]


@pytest.mark.parametrize(
    "value",
    ["lead", "cp120b-pretrain guard STOP", 'FAIL: iteration 30 "blown"', "yes", "Null", "1e-4", "a: b", "x\ty",
     "2026-12-15T094501-cp-guard-stop.md", "", "é"],
)  # fmt: skip
def test_each_value_is_quoted_as_the_skill_quotes_it_and_read_back_as_written(tmp_path, peer_msg, value):
    assert scalar(value) == peer_msg.scalar(value)
    path = write_message(tmp_path, "megatron", "lead", "NOTIFICATION", value, SENT, "body\n")
    assert peer_msg.read_message(path)[0]["subject"] == value


def test_the_file_name_takes_the_skills_slug_of_the_subject(tmp_path):
    """The slug is cut at 40 characters, and a hyphen the cut leaves at its end is dropped."""
    subject = "cp120b-midtrain guard SAVE CHECK ALERTS of today"
    path = write_message(tmp_path, "megatron", "lead", "NOTIFICATION", subject, SENT, "body\n")
    assert path.name == "2026-12-15T094501-cp120b-midtrain-guard-save-check-alerts.md"
    blank = write_message(tmp_path, "megatron", "lead", "NOTIFICATION", "!!", SENT, "body\n")
    assert blank.name == "2026-12-15T094501-msg.md"


def test_a_name_the_inbox_or_its_processed_folder_holds_takes_the_next_suffix(tmp_path, peer_msg):
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "2026-12-15T094501-cp-guard-alert.md").write_text("read already\n")
    first = write_message(tmp_path, "megatron", "lead", "NOTIFICATION", "cp guard ALERT", SENT, "first\n")
    second = write_message(tmp_path, "megatron", "lead", "NOTIFICATION", "cp guard ALERT", SENT, "second\n")
    assert (first.name, second.name) == (
        "2026-12-15T094501-cp-guard-alert-2.md",
        "2026-12-15T094501-cp-guard-alert-3.md",
    )
    assert [peer_msg.read_message(path)[1] for path in (first, second)] == ["first\n", "second\n"]
    assert sorted(path.name for path in tmp_path.glob("*.md")) == [first.name, second.name]


def test_an_inbox_that_does_not_exist_is_an_error(tmp_path):
    with pytest.raises(OSError):
        write_message(tmp_path / "absent", "megatron", "lead", "NOTIFICATION", "cp guard STOP", SENT, "body\n")
