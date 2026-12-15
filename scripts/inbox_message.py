# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Write a message into a peer's file inbox as the peer-msg skill writes one.

This module is a Python 3.6 port of ``deliver`` and ``scalar`` in the peer-msg skill's ``peer_msg.py``. The stage
guard writes its mail through it under the host Python 3.6, and ``peer_msg.py`` needs Python 3.10. The skill lives in
the tooling submodule, which this repository does not change. ``tests/unit_tests/test_inbox_message.py`` reads each
message with ``peer_msg.py``'s own reader and checks the quoting against its ``scalar``, so a drift fails the tests.

A message is a Markdown file. Its YAML front matter holds ``from``, ``to``, ``type``, ``subject`` and ``timestamp``.
Its name is ``<UTC time>-<subject slug>.md``. A name that the inbox or its ``processed/`` folder already holds gets
the suffix ``-2``, then ``-3``, and so on. The module writes the whole text under a temporary name first. It then
takes an exclusive lock on the inbox's ``.send.lock``, which peer-msg senders also take, and renames the text to the
first free name. The receiver reads only ``*.md`` files, so it never sees part of a message.
"""

import fcntl
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path


# The words that YAML reads as a bool or a null, which a scalar must quote.
_RESERVED = {"true", "false", "yes", "no", "on", "off", "null"}


def scalar(value: str) -> str:
    """``value`` as a front-matter scalar: unquoted when YAML reads it as that text, JSON-quoted otherwise."""
    plain = re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ./-]*", value) and value.lower() not in _RESERVED
    if plain or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{6}-[a-z0-9-]+\.md", value):
        return value
    return json.dumps(value)


def subject_slug(subject: str) -> str:
    """The part of a message's file name that its subject gives."""
    return re.sub("[^a-z0-9]+", "-", subject.lower()).strip("-")[:40].rstrip("-") or "msg"


def message_text(sender: str, recipient: str, kind: str, subject: str, sent: datetime, body: str) -> str:
    """The message's text: its front matter, then ``body``. ``sent`` is a UTC time."""
    fields = (("from", sender), ("to", recipient), ("type", kind), ("subject", subject))
    envelope = "".join("{}: {}\n".format(key, scalar(value)) for key, value in fields)
    return "---\n{}timestamp: {}\n---\n\n{}".format(envelope, sent.strftime("%Y-%m-%dT%H:%M:%SZ"), body)


def write_message(
    inbox: Path, sender: str, recipient: str, kind: str, subject: str, sent: datetime, body: str
) -> Path:
    """Write a message into ``inbox`` whole and return its path. ``sent`` is a UTC time, which names the file too.

    Raises:
        OSError: the inbox cannot be written.
    """
    inbox = Path(inbox)
    handle, temporary = tempfile.mkstemp(prefix=".peer-", dir=str(inbox))
    try:
        with os.fdopen(handle, "w") as stream:
            stream.write(message_text(sender, recipient, kind, subject, sent, body))
            stream.flush()
            os.fsync(stream.fileno())
        base = "{}-{}".format(sent.strftime("%Y-%m-%dT%H%M%S"), subject_slug(subject))
        with open(str(inbox / ".send.lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            count = 1
            while True:
                target = inbox / "{}{}.md".format(base, "" if count == 1 else "-{}".format(count))
                if not target.exists() and not (inbox / "processed" / target.name).exists():
                    os.rename(temporary, str(target))
                    return target
                count += 1
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
