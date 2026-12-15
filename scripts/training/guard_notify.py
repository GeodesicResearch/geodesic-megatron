# Copyright (c) 2026, Geodesic Research.
# Licensed under the Apache License, Version 2.0.
"""Mail a person what a stage guard finds, through a peer-msg inbox (``scripts/inbox_message.py``).

A guard config's ``notify`` section holds ``inbox``, ``to``, ``from`` and ``repeat_minutes``. The guard writes ``to``
and ``from`` into each message as its recipient and its sender. The guard mails each stop, hold, stall, failed cancellation and failure of its own
once. It mails a standing alert when the alert first appears. It mails the alert again each time ``repeat_minutes``
pass while the alert stands. A message that cannot be written gets a line in the guard's record, and the guard goes
on.

The stage guard (``scripts/training/stage_guard.py``) runs under the host Python 3.6, so this module keeps to the
standard library and to Python 3.6.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
# Run as a script, only scripts/training/ is on sys.path; the repo root makes the shared modules importable.
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from scripts.inbox_message import write_message  # noqa: E402
from scripts.mapping_keys import require_keys  # noqa: E402
from scripts.mapping_values import require_int, require_string  # noqa: E402


NOTIFY_KEYS = frozenset({"inbox", "to", "from", "repeat_minutes"})


class Notify(NamedTuple):
    """Where a guard mails a person: the peer-msg inbox, the names it writes as each message's recipient and sender,
    and the minutes after which a standing alert is mailed again."""

    inbox: Path
    recipient: str
    sender: str
    repeat_minutes: int


def load_notify(where: str, raw: Any) -> Notify:
    """A guard config's ``notify`` section; ``where`` names the config in an error. A leading ``~`` of the inbox is
    the home folder of the user the guard runs as. A relative inbox resolves against the repository root.

    Raises ValueError on a key other than ``NOTIFY_KEYS``, a missing key, an empty name, or a ``repeat_minutes`` below
    1."""
    section = require_keys(raw, "{}: notify".format(where), NOTIFY_KEYS)
    inbox = require_string(section["inbox"], "{}: notify.inbox".format(where))
    return Notify(
        inbox=REPO_ROOT / Path(inbox).expanduser(),
        recipient=require_string(section["to"], "{}: notify.to".format(where)),
        sender=require_string(section["from"], "{}: notify.from".format(where)),
        repeat_minutes=require_int(section["repeat_minutes"], "{}: notify.repeat_minutes".format(where), 1),
    )


class Notifier:
    """Mails a stage guard's events and standing alerts to the ``notify`` inbox. A notifier whose ``notify`` is None
    mails nothing. ``record`` writes a line to the guard's record, at ``record_path``. Each message written, or not
    written, gets a line there."""

    def __init__(self, notify: Optional[Notify], stage: str, record_path: Path, record: Callable[[str], None]):
        self.notify = notify
        self.stage = stage
        self.record_path = record_path
        self.record = record
        # When each standing alert was last mailed.
        self.mailed: Dict[str, datetime] = {}

    def event(self, word: str, lines: List[str], now: datetime) -> None:
        """Mail an event of the stage (STOP, HOLD, STALL, CANCEL FAILED, GUARD FAILED) at ``now``, a UTC time."""
        self._write(word, lines, now)

    def alerts(self, standing: Dict[str, List[str]], now: datetime) -> None:
        """Mail each alert in ``standing`` (its key and its lines) that is new, or that was last mailed
        ``repeat_minutes`` or more before ``now``. An alert absent from ``standing`` no longer stands, so it is new
        when it comes back."""
        self.mailed = {key: when for key, when in self.mailed.items() if key in standing}
        if self.notify is None:
            return
        repeat = timedelta(minutes=self.notify.repeat_minutes)
        for key, lines in sorted(standing.items()):
            if key in self.mailed and now - self.mailed[key] < repeat:
                continue
            if self._write("ALERT", lines, now):
                self.mailed[key] = now

    def _write(self, word: str, lines: List[str], now: datetime) -> bool:
        if self.notify is None:
            return False
        body = "{} from the stage guard of {} at {}.\n\n{}\n\nRecord: {}\n".format(
            word, self.stage, now.strftime("%Y-%m-%dT%H:%M:%SZ"), "\n".join(lines), self.record_path
        )
        subject = "{} guard {}".format(self.stage, word)
        notify = self.notify
        try:
            message = write_message(notify.inbox, notify.sender, notify.recipient, "NOTIFICATION", subject, now, body)
        except OSError as error:
            self.record("NOTIFY FAILED: {} not written to {}: {}".format(word, notify.inbox, error))
            return False
        self.record("NOTIFIED {}: {}".format(word, message))
        return True
