"""Continue a bounded owner review from current, person-scoped source records."""
from __future__ import annotations

from contextlib import closing
import hashlib
from itertools import zip_longest
import json
from typing import NamedTuple

PENDING = "lessons.pending_sessions"


class Deferred(NamedTuple):
    text: str | None = None
    waiting: int = 0
    dropped: int = 0


def _latest(conn, owner, lower, sessions=()):
    """Yield one latest source per session with the same tie-break as the eight-turn reader."""
    from .consolidate import SELF_TURN_SQL

    selected = f"AND s.session_id IN ({','.join('?' * len(sessions))}) " if sessions else ""
    rows = conn.execute(
        "SELECT session_id, last_at, turn_id, content_sha256 FROM ("
        "SELECT s.session_id, coalesce(s.occurred_at, s.ingested_at) AS last_at, s.turn_id, s.content_sha256, "
        "row_number() OVER (PARTITION BY s.session_id ORDER BY coalesce(s.occurred_at, s.ingested_at) DESC, "
        "s.rowid DESC) AS position FROM turn_sources s "
        f"WHERE s.contact_id=? AND s.scope='person' AND {SELF_TURN_SQL} {selected}"
        "AND coalesce(s.occurred_at, s.ingested_at) >= ?) WHERE position=1 ORDER BY last_at DESC, session_id DESC",
        (owner, *sessions, lower))
    for row in rows:
        key = hashlib.sha256(json.dumps([owner, *row], separators=(",", ":")).encode()).hexdigest()
        yield dict(row, key=key)


def candidates(conn, owner, since, saved):
    """Preserve newest-first for new sessions and alternate with outstanding revisions."""
    pending = json.loads(saved) if saved else {}
    lower = min(since, pending.get("oldest", since))
    waiting = dict.fromkeys(pending.get("keys", ()))
    fresh = []
    for item in _latest(conn, owner, lower):
        # A newer source supersedes the queued revision and enters as fresh.
        if item["last_at"] > since:
            fresh.append(dict(item, pending=False))
        elif item["key"] in waiting:
            waiting[item["key"]] = dict(item, pending=True)
    backlog = [item for item in waiting.values() if item]
    return [item for pair in zip_longest(fresh, backlog) for item in pair if item]


def remainder(rows, limit) -> Deferred:
    """Carry earlier omissions first. Persist hashes and a time bound, never message bodies."""
    queue = sorted(rows, key=lambda item: not item["pending"])[:limit]
    if not queue:
        return Deferred()
    value = {"oldest": min(item["last_at"] for item in queue), "keys": [item["key"] for item in queue]}
    return Deferred(json.dumps(value, separators=(",", ":")), len(queue), len(rows) - len(queue))


def current(ledger, owner, sessions):
    """Recheck just the deferred heads after an asynchronous decision."""
    pending = {s["session_id"]: s["pending_key"] for s in sessions if s.get("pending_key")}
    if not pending:
        return True
    lower = min(session["turns"][-1]["at"] for session in sessions if session.get("pending_key"))
    with closing(ledger._connect()) as conn:
        return pending == {row["session_id"]: row["key"] for row in _latest(conn, owner, lower, pending)}
