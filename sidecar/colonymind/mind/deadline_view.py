"""Bounded owner deadline view. Reading it never claims work, wakes the mind or advances a schedule."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import sqlite3

from colonymind.commitments import work
from colonymind.commitments.deadlines import heads_up_at
from colonymind.util.temporal import parse_utc_timestamp

from . import audit, drives

_LIMIT = 10
_UNKNOWN = ("unknown", None)


def owner_session(mind, session: str) -> bool:
    """Require an attributed owner turn. A checkpoint or an agent's own message cannot establish identity."""
    path = mind.state_dir / "turn-idempotency.db"
    if not path.is_file():
        return False
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        return db.execute("""
            SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM group_chat_sessions WHERE session_id=:session)
              AND NOT EXISTS (SELECT 1 FROM turn_sources WHERE session_id=:session AND contact_id<>:owner)
              AND EXISTS (
                SELECT 1 FROM turn_sources s
                WHERE s.session_id=:session AND s.contact_id=:owner AND s.scope='person'
                  AND NOT EXISTS (SELECT 1 FROM source_attribution_invalidations i WHERE i.source_id=s.turn_id)
                  AND EXISTS (SELECT 1 FROM json_each(s.messages_json) m WHERE json_extract(m.value,'$.role')='user')
              )
        """, {"session": session, "owner": mind.owner_id}).fetchone() is not None


def _stamp(at: datetime | None) -> str | None:
    return at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z") if at is not None else None


def _title(description: str) -> str:
    for line in description[:1024].splitlines():
        text = " ".join("".join(c for c in line if c.isprintable() or c.isspace()).split())
        if text:
            return audit.hidden_text(text)[:100]
    return "Commitment"


def _receipt(row, *, due, event, now):
    """Describe only a recorded action on this schedule. Dispatch does not attest continued activity."""
    created = parse_utc_timestamp(row["created_at"])
    if parse_utc_timestamp(row["due_at"]) != due or created is None or not event <= created <= now:
        return _UNKNOWN
    status = row["status"]
    if status in {"sent", "done"} and row["outcome"] == "done" and row["verified"] in {"check", "owner"}:
        # A check can also contradict a previously successful worker report.
        if row["assessment"] not in (None, "confirmed") or row["verdict"] in ("wrong", "not_useful", "dismissed"):
            return _UNKNOWN
        completed = parse_utc_timestamp(row["completed_at"])
        if completed and created <= completed <= now:
            return "settled", _stamp(completed)
    # The outbox records a successful handoff with verified=none. An exact
    # matching send receipt shows a message went out, never completion of work.
    if status == "sent" and row["outcome"] == "done" and row["bound"] and row["hermes_kind"] == "message":
        sent = parse_utc_timestamp(row["issued_at"])
        if sent and created <= sent <= now and sent == parse_utc_timestamp(row["completed_at"]):
            return "sent", _stamp(sent)
    if status == "failed" and row["outcome"] == "failed":
        # Both native workers and the outbox use failed_at. A completed_at-only terminal is also readable.
        failed = parse_utc_timestamp(row["failed_at"] if row["failed_at"] is not None else row["completed_at"])
        if failed and created <= failed <= now:
            return "failed", _stamp(failed)
    if status == "expired":
        expired = parse_utc_timestamp(row["cancelled_at"])
        if expired and created <= expired <= now:
            return "stale", _stamp(expired)
    if status in {"proposed", "asked", "approved", "dispatched", "sending"}:
        expires = parse_utc_timestamp(row["expires_at"])
        if expires and created <= expires <= now:
            return "stale", _stamp(expires)
        if row["outcome"] and row["outcome"] != "blocked":
            return _UNKNOWN
        if status in {"proposed", "asked", "approved"}:
            return "waiting", _stamp(created)
        issued = parse_utc_timestamp(row["issued_at"])
        if issued and created <= issued <= now and (status == "sending" or row["bound"]):
            return ("waiting" if row["outcome"] == "blocked" else "issued"), _stamp(issued)
    return _UNKNOWN


def _evidence(db, mind, item, due, warning, now):
    if db is None:
        return _UNKNOWN
    # Compute the native duty key without constructing a body from the original transcript.
    item = {**item, "description": "", "source_context": ""}
    if due > now:
        if warning is None or warning > now:
            return _UNKNOWN
        candidate = drives.heads_up_candidate(item, warning, due, now)
        event = warning
    else:
        candidate = drives.commitment_candidate(item, due, now, owner_id=mind.owner_id,
                                                people_on=mind.faculties["people"])
        event = due
    # Only project timestamps, flags and lifecycle fields. Never load context, results, history details
    # or references. Read from a separate snapshot, not the tick's shared writer connection.
    for key in (candidate.dedup_key, *drives.former_keys(candidate)):
        rows = db.execute("""
            SELECT status, outcome, verified, created_at, due_at, expires_at, completed_at, failed_at, cancelled_at,
                   verdict, CASE WHEN json_valid(result_metadata)
                     THEN json_extract(result_metadata, '$.objective.assessment') END AS assessment,
                   hermes_kind, coalesce(hermes_ref, '')<>'' AS bound,
                   (SELECT h.timestamp FROM assignment_history h WHERE h.initiative_id=i.id
                      AND h.action=CASE WHEN i.status IN ('sending', 'sent') THEN i.status ELSE 'bound' END
                      ORDER BY h.id DESC LIMIT 1) AS issued_at
            FROM generic_initiatives i WHERE dedup_key=? AND type=? AND kind=?
              AND source_type='commitment' AND source_id=? LIMIT 2
        """, (key, candidate.type, candidate.kind, item["id"])).fetchall()
        if rows:
            return _receipt(rows[0], due=due, event=event, now=now) if len(rows) == 1 else _UNKNOWN
    return _UNKNOWN


def _item(db, mind, row, claims, now):
    due = parse_utc_timestamp(row["due_at"])
    warning = heads_up_at(row, due)
    state = "overdue" if due <= now else "heads_up" if warning and warning <= now else "upcoming"
    try:
        receipt, at = _evidence(db, mind, row, due, warning, now)
    except (ValueError, TypeError, OverflowError, OSError, sqlite3.Error):
        receipt, at = _UNKNOWN
    claim, observed, _ = claims.get(row["id"], ("unknown", None, None))
    if claim not in {"held", "expired", "released"} or observed is None or observed > now:
        claim, observed = _UNKNOWN
    return {"title": _title(row["description"]), "due_at": _stamp(due), "heads_up_at": _stamp(warning),
            "state": state, "receipt": receipt, "receipt_at": at, "work_claim": claim,
            "observed_at": _stamp(observed)}


@contextmanager
def _receipts(store):
    """Unavailable initiative evidence must not erase known deadlines or create a database."""
    db = None
    try:
        try:
            db = sqlite3.connect(store._db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.25)
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            db.execute("SELECT 1 FROM generic_initiatives LIMIT 1")
        except sqlite3.Error:
            yield None
        else:
            yield db
    finally:
        if db is not None:
            db.close()


def snapshot(mind) -> dict:
    """Use one clock sample for both bounded pages and the next strictly future deadline or warning."""
    now = mind.clock().astimezone(timezone.utc)
    store = mind.commitments
    overdue = store.deadline_window(now, limit=_LIMIT + 1, due_only=True)
    upcoming = store.upcoming_deadlines(now, limit=_LIMIT + 1)
    selected = overdue[:_LIMIT] + upcoming[:_LIMIT]
    claims = work.deadline_claims(store, [row["id"] for row in selected], now)
    with _receipts(mind.store) as db:
        items = [_item(db, mind, row, claims, now) for row in selected]
    # The normal gate grants a startup grace period. Only an actual observed pull supplies a timestamp.
    last_pull = getattr(mind, "last_pull_at", None)
    if not isinstance(last_pull, datetime) or last_pull.tzinfo is None or last_pull > now:
        last_pull = None
    split = min(_LIMIT, len(overdue))
    return {"as_of": _stamp(now), "enabled": mind.enabled and not mind.body_stale(now),
            "last_pull_at": _stamp(last_pull), "next_deadline_at": _stamp(store.next_deadline(now)),
            "overdue": items[:split], "more_overdue": len(overdue) > _LIMIT,
            "upcoming": items[split:], "more_upcoming": len(upcoming) > _LIMIT}
