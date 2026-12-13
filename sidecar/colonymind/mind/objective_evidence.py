"""Separate a report, a completed run and an independently observed objective.

Report fields remain useful to other workers. A board receipt attests that a
step ran. Neither can certify an external change or teach a winning approach.
Only the sidecar constructs this assessment, from the original check and
its own stores. It never copies a worker's evidence into the decision.
"""
from __future__ import annotations

import json
import re
from datetime import timedelta

from colonymind.config import env_bool
from colonymind.initiatives.models import StoredInitiative
from colonymind.util.temporal import parse_utc_timestamp

EXTERNAL = frozenset({"commitment_resolved", "reply_recorded"})
NEGATIVE = frozenset({"wrong", "dismissed", "not_useful"})


def enabled():
    return env_bool("COLONYMIND_OBJECTIVE_VERIFICATION")


def spec(check):
    if isinstance(check, str):
        try:
            check = json.loads(check)
        except (ValueError, RecursionError):
            return {}
    return check if isinstance(check, dict) else {}


def _instant(stamp):
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float, str)) and not hasattr(stamp, "tzinfo"):
        return None
    try:
        return parse_utc_timestamp(stamp)
    except (ValueError, TypeError, OSError, OverflowError):
        return None


def _resolution(record, now):
    if record.get("status") == "cancelled":
        return False
    if record.get("status") != "fulfilled":
        return None
    meta = record.get("metadata")
    action = meta.get("resolution") if isinstance(meta, dict) else None
    if not isinstance(action, dict) or action.get("by") not in ("owner", "conversation"):
        return None
    stamp = _instant(action.get("at"))
    made = _instant(record.get("made_at"))
    if not stamp or not made or not made <= stamp <= now or stamp != _instant(record.get("fulfilled_at")):
        return None
    return action.get("outcome") == "done"


def _reply(record, now):
    if record.get("state") == "cancelled":
        return False
    reply = record.get("reply")
    if not isinstance(reply, dict):
        return False if record.get("state") == "expired" else None
    recorded = _instant(reply.get("recorded_at"))
    matches = reply.get("matches")
    if not recorded or recorded > now or not isinstance(matches, list):
        return None
    for item in matches:
        if not isinstance(item, dict):
            continue
        at = _instant(item.get("ts"))
        if (at and at <= recorded and record.get("outbound_ref") and item.get("external_ref")
                and item.get("reply_to_ref") == record["outbound_ref"] and item.get("receipt_ref")
                and item["receipt_ref"] == record.get("resolution_ref")):
            return True
    return None


def external(check, commitments, followups, now, subject=None):
    """Return True for positive evidence, False for contradiction or None for missing evidence."""
    if check.get("kind") == "commitment_resolved":
        store, ident, key, source = commitments, check.get("commitment_id"), "id", "commitment"
    else:
        store, ident, key, source = followups, check.get("wait_id"), "wait_id", "reply_wait"
    if store is None or not isinstance(ident, str) or not ident:
        return None
    if subject and subject.source_type in ("commitment", "reply_wait"):
        if subject.source_type != source or subject.source_id != ident:
            return False
    try:
        record = store.get(ident)
    except (ValueError, KeyError):
        return None
    if not isinstance(record, dict) or record.get(key) != ident:
        return None
    if subject and subject.source_type == source:
        stamp = "expected_at" if source == "reply_wait" else "due_at"
        if subject.due_at != _instant(record.get(stamp)):
            return False
        if subject.type == "commitment_overdue":
            from .drives import task_key
            if subject.dedup_key != task_key(record):
                return False  # A later conversation can reassign even the very same deadline.
    if source == "reply_wait":
        return _reply(record, now)
    return _resolution(record, now)


def populated(field, summary, result):
    """A nonempty named field can satisfy the output contract, never a fact check."""
    if isinstance(result, dict) and field in result:
        value = result[field]
    else:
        text = (summary or "").strip()
        if text.startswith("{"):
            value = spec(text).get(field)
        else:
            matches = re.findall(rf"(?im)^[ \t]*(?:[-*] )?[*_]*{re.escape(field)}[*_]*[ \t]*[:=][* \t]*([^\r\n]*)", text)
            value = matches[-1] if matches else None
    if not isinstance(value, str):
        return bool(value)
    value = value.strip(" \t\r\n*_`'\".").casefold()
    return value not in ("", "false", "null", "none", "missing", "unknown", "n/a", "unavailable") and not value.startswith("<")


def assess(row, passed, now, *, owner):
    kind = str(spec(row.success_check).get("kind") or "")
    if owner:
        status, basis = "confirmed", "owner"
    elif kind in EXTERNAL:
        status = "missing" if passed is None else "confirmed" if passed else "contradicted"
        basis = kind
    elif row.kind == "goal" and kind == "steps_done" and passed is True:
        status, basis = "completed_steps", "steps_done"
    else:
        status, basis = ("missing" if passed is False else "reported"), "worker"
    return {"assessment": status, "basis": basis, "at": now.isoformat()}


def confirmed(row):
    if getattr(row, "verdict", None) in NEGATIVE:
        return False
    data = getattr(row, "result_metadata", None) or {}
    proof = data.get("objective") or {}
    if getattr(row, "verified", None) == "owner":
        return not proof or proof.get("basis") == "owner" and proof.get("assessment") == "confirmed"
    basis = str(proof.get("basis") or "")
    return (getattr(row, "verified", None) == "check" and proof.get("assessment") == "confirmed"
            and basis in EXTERNAL and basis == spec(row.success_check).get("kind")
            and (data.get("check") or {}).get("passed") is True)


def pending(row):
    """Hold ambiguous effects on their existing idempotency key, including after restart."""
    proof = (row.result_metadata or {}).get("objective") or {}
    return (row.kind == "task" and row.outcome == "done" and proof.get("assessment") in ("missing", "reported")
            and row.verdict not in NEGATIVE and not confirmed(row))


def waiting(store, after, limit=16):
    """Rotate over pending source-bound checks without reissuing any work."""
    db = getattr(store, "_db", None)
    if db is None:
        return [], ""
    rows = db.execute("""
        SELECT * FROM generic_initiatives
         WHERE kind='task' AND status='done' AND outcome='done' AND verified='none'
           AND source_type IN ('commitment','reply_wait') AND id > ?
           AND CASE WHEN json_valid(result_metadata)
                THEN json_extract(result_metadata,'$.objective.assessment') END = 'missing'
         ORDER BY id LIMIT ?""", (after, limit)).fetchall()
    items = [StoredInitiative.from_row(dict(row)) for row in rows]
    return items, items[-1].id if len(items) == limit else ""


def _receipt(row):
    """Read a bound board run, allowing stock integer-second timestamps."""
    if (row.hermes_kind != "kanban" or not row.hermes_ref or not row.assigned_at or not row.completed_at
            or not row.created_at <= row.assigned_at <= row.completed_at):
        return None
    run = (row.result_metadata or {}).get("run")
    if not isinstance(run, dict) or run.get("status") != "done" or run.get("outcome") != "completed":
        return None
    start, end = _instant(run.get("started_at")), _instant(run.get("ended_at"))
    if (type(run.get("id")) is not int or run["id"] < 1 or not start or not end
            or not row.assigned_at - timedelta(seconds=1) <= start <= end <= row.completed_at):
        return None
    return run["id"]


def completed(rows):
    """Count a native receipt once. Corrections and replayed runs cannot move a plan forward."""
    seen_refs, seen_runs = set(), set()
    accepted = []
    for row in rows:
        if row.outcome != "done" or row.status != "done" or row.verdict in NEGATIVE:
            continue
        receipt = _receipt(row)
        claim = str(spec(row.success_check).get("kind") or "")
        if not confirmed(row) and (receipt is None or claim in EXTERNAL):
            continue
        if (row.hermes_ref and row.hermes_ref in seen_refs) or receipt in seen_runs:
            continue
        if row.hermes_ref:
            seen_refs.add(row.hermes_ref)
        if receipt is not None:
            seen_runs.add(receipt)
        accepted.append(row)
    return accepted
