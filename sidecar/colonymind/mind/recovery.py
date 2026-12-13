"""Recover lost worker handoffs without creating, approving or rerunning work.

An early pull can re-offer only the original approved intention. The adapter
retains its stable board key. A fresh native board receipt can repair a lost
binding but never attests completion. Silence alone never frees a bound task.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timedelta
import json
import logging

from colonymind.commitments.work import deadline_claims
from colonymind.initiatives.models import StoredInitiative
from colonymind.initiatives.store import SettleGuard, TransitionRefused

logger = logging.getLogger(__name__)

PAGE = 200
ACK_GRACE = timedelta(seconds=15)
BACKOFF = timedelta(minutes=1)
MAX_AGE = timedelta(minutes=5)
MAX_SIGNALS = 2
APPROVED = "kind='task' AND status='approved' AND outcome IS NULL"
PENDING = APPROVED + " AND (expires_at IS NULL OR julianday(expires_at)>julianday(?))"
UNBOUND = """assigned_at IS NULL AND coalesce(hermes_ref,'')=''"""


def _stamp(value):
    if not isinstance(value, str):
        return None
    try:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return instant if instant.tzinfo else None
    except ValueError:
        return None


def _board_time(payload, now):
    """Accept only a current snapshot from the body holding the dispatcher."""
    if not isinstance(payload, dict) or "observations" in payload:
        return None
    body = payload.get("body")
    if not isinstance(body, dict) or body.get("dispatcher") is not True or body.get("stale") is not False:
        return None
    observed = _stamp(payload.get("observed_at"))
    if observed is None or not now - MAX_AGE <= observed <= now:
        return None
    return observed


class DispatchRecovery:
    def __init__(self, store, deadlines, worker_profile):
        self.store = store
        self.deadlines = deadlines
        self.worker_profile = worker_profile
        self._after = {}
        self.rebound = 0

    def _page(self, now, *, recovery):
        """Walk the queue oldest first. A full page of reserved jobs cannot starve the next page."""
        after = self._after.get(recovery)
        fields = "id, created_at, source_id, type" if recovery else "*"
        where = PENDING + " AND " + UNBOUND if recovery else APPROVED
        params = (now.isoformat(),) if recovery else ()
        query = f"SELECT {fields} FROM generic_initiatives WHERE {where}"
        order = " ORDER BY created_at, id LIMIT ?"
        db = self.store._db
        rows = []
        if after:
            rows = db.execute(query + " AND (created_at, id) > (?, ?)" + order,
                              (*params, *after, PAGE + 1)).fetchall()
        if not rows:
            rows = db.execute(query + order, (*params, PAGE + 1)).fetchall()
        self._after[recovery] = (rows[PAGE - 1]["created_at"], rows[PAGE - 1]["id"]) if len(rows) > PAGE else None
        return rows[:PAGE]

    def page(self, now):
        """Include elapsed windows so a withdrawn plan or goal can still be cancelled before expiry."""
        if not hasattr(self.store, "_db"):
            return self.store.intentions(status=["approved"], kind=["task"], limit=PAGE)
        return [StoredInitiative.from_row(dict(row)) for row in self._page(now, recovery=False)
                if row["expires_at"] is None or _stamp(row["expires_at"]) is not None]

    def _approval(self, row):
        queued, last, count = self.store._db.execute("""
            SELECT max(CASE WHEN action='queued' THEN timestamp END),
                   max(CASE WHEN action='dispatch_recovery' THEN timestamp END),
                   sum(CASE WHEN action='dispatch_recovery' THEN 1 ELSE 0 END)
            FROM assignment_history WHERE initiative_id=?
        """, (row.id,)).fetchone()
        approved = _stamp(queued) if queued else row.created_at
        return approved, _stamp(last), count or 0

    def _record(self, row, attempt, reason, now):
        """Persist the wake once even if two reconcilers race. Normal polling survives a lost signal."""
        db = self.store._db
        details = json.dumps({"reason": reason, "attempt": attempt + 1})
        with db:
            result = db.execute(f"""
                INSERT INTO assignment_history (initiative_id, agent_id, action, timestamp, details)
                SELECT id, ?, 'dispatch_recovery', ?, ? FROM generic_initiatives
                WHERE id=? AND {PENDING} AND {UNBOUND}
                  AND (SELECT count(*) FROM assignment_history WHERE initiative_id=?
                       AND action='dispatch_recovery')=?
            """, (self.store.MIND_ACTOR, now.isoformat(), details, row.id, now.isoformat(), row.id, attempt))
        return result.rowcount == 1

    async def due(self, now, blocked):
        """Bring the next pull forward after an expired reservation or a missed pickup.

        Operate only on recent approvals or recent lease evidence. The ordinary
        dispatcher remains responsible for all effects and the retry budget.
        """
        if not hasattr(self.store, "_db"):
            return 0
        pending = self._page(now, recovery=True)
        ids = [r["source_id"] for r in pending if r["type"] == "commitment_overdue"]
        try:
            claims = await asyncio.to_thread(deadline_claims, self.deadlines.store, ids, now) if ids else {}
        except Exception as exc:
            logger.warning("dispatch recovery deferred (%s)", type(exc).__name__)
            return 0
        signals = 0
        for item in pending:
            # A binding or withdrawal may have landed during the reservation read.
            row = self.store.get(item["id"])
            if (not row or row.status != "approved" or row.assigned_at or row.hermes_ref or row.outcome
                    or (row.expires_at and row.expires_at <= now)):
                continue
            claim = claims.get(row.source_id) if row.type == "commitment_overdue" else None
            if claim and claim[0] == "held":
                self.deadlines.defer(claim[2])
                continue
            approval, last, count = self._approval(row)
            if count >= MAX_SIGNALS or not approval or approval > now:
                continue
            ended = claim[2] if claim and claim[2] >= approval else None
            if now - (ended or approval) > MAX_AGE:
                continue
            if ended and (last is None or ended > last):
                due, reason = ended, "reservation_ended"
            else:
                due, reason = (last + BACKOFF if last else approval + ACK_GRACE), "pickup_pending"
            if due > now:
                self.deadlines.defer(due)
            elif not blocked(row) and self._record(row, count, reason, now):
                signals += 1
                if count + 1 < MAX_SIGNALS:
                    self.deadlines.defer(now + BACKOFF)
        return signals

    def reconcile(self, payload, now, blocked):
        """Reattach a positively identified native task when its creation ack was lost.

        Never infer a missing task from a partial board listing. Refuse aliases,
        ambiguous keys, held jobs, stale snapshots and out-of-order evidence.
        """
        observed = _board_time(payload, now)
        entries = payload.get("mind_tasks") if observed else None
        if not isinstance(entries, list) or not entries or len(entries) > PAGE:
            return 0
        items = [r for r in entries if isinstance(r, dict) and isinstance(r.get("id"), str)
                 and isinstance(r.get("intention_id"), str)]
        tasks = Counter(r["id"] for r in items)
        intentions = Counter(r["intention_id"] for r in items)
        if not intentions:
            return 0
        # Most snapshots repeat rows already attached. Load full contexts
        # only when the board can repair an actual gap.
        marks = ",".join("?" for _ in intentions)
        pending = {r[0] for r in self.store._db.execute(
            f"SELECT id FROM generic_initiatives WHERE {PENDING} AND {UNBOUND} AND id IN ({marks})",
            (now.isoformat(), *intentions))}
        count = 0
        for item in items:
            ident, ref = item["intention_id"], item["id"]
            if (ident not in pending or not ref.strip() or len(ref) > 200 or tasks[ref] != 1 or intentions[ident] != 1
                    or item.get("idempotency_key") != f"mind:{ident}" or item.get("created_by") != "colonymind"
                    or item.get("assignee") != self.worker_profile or item.get("block_kind")
                    or item.get("status") not in ("ready", "todo", "running")):
                continue
            created = _stamp(item.get("created_at"))
            if not created or created > observed:
                continue
            if item["status"] == "running":
                started, run = _stamp(item.get("started_at")), item.get("run")
                if (not started or not created <= started <= observed or not isinstance(run, dict)
                        or not run.get("id") or run.get("ended_at")):
                    continue
            if self.store._db.execute(
                    "SELECT 1 FROM generic_initiatives WHERE hermes_kind='kanban' AND hermes_ref=? LIMIT 1",
                    (ref,)).fetchone():
                continue
            row = self.store.get(ident)
            if (not row or row.kind != "task" or row.status != "approved" or row.outcome or row.hermes_ref
                    or row.assigned_at or (row.expires_at and row.expires_at <= now)):
                continue
            approved, _, _ = self._approval(row)
            # Native board timestamps have one-second precision.
            if not approved or created < approved.replace(microsecond=0) or approved > observed:
                continue
            if blocked(row) or (row.type == "commitment_overdue" and self.deadlines.reserved(row.source_id, now)):
                continue
            try:
                self.store.transition(ident, "dispatched", action="bound", at=now,
                                      guard=SettleGuard(expect=("approved",)), hermes_kind="kanban",
                                      hermes_ref=ref, assigned_at=now,
                                      details={"hermes_ref": ref, "recovered": "board_observation"})
            except TransitionRefused:
                continue
            count += 1
        self.rebound += count
        return count
