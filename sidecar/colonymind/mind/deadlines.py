"""Reconcile the existing mind loop with durable commitment schedules.

A timer only brings the next ordinary tick forward. Deadlines, authority,
delivery and idempotency stay in the stores and drives that own them.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime

from colonymind.commitments.deadlines import deadline_event, schedule_signature
from colonymind.commitments.work import deadline_claims

logger = logging.getLogger(__name__)


class Deadlines:
    def __init__(self, store):
        self.store = store
        self.offset = 0
        self.defer_until: datetime | None = None
        self.changed = asyncio.Event()
        self.ready = {}
        self.wakes = 0
        self.last_lag_s = None

    def listen(self, clock):
        """Only bridge post-commit hints to the event loop. Re-read after waking."""
        subscribe = getattr(self.store, "subscribe_deadlines", None)
        if not callable(subscribe):
            return lambda: None
        loop = asyncio.get_running_loop()

        def changed(row):
            ident = row.get("id")
            signature = schedule_signature(row)
            if signature and deadline_event(row, clock(), "ready"):
                self.ready[ident] = signature
            else:
                self.ready.pop(ident, None)
            self.changed.set()

        def notify(row):
            if not loop.is_closed():
                loop.call_soon_threadsafe(changed, row)

        return subscribe(notify)

    def begin(self):
        # A fresh snapshot accounts for edits through the start of this tick.
        self.ready.clear()
        self.defer_until = None
        self.changed.clear()

    def observed(self, rows):
        # Capture may publish during the tick that already handled the edit.
        # A newer schedule arriving during the read still needs its own tick.
        if self.ready:
            for row in rows:
                ident = row["id"]
                if ident in self.ready and self.ready[ident] == schedule_signature(row):
                    self.ready.pop(ident)

    def defer(self, until):
        if self.defer_until is None or until < self.defer_until:
            self.defer_until = until

    def supplement(self, rows, now):
        """Page eligible items beyond the general feed, including old warnings.

        Advance even when the front of the queue is full of already-issued
        obligations. The ordinary feed retains its undated and social items.
        """
        window = getattr(self.store, "deadline_window", None)
        if len(rows) < 500 or not callable(window):
            return rows
        limit = 128
        extra = window(now, exclude_ids={row["id"] for row in rows}, limit=limit + 1, offset=self.offset)
        self.offset = self.offset + limit if len(extra) > limit else 0
        return rows + extra[:limit]

    def reserved(self, ident, now):
        """Check again immediately before the body can pick up approved work."""
        try:
            claim = deadline_claims(self.store, [ident], now).get(ident)
        except Exception as exc:
            logger.warning("work evidence unavailable (%s)", type(exc).__name__)
            return True
        return claim is not None and claim[0] == "held"

    async def unclaimed(self, pairs, now):
        """A still-reserved task waits. A reminder is independent of task ownership."""
        ids = [c.source_id for _, c in pairs if c.type == "commitment_overdue"]
        if not ids:
            return pairs
        try:
            claims = await asyncio.to_thread(deadline_claims, self.store, ids, now)
        except Exception as exc:
            logger.warning("work evidence unavailable (%s)", type(exc).__name__)
            return [(r, c) for r, c in pairs if c.type != "commitment_overdue"]
        held = {ident for ident, (state, _, _) in claims.items() if state == "held"}
        for ident in held:
            self.defer(claims[ident][2])
        return [(r, c) for r, c in pairs if c.type != "commitment_overdue" or c.source_id not in held]

    async def wait(self, wake, interval, since, clock):
        """One monotonic idle budget. A schedule edit re-plans without resetting it.

        Look forward from the snapshot, not tick completion: a deadline can
        pass during a slow tick. Recheck wall time on either side of a sleep.
        While armed, clock steps need no database polling or extra model calls.
        """
        loop = asyncio.get_running_loop()
        stop_at = loop.time() + interval
        lookup = getattr(self.store, "next_deadline", None)
        explicit = asyncio.create_task(wake.wait())
        edit = None
        try:
            while not wake.is_set() and loop.time() < stop_at:
                self.changed.clear()
                target = self.defer_until
                if since is not None and callable(lookup):
                    try:
                        at = await asyncio.to_thread(lookup, since)
                    except Exception as exc:
                        logger.warning("deadline scan unavailable (%s)", type(exc).__name__)
                        at = None
                    if at and (target is None or at < target):
                        target = at
                edit = asyncio.create_task(self.changed.wait())
                while not wake.is_set() and not self.changed.is_set():
                    timeout = stop_at - loop.time()
                    if timeout <= 0:
                        return
                    if since is not None and self.ready:
                        self.wakes += 1
                        self.last_lag_s = None
                        return
                    if target is not None:
                        left = (target - clock()).total_seconds()
                        if left <= 0:
                            self.wakes += 1
                            self.last_lag_s = round(-left, 4)
                            return
                        timeout = min(timeout, left, 2.0)
                    await asyncio.wait((explicit, edit), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                edit.cancel()
                await asyncio.gather(edit, return_exceptions=True)
        finally:
            tasks = [task for task in (explicit, edit) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
