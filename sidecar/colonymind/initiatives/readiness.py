"""A process-local hint that the authoritative dispatch or outbox pull can change."""
from __future__ import annotations

import asyncio
import secrets
import threading


class Readiness:
    """Compare and subscribe under one lock, including changes made by worker threads.

    The token is opaque and changes across process restarts. No payload,
    task identity or delivery entitlement travels with a notification.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._token = secrets.token_hex(16)
        self._waiters = set()
        self.changes = 0

    def publish(self):
        with self._lock:
            self._token = secrets.token_hex(16)
            self.changes += 1
            waiting, self._waiters = self._waiters, set()
        for loop, event in waiting:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                pass  # loop closed at shutdown

    async def wait(self, since: str, *, timeout: float = 12.0) -> str:
        pair = asyncio.get_running_loop(), asyncio.Event()
        with self._lock:
            if since != self._token:
                return self._token
            self._waiters.add(pair)
        try:
            await asyncio.wait_for(pair[1].wait(), timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            with self._lock:
                self._waiters.discard(pair)
        with self._lock:
            return self._token
