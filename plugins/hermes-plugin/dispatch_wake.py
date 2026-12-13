"""Optional dispatch wakeups. The single body thread remains the only consumer."""
from __future__ import annotations

import logging
import os
import threading

import httpx

logger = logging.getLogger(__name__)


def confirmed_binding(response, intention_id, task, key):
    """Never advance a board tick on an ignored, stale, duplicate or malformed bind."""
    if (not response.is_success or not task or task.status not in {"todo", "ready"}
            or getattr(task, "idempotency_key", None) != key or key != "mind:" + intention_id
            or getattr(task, "created_by", None) != "colonymind"):
        return False
    try:
        row = response.json()
    except ValueError:
        return False
    return (isinstance(row, dict) and row.get("id") == intention_id and row.get("kind") == "task"
            and row.get("status") == "dispatched" and row.get("hermes_kind") == "kanban"
            and row.get("hermes_ref") == task.id)


def owns_dispatcher():
    """A hook alone also fires for a CLI tick and can outlive the lock."""
    if os.environ.get("HERMES_KANBAN_TASK"):
        return False
    try:
        from gateway.run import _gateway_runner_ref
        runner = _gateway_runner_ref()
        return bool(runner and runner._running and runner._owns_kanban_dispatcher_lock())
    except Exception:
        return False


def advance_board(kb, board):
    """Ask the current dispatcher owner for one normal locked board pass.

    The host still selects eligible tasks and enforces its concurrency caps.
    Older adapters or a missing dispatcher simply retain the periodic pass.
    """
    if not board or not owns_dispatcher():
        return False
    try:
        from gateway.kanban_watchers_common import _kanban_dispatch_allowed
        from gateway.kanban_watchers_dispatcher import (
            _KanbanDispatcher, _live_caps, _resolve_dispatcher_settings,
        )
        from hermes_cli.config import load_config

        config = load_config().get("kanban", {})
        if not config.get("dispatch_in_gateway", True) or not _kanban_dispatch_allowed():
            return False
        settings = _resolve_dispatcher_settings(config, kb)
        # No cached good settings on this path. A partial save must defer to the periodic owner.
        for key, value in _live_caps(load_config).items():
            setattr(settings, key, value)
        dispatcher = _KanbanDispatcher(kb, settings)
        if board != kb.get_current_board() or board not in dispatcher._board_slugs() or not owns_dispatcher():
            return False
        result = dispatcher.tick_once_for_board(board)
        return result is not None and not result.skipped_locked
    except Exception as exc:
        logger.warning("early board tick unavailable (%s)", type(exc).__name__)
        return False


class DispatchWake:
    """Only send an opaque cursor over the dedicated service connection.

    No turn credentials, shared circuit breaker, model calls or dispatch
    calls on this thread. Stop suppresses callbacks from in-flight waits.
    """

    def __init__(self, client, stop, wake, allowed=lambda: True):
        self.allowed = allowed
        self.url = client.url + "/v1/mind/dispatch-wait"
        self._key = client.api_key
        self.stop = stop
        self.wake = wake
        self.changes = 0
        self.board_ticks = 0
        self.connected = False

    def start(self):
        thread = threading.Thread(target=self.listen, name="colonymind-dispatch-wait", daemon=True)
        thread.start()

    def listen(self):
        delay = 1.0
        cursor = ""
        with httpx.Client(timeout=httpx.Timeout(17, connect=2), trust_env=False,
                          headers={"Authorization": f"Bearer {self._key}"}) as client:
            while not self.stop.is_set():
                if not self.allowed():
                    self.connected = False
                    self.stop.wait(5.0)
                    continue
                try:
                    reply = client.get(self.url, params={"since": cursor})
                    reply.raise_for_status()
                    token = reply.json()["cursor"]
                    if not isinstance(token, str) or len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
                        raise ValueError("invalid dispatch cursor")
                except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
                    self.connected = False
                    self.stop.wait(delay)
                    delay = min(delay * 2, 60.0)
                    continue
                self.connected = True
                delay = 1.0
                if token != cursor and not self.stop.is_set() and self.allowed():
                    # The initial handshake covers work approved before registration.
                    cursor = token
                    self.changes += 1
                    self.wake()
                # Bound bursts and protect the old heartbeat against a misbehaving server.
                self.stop.wait(0.2)
