"""A bounded number of active reranks per provider, one by default. Never queue.

A reranker server may not cancel a call its client gave up on: it computes the answer anyway, and the next call
waits behind that unfinished work. The per-turn judge, which runs after recall, then tends to miss its own deadline
whenever recall missed.

Recall and the judge require a free slot. A concurrent recall of identical ranked input in the same audience
can join a matching active recall even at capacity. Unrelated callers skip at capacity (``RerankBusy``).

Recall's call is shielded: it keeps its slot until the server answers, whether or not recall still
waits, bounded by ``COLONYMIND_RERANK_HOLD_LIMIT_MS`` (default 30,000, the remote provider's own HTTP timeout), so
with one slot the judge that follows it in the same turn skips instead of waiting behind it. A caller that stopped waiting may
still use the answer if it arrives in a window the caller names (recall: while the turn's other lanes are still
being assembled, ``turn_budget.late_answer``).

The judge's call is not held (``hold=False``): the judge has no use for a late answer, and the next call is the next
turn's recall, which a held gate would make skip its rerank for as long as the server takes to finish the judge's
call. When the judge stops waiting (its deadline passed, or it was cancelled) its call is cancelled on this side and
its slot is free at once.

A slot remains occupied until the answer, the hold limit or a caller that does not hold giving up,
whichever comes first. The gate knows when an answer arrives, not when a server stops working on a call its client
gave up: once a slot is freed (the call is cancelled on this side), the next call may reach a server still
computing the first.

The gate is process-wide: one per reranker object, shared by every recall and judge call in the process.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
import math
import os
import threading
import weakref
from typing import Any, Awaitable, Callable

HOLD_ENV = "COLONYMIND_RERANK_HOLD_LIMIT_MS"
DEFAULT_HOLD_MS = 30_000
_SCOPE = ContextVar("rerank_recall_scope", default=None)


@contextmanager
def recall_scope(collected):
    """Bind the authenticated audience for selection, after candidate filtering."""
    scope = None
    if collected.contact_id and collected.session_id and collected.group != "":
        scope = (id(collected.ledger), collected.contact_id, collected.session_id, collected.group,
                 collected.watermark)
    token = _SCOPE.set(scope)
    try:
        yield
    finally:
        _SCOPE.reset(token)


def _match_key(fn, query, documents):
    """Use exact strings in submission order, only while callers overlap. Never log this key."""
    scope = _SCOPE.get()
    if scope is None or type(query) is not str or any(type(doc) is not str for doc in documents):
        return None
    # A bound method is a new object at each lookup. Do not merge two methods on one provider.
    return (scope, id(getattr(fn, "__self__", None)), id(getattr(fn, "__func__", fn)),
            query, tuple(documents))


@dataclass(repr=False)
class _Flight:
    task: asyncio.Task
    key: tuple | None
    cost: int = 0
    waiters: int = 1
    shared: bool = False

    def result(self):
        answer = self.task.result()
        # One caller may modify returned rows before another caller resumes.
        return deepcopy(answer) if self.shared else answer


class RerankBusy(RuntimeError):
    """The reranker is still answering an earlier call: skipped, not queued."""


def hold_limit_s() -> float:
    try:
        value = float(os.environ.get(HOLD_ENV, "").strip() or DEFAULT_HOLD_MS)
    except ValueError:
        value = DEFAULT_HOLD_MS
    if not math.isfinite(value) or value <= 0:
        value = DEFAULT_HOLD_MS
    return value / 1000.0


class RerankGate:
    """Share capacity between recall and the judge, retaining each caller's deadline."""

    def __init__(self, capacity: int = 1, cost_budget: int = 0) -> None:
        self.capacity = capacity if type(capacity) is int and capacity > 0 else 1
        self.cost_budget = cost_budget if self.capacity > 1 and type(cost_budget) is int and cost_budget > 0 else 0
        self._flights: dict[asyncio.Task, _Flight] = {}
        self._lock = threading.Lock()

    def _prune(self) -> None:
        # A done callback may still be pending, or its event loop may be gone.
        for task in tuple(self._flights):
            if task.done() or task.get_loop().is_closed():
                del self._flights[task]

    def busy(self) -> bool:
        """True while any task is in flight, including an abandoned recall."""
        with self._lock:
            self._prune()
            return bool(self._flights)

    def start(self, call: Callable[[], Awaitable[Any]]) -> asyncio.Task | None:
        """Start a distinct call if a slot is free."""
        flight, _ = self.acquire(call, None)
        return flight.task if flight else None

    def acquire(self, call, key, *, cost: int = 0) -> tuple[_Flight | None, bool]:
        """Join an exact match first, including when the provider is full."""
        with self._lock:
            self._prune()
            if key is not None:
                loop = asyncio.get_running_loop()
                for current in self._flights.values():
                    if current.waiters and current.task.get_loop() is loop and current.key == key:
                        current.waiters += 1
                        current.shared = True
                        return current, True
            if len(self._flights) >= self.capacity:
                return None, False
            if self.cost_budget:
                # An unpriced or oversized call can still run alone. Duplicates
                # joined above consume no extra server work.
                if type(cost) is not int or cost <= 0:
                    cost = self.cost_budget
                if self._flights and cost + sum(f.cost for f in self._flights.values()) > self.cost_budget:
                    return None, False
            task = asyncio.ensure_future(self._held(call))
            self._flights[task] = flight = _Flight(task, key, cost)
        task.add_done_callback(self._released)
        return flight, False

    def detach(self, flight: _Flight) -> None:
        with self._lock:
            flight.waiters -= 1
            if not flight.waiters:
                # A timed-out recall still holds the server, but is no longer joinable.
                flight.key = None

    @staticmethod
    async def _held(call):
        return await asyncio.wait_for(call(), hold_limit_s())

    def release(self, task: asyncio.Task) -> None:
        """Free the gate from ``task`` at once and cancel it: its caller has no use for the answer."""
        with self._lock:
            self._flights.pop(task, None)
        task.cancel()

    def _released(self, task: asyncio.Task) -> None:
        with self._lock:
            self._flights.pop(task, None)
        if not task.cancelled():
            task.exception()  # retrieved here: its caller may have stopped waiting for it

    async def idle(self) -> None:
        """Wait until no call is in flight (tests; an orderly shutdown)."""
        loop = asyncio.get_running_loop()
        while self.busy():
            with self._lock:
                local = [task for task in self._flights if task.get_loop() is loop]
            if local:
                await asyncio.gather(*(asyncio.shield(task) for task in local), return_exceptions=True)
            else:
                # An asyncio task cannot be awaited by another event loop.
                await asyncio.sleep(.01)


_GATES: "weakref.WeakKeyDictionary[Any, RerankGate]" = weakref.WeakKeyDictionary()
_UNWEAKABLE: dict[int, RerankGate] = {}
_REGISTRY = threading.Lock()


def _owner(rerank_fn):
    owner = getattr(rerank_fn, "__self__", None)
    return owner if owner is not None else rerank_fn


def gate_for(rerank_fn) -> RerankGate:
    """The gate of the reranker behind ``rerank_fn`` (a bound method's object, else the function itself)."""
    owner = _owner(rerank_fn)
    capacity = getattr(owner, "rerank_capacity", 1)
    budget = getattr(owner, "rerank_cost_budget", 0)
    with _REGISTRY:
        try:
            gate = _GATES.get(owner)
            if gate is None:
                gate = _GATES[owner] = RerankGate(capacity, budget)
        except TypeError:  # not weakly referenceable
            gate = _UNWEAKABLE.setdefault(id(owner), RerankGate(capacity, budget))
        return gate


async def rerank_once(rerank_fn, query: str, documents: list, *, timeout_s: float,
                      late: Callable[[asyncio.Future], Awaitable[bool]] | None = None,
                      started: Callable[[], None] | None = None, hold: bool = True,
                      joined: Callable[[], None] | None = None) -> tuple[Any, bool]:
    """``(results, late)``: the reranker's answer within ``timeout_s``, or after it within ``late``'s window.

    Raises ``RerankBusy`` at capacity without a joinable match, and ``TimeoutError`` when the answer
    is not in by then. With ``hold`` (recall) the call is never cancelled by its caller: it holds the gate until the
    server answers or the hold limit passes. Without it (the judge) a call its caller stopped waiting for, past its
    window or cancelled, is cancelled and frees the gate at once. ``started`` is called once the call has started
    (the documents are sent). Concurrent exact duplicates in ``recall_scope`` call ``joined`` instead. Each caller
    retains its own timeout and late-answer window. The judge and unscoped callers never share.
    """
    if timeout_s <= 0:
        raise TimeoutError("no time left for the rerank")
    gate = gate_for(rerank_fn)
    key = _match_key(rerank_fn, query, documents) if hold else None
    # Snapshot the same ordered batch used for matching before the first await.
    batch = list(documents) if key is not None or gate.cost_budget else documents
    cost = 0
    if gate.cost_budget:
        # Estimate outside the lock. Keep only an integer on the gate. A
        # bound cost method in the registry would keep its provider alive.
        estimate = getattr(_owner(rerank_fn), "rerank_cost", None)
        if callable(estimate):
            cost = estimate(query, batch)
    flight, shared = gate.acquire(lambda: rerank_fn(query, batch, top_k=len(batch)), key, cost=cost)
    if flight is None:
        raise RerankBusy("the reranker is still answering an earlier call")
    task = flight.task
    try:
        callback = joined if shared else started
        if callback is not None:
            callback()
        done, _ = await asyncio.wait({task}, timeout=timeout_s)
        if task in done:
            return flight.result(), False
        if late is not None:
            # Even a late-window callback that cancels its argument cannot cancel another caller.
            answer = asyncio.shield(task)
            try:
                if await late(answer):
                    return flight.result(), True
            finally:
                if not answer.done():
                    answer.cancel()
                elif not answer.cancelled():
                    answer.exception()
        raise TimeoutError("the reranker did not answer within %.0f ms" % (timeout_s * 1000))
    finally:
        gate.detach(flight)
        if not hold and not task.done():
            gate.release(task)
