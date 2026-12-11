"""Only overlapping, identical recall submissions in one audience can share provider work."""
import asyncio
from dataclasses import replace

import pytest

from colonymind.memory import recall_stats, turn_budget
from colonymind.memory.rerank_gate import RerankBusy, gate_for, recall_scope, rerank_once
from colonymind.memory.search import CollectedSources, select_memory
from colonymind.memory.selection import RecallSelector
from colonymind.memory.trace import RecallTrace

pytestmark = pytest.mark.asyncio


class Provider:
    def __init__(self):
        self.started = asyncio.Event()
        self.finish = asyncio.Event()
        self.calls = []

    async def rank(self, query, documents, top_k):
        self.calls.append((query, list(documents)))
        self.started.set()
        await self.finish.wait()
        return [{"index": i, "score": (i + 1) / top_k} for i in range(top_k)]

    async def other(self, *args, **kwargs):
        raise AssertionError("distinct method on a busy provider")


def request(fn, query="query", docs=("first", "second"), timeout_s=3, **kwargs):
    return rerank_once(fn, query, list(docs), timeout_s=timeout_s, **kwargs)


async def test_coalesced_results_are_independent_and_never_cached():
    server, joined, calls = Provider(), asyncio.Event(), []
    with recall_scope(CollectedSources(None, "person", "session", 1)):
        def started():
            calls.append("start")

        first = asyncio.create_task(request(server.rank, started=started))
        await asyncio.wait_for(server.started.wait(), 2)
        second = asyncio.create_task(request(server.rank, started=started, joined=joined.set))
        await asyncio.wait_for(joined.wait(), 2)
        server.finish.set()
        (left, late), (right, also_late) = await asyncio.gather(first, second)
        assert not late and not also_late and calls == ["start"]
        assert left == right and len(server.calls) == 1
        left[0]["score"] = 42
        assert right[0]["score"] == 0.5
        await request(server.rank)
        assert len(server.calls) == 2


async def test_mismatches_busy_even_on_the_same_provider():
    server = Provider()
    scope = CollectedSources(None, "person", "session", 1)
    with recall_scope(scope):
        first = asyncio.create_task(request(server.rank))
        await asyncio.wait_for(server.started.wait(), 2)
        for change in ({"contact_id": "other"}, {"session_id": "next"}, {"ledger": object()},
                       {"watermark": 2}, {"group": "chat"}):
            with recall_scope(replace(scope, **change)), pytest.raises(RerankBusy):
                await request(server.rank)
        for kwargs in ({"query": "other"}, {"docs": ["first", "changed"]}, {"docs": ["second", "first"]},
                       {"hold": False}):
            with pytest.raises(RerankBusy):
                await request(server.rank, **kwargs)
        with pytest.raises(RerankBusy):
            await request(server.other)
        with pytest.raises(RerankBusy):
            await asyncio.to_thread(lambda: asyncio.run(request(server.rank)))
        with pytest.raises(TimeoutError):
            await request(server.rank, timeout_s=0)
    with pytest.raises(RerankBusy):
        await request(server.rank)
    server.finish.set()
    await first
    assert len(server.calls) == 1


@pytest.mark.parametrize("change", [{"contact_id": ""}, {"session_id": ""}, {"group": ""}])
async def test_incomplete_scope_never_shares(change):
    server = Provider()
    with recall_scope(replace(CollectedSources(None, "person", "session", 1), **change)):
        first = asyncio.create_task(request(server.rank))
        await asyncio.wait_for(server.started.wait(), 2)
        with pytest.raises(RerankBusy):
            await request(server.rank)
        server.finish.set()
        await first


async def test_separate_timeouts_and_cancellation_leave_a_late_waiter_intact():
    server, window = Provider(), asyncio.Event()

    async def waiting(answer):
        window.set()
        await answer
        return True

    async def expired(answer):
        answer.cancel()
        return False

    with recall_scope(CollectedSources(None, "person", "session", 1)):
        first = asyncio.create_task(request(server.rank))
        await asyncio.wait_for(server.started.wait(), 2)
        second = asyncio.create_task(request(server.rank, timeout_s=.001, late=waiting))
        await asyncio.wait_for(window.wait(), 2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        with pytest.raises(TimeoutError):
            await request(server.rank, timeout_s=.001, late=expired)
        server.finish.set()
        rows, late = await second
        assert late and len(rows) == 2 and len(server.calls) == 1


async def test_abandoned_call_still_holds_the_gate_but_cannot_be_joined():
    server = Provider()
    with recall_scope(CollectedSources(None, "person", "session", 1)):
        with pytest.raises(TimeoutError):
            await request(server.rank, timeout_s=.001)
        with pytest.raises(RerankBusy):
            await request(server.rank)
        server.finish.set()
        await gate_for(server.rank).idle()
        assert len(server.calls) == 1


def release_on_join(server, monkeypatch):
    monkeypatch.setenv("COLONYMIND_RECALL_RERANK", "on")
    monkeypatch.setenv("COLONYMIND_RECALL_RERANK_TIMEOUT_MS", "3000")
    monkeypatch.delenv("COLONYMIND_RECALL_RERANK_MIN_SCORE", raising=False)

    class Stats(recall_stats.RecallStats):
        def joined(self, *, turn):
            super().joined(turn=turn)
            server.finish.set()

    monkeypatch.setattr(recall_stats, "STATS", Stats())


async def test_provider_error_counts_once_per_caller_across_lanes_and_does_not_poison_the_gate(monkeypatch):
    class Failing(Provider):
        async def rank(self, query, documents, top_k):
            rows = await super().rank(query, documents, top_k)
            if len(self.calls) == 1:
                raise RuntimeError("provider unavailable")
            return rows

    server = Failing()
    release_on_join(server, monkeypatch)

    async def recall():
        hits = [{"turn_id": str(i), "role": "user", "content": f"Item number {i}"} for i in range(3)]
        packet = await select_memory(CollectedSources(None, "person", "session", 1, hits=hits),
                                     query="item", selector=RecallSelector(server.rank), limit=1,
                                     timezone_name="UTC")
        return packet.selected

    first = asyncio.create_task(recall())
    await asyncio.wait_for(server.started.wait(), 2)
    with turn_budget.turn(turn_budget.TurnBudget(wait_s=4)):
        await recall()
    await first
    counts = recall_stats.STATS.snapshot()
    assert len(server.calls) == 1
    for name, joined in (("turns", 1), ("searches", 0)):
        assert counts[name]["joined"] == joined
        assert counts[name]["missed_by_reason"] == {"error": 1}
    assert (await recall())[0]["rerank_score"] == 1
    assert len(server.calls) == 2


async def test_canonical_recalls_share_scores_but_keep_their_own_sources_and_traces(monkeypatch):
    server = Provider()
    release_on_join(server, monkeypatch)

    async def recall(source):
        hits = [{"turn_id": f"{source}-{i}", "role": "user", "content": f"Item number {i}"} for i in range(3)]
        trace = RecallTrace()
        packet = await select_memory(CollectedSources(None, "person", "session", 1, hits=hits),
                                     query="item", selector=RecallSelector(server.rank), limit=1,
                                     timezone_name="UTC", trace=trace)
        return packet.selected, trace.report()

    answers = await asyncio.gather(recall("a"), recall("b"))
    assert len(server.calls) == 1
    for prefix, (selected, report) in zip(("a", "b"), answers):
        assert selected[0]["source_turn_id"] == f"{prefix}-2"
        assert report["rerank"]["outcome"] == "scored" and report["rerank"]["submitted"] == 3
        assert selected[0]["rerank_score"] == 1
        # Without a ledger the trace withholds the source IDs, even on a joined request.
        assert len(report["rows"]) == 3 and all(row["exit"] == "erased" for row in report["rows"])
    counts = recall_stats.STATS.snapshot()["searches"]
    assert counts["joined"] == 1 and counts["scored"] == 2 and counts["missed"] == 0
