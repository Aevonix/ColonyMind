"""Bounded admission and audience isolation with a parallel remote reranker."""
import asyncio

import pytest

from colonymind.memory.rerank_gate import RerankBusy, gate_for, recall_scope, rerank_once
from colonymind.memory.search import CollectedSources
from colonymind.vector.reranker import OpenAIAPIRerankerProvider, CPURerankerProvider


@pytest.mark.parametrize("configured,expected", [(None, 1), ("", 1), ("x", 1), ("0", 1), ("-1", 1), ("4", 4)])
def test_only_remote_provider_uses_configured_capacity(monkeypatch, configured, expected):
    name = "COLONYMIND_REMOTE_RERANK_CONCURRENCY"
    if configured is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, configured)
    remote = OpenAIAPIRerankerProvider("fixture")
    local = CPURerankerProvider("fixture")
    assert gate_for(remote.rerank).capacity == expected
    assert gate_for(local.rerank).capacity == 1


class Parallel:
    rerank_capacity = 2

    def __init__(self):
        self.called = asyncio.Queue()
        self.release = asyncio.Event()

    async def rank(self, query, documents, top_k):
        token = object()
        await self.called.put(token)
        await self.release.wait()
        return [{"index": 0, "score": 1.0}]


async def submit(server, session, **kwargs):
    with recall_scope(CollectedSources(None, "person", session, 1)):
        return await rerank_once(server.rank, "query", ["doc"], timeout_s=3, **kwargs)


@pytest.mark.asyncio
async def test_two_sessions_are_independent_and_only_exact_matches_join_at_capacity():
    server = Parallel()
    joined = asyncio.Event()
    first = asyncio.create_task(submit(server, "one"))
    second = asyncio.create_task(submit(server, "two"))
    await asyncio.wait_for(server.called.get(), 2)
    await asyncio.wait_for(server.called.get(), 2)
    duplicate = asyncio.create_task(submit(server, "two", joined=joined.set))
    try:
        await asyncio.wait_for(joined.wait(), 2)
        with pytest.raises(RerankBusy):
            await submit(server, "three")
        assert server.called.empty()
    finally:
        server.release.set()
        left, right, copy = await asyncio.gather(first, second, duplicate)
    assert left == right == copy and right[0] is not copy[0]
    assert not gate_for(server.rank).busy()


@pytest.mark.asyncio
async def test_cancelled_judge_frees_only_its_slot_and_abandoned_recall_stays_held():
    server = Parallel()
    recall = asyncio.create_task(submit(server, "first"))
    judge = asyncio.create_task(submit(server, "second", hold=False))
    await asyncio.wait_for(server.called.get(), 2)
    await asyncio.wait_for(server.called.get(), 2)
    recall.cancel()
    judge.cancel()
    await asyncio.gather(recall, judge, return_exceptions=True)
    gate = gate_for(server.rank)
    assert gate.busy()
    # The abandoned exact match can no longer be joined. Its replacement
    # must start a fresh request using the judge's old slot.
    replacement = asyncio.create_task(submit(server, "first"))
    try:
        await asyncio.wait_for(server.called.get(), 2)
        with pytest.raises(RerankBusy):
            await submit(server, "third")
        assert server.called.empty()
    finally:
        server.release.set()
        await replacement
        await gate.idle()
    assert not gate.busy()


def remote_provider(monkeypatch, slots="3", budget="24"):
    monkeypatch.setenv("COLONYMIND_REMOTE_RERANK_CONCURRENCY", slots)
    name = "COLONYMIND_REMOTE_RERANK_INPUT_BUDGET_BYTES"
    if budget is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, budget)
    return OpenAIAPIRerankerProvider("fixture")


@pytest.mark.parametrize("budget", ["", "0", "-5", "bad"])
def test_invalid_explicit_cost_budget_defaults_to_one_slot(monkeypatch, budget):
    provider = remote_provider(monkeypatch, budget=budget)
    assert gate_for(provider.rerank).capacity == 1


@pytest.mark.parametrize("style", ["", "qwen3"])
def test_remote_cost_prices_formatted_query_per_document_and_utf8(monkeypatch, style):
    from colonymind.vector.reranker import format_qwen3_rerank

    provider = remote_provider(monkeypatch)
    provider.configure("unused", "", style)
    query, documents = "é", ["α", "🐈", "a"]
    wire, rows = format_qwen3_rerank(query, documents) if style else (query, documents)
    expected = sum(len((wire + doc).encode("utf-8")) for doc in rows)
    assert provider.rerank_cost(query, documents) == expected
    assert gate_for(CPURerankerProvider("fixture").rerank).cost_budget == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("slots,budget", [("1", "24"), ("3", None)])
async def test_serial_and_unpriced_paths_bypass_estimation(monkeypatch, slots, budget):
    provider = remote_provider(monkeypatch, slots=slots, budget=budget)
    provider.rerank_cost = lambda *_: pytest.fail("unnecessary cost estimation")
    for hold in (False, True):
        assert await rerank_once(provider.rerank, "query", [], timeout_s=1, hold=hold) == ([], False)


class Measured(Parallel):
    rerank_capacity = 3
    rerank_cost_budget = 24

    @staticmethod
    def rerank_cost(query, documents):
        return sum(len(query) + len(doc) for doc in documents)


@pytest.mark.asyncio
async def test_total_cost_includes_judge_and_releases_only_its_share():
    server = Measured()
    # A normal submission costs eight. A judge with two pairs fits exactly.
    recall = asyncio.create_task(submit(server, "one"))
    await asyncio.wait_for(server.called.get(), 2)
    judge = asyncio.create_task(rerank_once(server.rank, "query", ["doc", "doc"], timeout_s=3, hold=False))
    try:
        await asyncio.wait_for(server.called.get(), 2)
        with pytest.raises(RerankBusy):
            await submit(server, "two")
        judge.cancel()
        await asyncio.gather(judge, return_exceptions=True)
        with pytest.raises(RerankBusy):
            await rerank_once(server.rank, "query", ["doc", "longer"], timeout_s=3, hold=False)
        assert server.called.empty()
        replacement = asyncio.create_task(submit(server, "two"))
        await asyncio.wait_for(server.called.get(), 2)
    finally:
        server.release.set()
        await asyncio.gather(recall, judge, return_exceptions=True)
    await replacement
    assert not gate_for(server.rank).busy()


@pytest.mark.asyncio
async def test_oversized_call_runs_alone_and_joins_even_when_over_budget():
    server = Measured()
    server.rerank_cost_budget = 7
    joined = asyncio.Event()
    recall = asyncio.create_task(submit(server, "one"))
    await asyncio.wait_for(server.called.get(), 2)
    duplicate = asyncio.create_task(submit(server, "one", joined=joined.set))
    try:
        await asyncio.wait_for(joined.wait(), 2)
        with pytest.raises(RerankBusy):
            await rerank_once(server.rank, "q", ["x"], timeout_s=3, hold=False)
        with pytest.raises(RerankBusy):
            await submit(server, "two")
        assert server.called.empty()
        recall.cancel()
        duplicate.cancel()
        await asyncio.gather(recall, duplicate, return_exceptions=True)
        with pytest.raises(RerankBusy):
            await submit(server, "one")
    finally:
        server.release.set()
        await gate_for(server.rank).idle()
    # A judge-only provider can run the same input alone once the gate clears.
    await submit(server, "one", hold=False)


@pytest.mark.asyncio
async def test_unpriced_call_with_configured_budget_runs_exclusively():
    server = Measured()
    server.rerank_cost = None
    first = asyncio.create_task(submit(server, "one"))
    try:
        await asyncio.wait_for(server.called.get(), 2)
        with pytest.raises(RerankBusy):
            await submit(server, "two")
    finally:
        server.release.set()
        await first
