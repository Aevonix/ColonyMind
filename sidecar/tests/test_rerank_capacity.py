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
