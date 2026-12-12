"""Test owner prefetch ordering, cancellation, and group read scope without timing assumptions."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from colonymind import vector
from colonymind.api import viewer
from colonymind.api.routers import executions, host
from colonymind.api.schemas.host import ContextAssembleRequest
from colonymind.memory import search
from colonymind.turns import executions as work, group_chats


@pytest.fixture
def turn(monkeypatch, tmp_path):
    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", "owner")
    monkeypatch.setenv("COLONYMIND_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("COLONYMIND_CONTEXT_STATUS", "off")
    monkeypatch.setattr(viewer, "authorized_viewer", lambda *args: ("owner", True))
    for name in ("_initiative_store", "_commitment_store", "_contacts_store", "_comms_log",
                 "_preference_learner"):
        monkeypatch.setattr(host, name, None)
    monkeypatch.setattr(host, "_mind", lambda: None)
    monkeypatch.setattr(host, "_memory_context_selector", lambda: None)
    monkeypatch.setattr(vector, "get_store", lambda: None)
    monkeypatch.setattr(vector, "get_pipeline", lambda: None)
    packet = SimpleNamespace(content="evidence", source_refs=[], selected=[])
    monkeypatch.setattr(search, "select_memory", AsyncMock(return_value=packet))

    async def assemble(**metadata):
        body = ContextAssembleRequest(
            identity={"host_id": "fixture"},
            context={"contact_id": "owner", "session_id": "session", "metadata": metadata},
            incoming_message={"role": "user", "content": "What is in progress?"})
        return await host._read_assemble_sections(body, viewer_person_id="owner")

    return assemble


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [True, False])
async def test_collection_overlaps_work_but_selection_waits_for_its_result(turn, monkeypatch, available):
    entered, collected, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def observation(*args, **kwargs):
        entered.set()
        await release.wait()
        if not available:
            raise RuntimeError("reader unavailable")
        return {}

    async def collect(*args, **kwargs):
        collected.set()
        return SimpleNamespace(semantic="ok", curated_recall=None)

    monkeypatch.setattr(executions, "with_queue_work", observation)
    monkeypatch.setattr(work, "has_work_records", lambda view: True)
    monkeypatch.setattr(work, "request_work_context", lambda *args, **kwargs: {"text": "observed"})
    monkeypatch.setattr(search, "collect_sources", collect)
    request = asyncio.create_task(turn(owner_private_turn=True))
    try:
        await asyncio.wait_for(asyncio.gather(entered.wait(), collected.wait()), timeout=3)
        search.select_memory.assert_not_awaited()
    finally:
        release.set()
        sections = await request
    search.select_memory.assert_awaited_once()
    assert search.select_memory.await_args.kwargs["current_work_available"] is available
    expected = ["temporal-context", "colonymind-memory"]
    if available:
        expected.insert(0, "colonymind-executions")
    assert [s.id for s in sections][:len(expected)] == expected
    assert next(s.body for s in sections if s.id == "colonymind-memory") == "evidence"


@pytest.mark.asyncio
async def test_cancel_joins_work_and_recall_even_during_clock_read(turn, monkeypatch):
    started, stopped, all_entered = set(), set(), asyncio.Event()

    def blocking(name):
        async def read(*args, **kwargs):
            started.add(name)
            if len(started) == 3:
                all_entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.add(name)
        return read

    monkeypatch.setattr(executions, "with_queue_work", blocking("work"))
    monkeypatch.setattr(search, "collect_sources", blocking("recall"))
    monkeypatch.setattr(host, "_build_temporal_section", blocking("clock"))
    request = asyncio.create_task(turn(owner_private_turn=True))
    try:
        await asyncio.wait_for(all_entered.wait(), timeout=3)
    finally:
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert started == stopped == {"work", "recall", "clock"}
    search.select_memory.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("room", ["", "fixture:test"])
async def test_group_never_runs_discarded_private_readers(turn, monkeypatch, room):
    monkeypatch.setattr(group_chats, "note", Mock())
    monkeypatch.setattr(executions, "with_queue_work", AsyncMock(return_value={}))
    monkeypatch.setattr(host, "_mind_stances", Mock(return_value="private"))
    monkeypatch.setattr(host, "_owner_continuity", AsyncMock(return_value=(None, None)))
    collected = SimpleNamespace(semantic="ok", curated_recall=None)
    monkeypatch.setattr(search, "collect_sources", AsyncMock(return_value=collected))
    sections = await turn(chat_type="group", chat=room, owner_private_turn=True)
    executions.with_queue_work.assert_not_awaited()
    host._owner_continuity.assert_not_awaited()
    host._mind_stances.assert_not_called()
    assert search.collect_sources.await_args.kwargs["group"] == room
    assert search.select_memory.await_args.kwargs["current_work_available"] is False
    assert [s.id for s in sections] == ["temporal-context", "colonymind-recall-narrowed", "colonymind-memory"]
