"""A repeated request in the same owner session can earn a different verdict."""
# ruff: noqa: F811 -- pytest loads the imported fixtures by name

import asyncio

import pytest
from colonymind.api.middleware import ApiKeyMiddleware
from colonymind.api.routers import mind as mind_router
from colonymind.memory import turn_budget
from httpx import ASGITransport, AsyncClient
from lesson_support import vectors_settled
from test_mind_consolidate import Fixture
from test_mind_lessons import (  # noqa: F401
    AUTH,
    FIELDS,
    KEY,
    OWNER,
    admit,
    embedder,
    pinned_clock,
    source_app,
    task,
)
from test_mind_lessons_night import REQUEST, judged, make, night

CONFIG = {"quiet_hours": "", "faculties": {"lessons": True, "learning": True, "skills": True, "consolidation": False}}


async def assemble(app, turn_id, query=REQUEST, session="orders"):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/host/context/assemble", headers=AUTH, json={
            "identity": {"host_id": "fixture"},
            "context": {"contact_id": OWNER, "session_id": session, "turn_id": turn_id},
            "incoming_message": {"role": "user", "content": query}})
    assert response.status_code == 200, response.text
    if turn_budget._PENDING:
        await asyncio.gather(*tuple(turn_budget._PENDING))
    return {s["id"]: s["body"] for s in response.json()["sections"]}["colonymind-lessons"]


@pytest.mark.parametrize("repeat", [True, False])
async def test_independent_corrections_change_the_next_decision(tmp_path, monkeypatch, source_app, embedder, repeat):
    feedback = ["The order code is wrong. Check the digits.", "Still wrong. The final two digits are 07."]

    def reply(prompt):
        return {"ops": [], "verdicts": [judged(prompt, text, text) for text in feedback]}

    fx = make(tmp_path, monkeypatch, reply, config=CONFIG)
    source_app.add_middleware(ApiKeyMiddleware, api_key=KEY)
    mind_router.set_mind(fx.mind)
    try:
        original = admit(fx, lineage=())
        await vectors_settled(fx.mind.lessons)
        for i in range(3):
            task(fx, i, lesson_ids=[original.id], outcome="done", verified="owner", verdict="useful")
        fx.mind.skills.sync(fx.mind.lessons.all(), fx.mind.lessons.tally(), now=fx.now)
        assert list(fx.mind.skills.owned().values()) == [original.id]
        for i, text in enumerate(feedback):
            turn = f"request-{i}"
            query = REQUEST if repeat or not i else REQUEST + " Please retry."
            for _ in range(2):  # reassembling the same turn cannot earn two votes
                assert await assemble(source_app, turn, query) == original.section()
            fx.turn(turn, OWNER, "orders", query, "It is C4411.")
            fx.shift(minutes=1)
            fx.turn(f"verdict-{i}", OWNER, "orders", text)
            fx.shift(minutes=1)
        other = admit(fx, lineage=(), fields={**FIELDS, "signature": "topic:orders",
                                             "content": "Check the final two digits."})
        await vectors_settled(fx.mind.lessons)
        result = await night(fx)
        fx.store.close()
        fx = Fixture(tmp_path, router=fx.router, config=CONFIG, at=fx.now)
        await vectors_settled(fx.mind.lessons)
        _, chosen = await fx.mind.lessons.turn_lesson(REQUEST, session_id="orders", record=False)
        assert not result["errors"]
        assert result["counts"]["lesson_uses_scored"] == 2
        assert fx.mind.lessons.tally()[original.id] == {"wins": 3, "losses": 2, "uses": 5, "applied": 5}
        assert not fx.mind.skills.owned()
        assert chosen == [other.id]
        assert {(r.result_metadata["use"]["served"], r.result_metadata["use"]["turn"])
                for r in fx.store.lesson_rows() if r.type == "lesson_use"} == {
                    ("request-0", "verdict-0"), ("request-1", "verdict-1")}
    finally:
        mind_router.set_mind(None)
        fx.store.close()


@pytest.mark.parametrize("turn,query,expected", [
    ("target", REQUEST, "loss"),  # The earlier occurrence is much nearer to prefetch.
    ("missing", REQUEST, None),  # Another turn with the same text cannot inherit the vote.
    ("target", REQUEST + " Check again.", None),  # Identity alone is insufficient.
    (None, REQUEST, "loss"),  # Legacy callers can still match by text.
])
async def test_credit_needs_the_same_captured_occurrence(tmp_path, monkeypatch, source_app, embedder, turn, query, expected):
    right, wrong = "That earlier order code was right.", "This order code is wrong."

    def reply(prompt):
        return {"ops": [], "verdicts": [judged(prompt, right, right, "right"), judged(prompt, wrong, wrong)]}

    fx = make(tmp_path, monkeypatch, reply)
    source_app.add_middleware(ApiKeyMiddleware, api_key=KEY)
    mind_router.set_mind(fx.mind)
    try:
        item = admit(fx, lineage=())
        await vectors_settled(fx.mind.lessons)
        fx.turn("earlier", OWNER, "orders", REQUEST if turn else "Please confirm the purchase.", "C1107")
        fx.shift(seconds=1)
        fx.turn("praise", OWNER, "orders", right)
        fx.shift(seconds=1)
        assert await assemble(source_app, turn, query) == item.section()
        fx.shift(minutes=1)
        fx.turn("target", OWNER, "orders", REQUEST, "C4411")
        fx.shift(minutes=1)
        fx.turn("correction", OWNER, "orders", wrong)
        assert not (await night(fx))["errors"]
        [entry] = fx.mind.lessons.uses()
        assert entry["result"] == expected
    finally:
        mind_router.set_mind(None)
        fx.store.close()


@pytest.mark.parametrize("late", [True, False])
async def test_retry_crossing_a_host_upgrade_cannot_earn_a_second_vote(tmp_path, monkeypatch, embedder, late):
    from colonymind.mind.lessons import served_key

    praise = "Yes, the order code is correct."

    def reply(prompt):
        return {"ops": [], "verdicts": [judged(prompt, praise, praise, "right")]}

    fx = make(tmp_path, monkeypatch, reply)
    try:
        item = admit(fx, lineage=())
        await vectors_settled(fx.mind.lessons)
        use = {"session_id": "orders", "lesson_ids": [item.id], "served": served_key(REQUEST)}
        fx.mind.lessons.record_use(**use)
        fx.turn("ask", OWNER, "orders", REQUEST, "C1107")
        fx.shift(seconds=10)
        fx.turn("answer", OWNER, "orders", praise)
        if late:
            assert (await night(fx))["counts"]["lesson_uses_scored"] == 1
            fx.restart()
            fx.turn("follow-up", OWNER, "orders", "Thanks.")
        fx.mind.lessons.record_use(**use, turn_id="ask")
        result = await night(fx)
        assert not result["errors"]
        assert result["counts"].get("lesson_uses_scored", 0) == int(not late)
        assert fx.mind.lessons.tally()[item.id]["wins"] == 1
    finally:
        fx.store.close()
