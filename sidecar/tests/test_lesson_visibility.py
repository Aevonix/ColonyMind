"""Only a lesson carried by the final context can earn a verdict for that turn."""
# ruff: noqa: F811 -- pytest resolves the imported fixtures by name

import asyncio
from types import SimpleNamespace

from httpx import ASGITransport, AsyncClient
from lesson_support import vectors_settled
from test_mind_lessons import (  # noqa: F401
    AUTH,
    FIELDS,
    KEY,
    OWNER,
    admit,
    embedder,
    pinned_clock,
    served,
    source_app,
)
from test_mind_lessons_night import REQUEST, judged, make, night

from colonymind.api.middleware import ApiKeyMiddleware
from colonymind.api.routers import mind as mind_router
from colonymind.memory import blocks, turn_budget
from colonymind.plasticity.learners.behaviour import Pin


async def assemble(app, session, budget=None):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/host/context/assemble", headers=AUTH, json={
            "identity": {"host_id": "fixture"},
            "context": {"contact_id": OWNER, "session_id": session, "turn_id": f"turn-{session}"},
            "incoming_message": {"role": "user", "content": REQUEST},
            "inline_chars": budget})
    assert response.status_code == 200, response.text
    if turn_budget._PENDING:
        await asyncio.gather(*tuple(turn_budget._PENDING))
    return {s["id"]: s["body"] for s in response.json()["sections"]}


def uses(fx):
    return sorted((r.source_id, r.context["lesson_id"]) for r in fx.store.intentions(kind=["note"], limit=30)
                  if r.type == "lesson_use")


async def test_hidden_ordinary_lesson_cannot_earn_a_verdict(tmp_path, monkeypatch, source_app, embedder):
    feedback = {"short": "That order code was wrong.", "full": "That order code was correct."}

    def answer(prompt):
        return {"verdicts": [judged(prompt, text, text, "right" if s == "full" else "wrong")
                             for s, text in feedback.items()], "ops": []}

    fx = make(tmp_path, monkeypatch, answer)
    source_app.add_middleware(ApiKeyMiddleware, api_key=KEY)
    mind_router.set_mind(fx.mind)
    try:
        lesson = admit(fx, lineage=())
        await vectors_settled(fx.mind.lessons)
        for session, text in feedback.items():
            sections = await assemble(source_app, session, 100 if session == "short" else None)
            if session == "short":
                assert "temporal-context" in sections and "colonymind-lessons" not in sections
            else:
                assert lesson.section() == sections["colonymind-lessons"]
            fx.turn(f"turn-{session}", OWNER, session, REQUEST, "It is C4407.")
            fx.shift(minutes=1)
            fx.turn(f"{session}-verdict", OWNER, session, text)
            fx.shift(minutes=1)
        result = await night(fx)
        assert result["counts"]["lesson_uses_scored"] == 1
        assert uses(fx) == [("full", lesson.id)]
        assert fx.mind.lessons.tally(fx.now)[lesson.id] == {"uses": 1, "wins": 1, "losses": 0, "applied": 1}
    finally:
        mind_router.set_mind(None)
        fx.store.close()


async def test_clipped_lesson_is_not_logged_as_seen(served, embedder, monkeypatch):
    app, fx = served
    lesson = admit(fx, lineage=())
    await vectors_settled(fx.mind.lessons)
    config = blocks.settings()
    monkeypatch.setattr(blocks, "settings", lambda: {**config, "limits": {"colonymind-lessons": 115}})
    sections = await assemble(app, "clipped")
    assert lesson.content not in sections["colonymind-lessons"]
    assert uses(fx) == []


async def test_standing_credit_follows_each_rendered_instruction(served, embedder, monkeypatch):
    app, fx = served
    first = admit(fx, lineage=())
    second = admit(fx, lineage=(), fields={**FIELDS, "signature": "topic:style", "title": "Style",
                                          "content": "Use short sentences. " * 12})
    await vectors_settled(fx.mind.lessons)
    fx.mind.plasticity = SimpleNamespace(enabled=True, find=lambda implementation: None)
    pins = [Pin(f"rule-{i}", "style", item.id, 1, i, "") for i, item in enumerate((first, second), 1)]
    fx.mind.lessons.standing_pins = lambda: pins
    section = "colonymind-standing-lessons"
    assert section not in await assemble(app, "short", 100)
    both = (await assemble(app, "full"))[section]
    assert first.content in both and second.content in both
    config = blocks.settings()
    monkeypatch.setattr(blocks, "settings", lambda: {**config, "limits": {section: 240}})
    partial = (await assemble(app, "partial"))[section]
    assert first.standing_section(1) in partial and second.content not in partial
    assert uses(fx) == sorted([("full", first.id), ("full", second.id), ("partial", first.id)])


def test_visible_writes_follow_producer_success_and_do_not_retain_section_text():
    passage = "A private instruction."
    rows = []
    with turn_budget.turn(turn_budget.TurnBudget.for_host()):
        try:
            with turn_budget.producer_writes():
                turn_budget.defer_visible_write("kept", passage, rows.append, "failed")
                raise RuntimeError("producer failed")
        except RuntimeError:
            pass
        turn_budget.defer_write(rows.append, "plain")
        with turn_budget.producer_writes("other"):
            turn_budget.defer_write(rows.append, "ordinary")
        turn_budget.defer_visible_write("kept", passage, rows.append, "credit")
        turn_budget.defer_visible_write("wrong-section", passage, rows.append, "absent")
        turn_budget.defer_visible_write("kept", "", rows.append, "empty")
        sections = [SimpleNamespace(id="kept", body=passage), SimpleNamespace(id="other", body="other")]
        writes = turn_budget.take_writes(sections)
        assert not turn_budget.take_writes(sections)
    assert [(key, args) for key, _, args, _ in writes] == [
        (None, ("plain",)), ("other", ("ordinary",)), ("kept", ("credit",))]
    assert not rows


async def test_same_turn_retry_after_drop_gets_exactly_one_use(served, embedder):
    app, fx = served
    lesson = admit(fx, lineage=())
    await vectors_settled(fx.mind.lessons)
    key = "colonymind-lessons"
    assert key not in await assemble(app, "retry", 100)
    assert uses(fx) == []
    for _ in range(2):
        assert (await assemble(app, "retry"))[key] == lesson.section()
        assert uses(fx) == [("retry", lesson.id)]
    assert key not in await assemble(app, "retry", 100)
    assert uses(fx) == [("retry", lesson.id)]


def test_two_ordinary_passages_in_one_section_are_checked_independently():
    key = "colonymind-lessons"
    calls = []
    first, second = "[lesson A] Preserve leading zeros.", "[lesson B] Use the postal zone."
    with turn_budget.turn(turn_budget.TurnBudget.for_host()):
        for text in (first, second):
            turn_budget.defer_visible_write(key, text, calls.append, text)
        sections = [SimpleNamespace(id=key, body=first + "\n[lesson B] Use the…")]
        writes = turn_budget.take_writes(sections)
    assert [args for _, _, args, _ in writes] == [(first,)]


async def test_late_condition_reaches_only_a_full_owner_turn(served, embedder):
    app, fx = served
    exception = "For a gift return use the reference on the delivery slip."
    advice = ("Confirm the dispatch location and the channel before adding the digits. " * 4) + exception
    lesson = admit(fx, lineage=(), fields={**FIELDS, "content": advice})
    await vectors_settled(fx.mind.lessons)
    partial = await assemble(app, "small", 420)
    assert exception not in partial.get("colonymind-lessons", "")
    assert uses(fx) == []
    full = (await assemble(app, "ordinary"))["colonymind-lessons"]
    assert full == lesson.section() and advice in full and 420 < len(full) <= 840
    assert full.endswith("the owner's word in this conversation comes first.")
    assert uses(fx) == [("ordinary", lesson.id)]
    assert len(lesson.line()) <= 300
    assert len(lesson.standing_section(2, "example " * 80)) <= 420


def test_recalled_rule_preserves_its_source_and_priority_under_pressure():
    from colonymind.mind.lessons import Lesson

    lesson = Lesson("L-aabbccddee", "topic:codes", "strategy", "Label", "w" * 200, "x" * 400,
                    verified="owner")
    assert lesson.content in lesson.section() and len(lesson.section()) <= 840
    lesson.correction = "retrieval"
    lesson.retrieval_source = "order archive " + "z" * 90
    text = lesson.section()
    assert len(text) <= 840 and lesson.retrieval_source in text and "…" in text
    assert text.endswith("the owner's word in this conversation comes first.")
