"""Preserve private knowledge for internal work without logging an owner interaction."""
# ruff: noqa: F811 -- imported pytest fixtures

import asyncio
from types import SimpleNamespace

from colonymind.memory import turn_budget
from colonymind.plasticity.learners.behaviour import Pin
from lesson_support import vectors_settled
from test_mind_lessons import FIELDS, OWNER, admit, sections
from test_mind_lessons import embedder, served, pinned_clock, source_app  # noqa: F401


async def test_nonowner_prompts_keep_knowledge_but_do_not_earn_owner_verdicts(served, embedder):
    app, fx = served
    first = admit(fx, lineage=())
    pin = admit(fx, lineage=(), fields={**FIELDS, "signature": "topic:style", "title": "Style",
                                       "content": "Prefer concise replies."})
    await vectors_settled(fx.mind.lessons)
    fx.mind.plasticity = SimpleNamespace(enabled=True, find=lambda implementation: None)
    fx.mind.lessons.standing_pins = lambda: [Pin("rule", "style", pin.id, 1, 1, "")]
    query = "Which order code do I use for a chat order?"
    for session, metadata in (("direct", {"owner_private_turn": True}), ("legacy", {}),
                              ("cron", {"run": "cron"}), ("nonowner", {"owner_private_turn": False}),
                              ("mind", {})):
        shown = await sections(app, OWNER, query, session=session, metadata=metadata)
        if turn_budget._PENDING:
            await asyncio.gather(*tuple(turn_budget._PENDING))
        assert shown["colonymind-lessons"]["body"] == first.section()
        if session == "mind":
            assert "colonymind-standing-lessons" not in shown
        else:
            assert shown["colonymind-standing-lessons"]["body"] == pin.standing_section(1)
    assert sorted((r.source_id, r.context["lesson_id"]) for r in fx.store.lesson_rows() if r.type == "lesson_use") == sorted(
        (session, item.id) for session in ("legacy", "direct") for item in (first, pin))
