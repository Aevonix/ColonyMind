"""Malformed nightly output must leave the underlying sources pending."""
import pytest

from colonymind.mind.lessons import LESSON_TASK, WATERMARK
from colonymind.pages import night as pages
from colonymind.pages import store
from colonymind.turns import TurnIdempotencyLedger
from test_mind_consolidate import Fixture, OWNER
from test_pages import said, tonight

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("answer", [{}, {"lines": None}, {"lines": {}}, {"lines": ["invalid"]}])
async def test_page_keeps_prior_lines_and_retries_only_when_called_again(tmp_path, answer):
    ledger = TurnIdempotencyLedger(tmp_path / "source.db")
    said(ledger, "first", OWNER, "Keep a running tally.")
    mark, _ = store.begin(ledger)
    assert store.rewrite(ledger, OWNER, ("about",), [{"kind": "about", "text": "Tally", "sources": ["first"]}],
                         mark=mark, at="2000-01-01T00:00:00.000Z") == 1
    said(ledger, "second", OWNER, "Now close the tally.")
    calls = []

    async def call(night, **packet):
        calls.append(packet["task"])
        return answer if len(calls) == 1 else {"lines": []}

    first = tonight()
    assert not await pages.rewrite_page(ledger, OWNER, first, call)
    assert first.errors == [f"{pages.TASK}: malformed batch"] and calls == [pages.TASK]
    assert [row["text"] for row in store.lines(ledger, OWNER)] == ["Tally"]
    assert OWNER in pages.due(ledger)
    assert await pages.rewrite_page(ledger, OWNER, tonight(), call)
    assert not store.lines(ledger, OWNER) and OWNER not in pages.due(ledger)


@pytest.mark.parametrize("answer", [{}, {"ops": []}, {"verdicts": []}, {"ops": [], "verdicts": {}},
                                    {"ops": None, "verdicts": []}, {"ops": [None], "verdicts": []}])
async def test_malformed_lesson_batch_leaves_watermark_until_next_review(tmp_path, monkeypatch, answer):
    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", OWNER)
    fx = Fixture(tmp_path, config={"faculties": {"lessons": True, "consolidation": False}})
    try:
        fx.turn("ask", OWNER, "work", "Please check the count.")
        fx.shift(minutes=1)
        fx.turn("reply", OWNER, "work", "The count looks right.")
        fx.router.answers[LESSON_TASK] = answer
        fx.shift(days=1)
        result = await fx.mind.consolidate()
        assert result["errors"] == [f"{LESSON_TASK}: malformed batch"]
        assert fx.router.tasks() == [LESSON_TASK] and fx.mind.mind_state.get(WATERMARK) is None
        fx.restart()
        fx.shift(days=1)
        fx.router.answers[LESSON_TASK] = {"verdicts": [], "ops": []}
        assert (await fx.mind.consolidate())["errors"] == []
        assert fx.mind.mind_state.get(WATERMARK) and not fx.mind.lessons._packet(fx.now)["owner"]
        assert fx.router.tasks() == [LESSON_TASK, LESSON_TASK]
    finally:
        fx.store.close()
