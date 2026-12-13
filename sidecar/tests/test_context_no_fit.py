"""Skip a context judgment only when no ordering can change what fits."""

import pytest

from colonymind.api.schemas.host import ContextSection
from colonymind.memory import compass
from test_context_compass import NOW, heavy_turn, keyword_judge, settings


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [0, 1, 40])
async def test_no_optional_item_fits_preserves_pins_memory_and_citations(extra):
    sections = heavy_turn()
    judge = keyword_judge("notary")
    _, size = await compass.select_context(sections, "", None, settings=settings(), now=NOW)
    selected, report = await compass.select_context(
        sections, "notary", judge, settings=settings(), now=NOW, inline_chars=size["kept_whole"] + extra)
    assert selected == [sections[0], sections[2], sections[3]]
    assert selected[1] is sections[2] and selected[1].citations
    assert report["judged"] == report["chars_after"] == 0
    assert report["unjudged"] == report["candidates"] > 0
    assert report["reason"] == "no_item_fits"
    assert judge.calls == []


@pytest.mark.asyncio
async def test_exact_fit_still_judges_and_can_abstain_with_shared_framing():
    pinned = "- [OVERDUE] id=old; issue invoice (due: 2026-09-19T01:00:00+00:00)"
    optional = "- [pending] id=new; attend the notary (due: 2026-10-21T01:00:00+00:00)"
    obligations = ContextSection(id="colonymind-commitments", title="Commitments", priority=1,
                                  body="Due dates:\n" + pinned + "\n" + optional)
    others = ContextSection(id="other", title="Another lane", priority=10, body="- " + "x" * 300)
    sections = [others, obligations]
    _, size = await compass.select_context(sections, "", None, settings=settings(), now=NOW)
    assert size["candidates"] == 2
    for word, should_keep in [("notary", True), ("irrelevant", False)]:
        judge = keyword_judge(word)
        selected, report = await compass.select_context(
            sections, "notary", judge, settings=settings(), now=NOW,
            inline_chars=size["kept_whole"] + len(optional) + 1)
        assert len(judge.calls) == 1 and report["judged"] == 2
        assert len(selected) == 1 and pinned in selected[0].body
        assert (optional in selected[0].body) == should_keep


@pytest.mark.asyncio
@pytest.mark.parametrize("room", [None, 10_000])
async def test_tiny_selection_budget_alone_does_not_change_fallback(room):
    sections = heavy_turn()
    calls = []

    async def down(query, documents, top_k):
        calls.append(top_k)
        raise ConnectionError

    selected, report = await compass.select_context(
        sections, "notary", down, settings=settings(budget=0), now=NOW, inline_chars=room)
    assert len(calls) == 1 and report["status"] == "fallback"
    assert "colonymind-executions" in {section.id for section in selected}


def test_judge_counters_distinguish_deterministic_selection():
    from colonymind.memory.recall_stats import RecallStats

    stats = RecallStats()
    stats.judged({"status": "selected", "reason": "no_item_fits"})
    stats.judged({"status": "selected", "judged": 3})
    stats.judged({"status": "fallback", "reason": "busy"})
    judge = stats.snapshot()["judge"]
    assert judge["selected"] == judge["no_item_fits"] == 1
    assert judge["fallback_by_reason"] == {"busy": 1}
    stats.reset()
    assert stats.snapshot()["judge"]["no_item_fits"] == 0
