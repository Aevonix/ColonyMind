"""Intermediate results should never compete with a conclusion for owner attention."""
import pytest

from test_mind_drives_loop import fx, idle  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_mind_research_plan import adopt, finish


def pending(fx, ident):
    metadata = fx.store.get(ident).result_metadata or {}
    return (metadata.get("outreach") or {}).get("state") == "pending"


@pytest.mark.parametrize("source,corrected,eligible", [(True, False, True), (True, True, False), (False, False, False)])
async def test_sequence_shares_at_most_one_supported_conclusion(fx, monkeypatch, source, corrected, eligible):
    monkeypatch.delenv("COLONYMIND_RESEARCH_REQUIRE_EVIDENCE", raising=False)
    goal, first = await adopt(fx)
    fx.mind.faculties["outreach"] = True
    finish(fx, first, "finding: The deed dates to 1913.\nevidence: archive A, item 2")
    assert not pending(fx, first)
    fx.mind.faculties["outreach"] = False
    fx.shift(minutes=2)
    await idle(fx)
    second, = fx.mind.dispatch()
    fx.mind.bound(second["id"], "kanban:s2")
    fx.mind.faculties["outreach"] = True
    summary = "finding: The recorded dates agree."
    if source:
        summary += "\nevidence: town register, page 8"
    fx.mind.outcomes.record(second["id"], status="done", hermes_ref="kanban:s2", summary=summary)
    assert not pending(fx, second["id"])
    if corrected:
        fx.mind.outcomes.rate(first, "wrong")
    fx.mind._tend_goals(fx.mind.clock())
    assert (fx.store.get(goal.id).outcome == "done") == (not corrected)
    assert not pending(fx, first)
    assert pending(fx, second["id"]) is eligible
    if eligible:
        assert [row.id for row in fx.mind._pending_findings(fx.mind.clock())] == [second["id"]]
        fx.mind.outcomes.rate(first, "wrong")
        assert not fx.mind._pending_findings(fx.mind.clock())
        assert not pending(fx, second["id"])
