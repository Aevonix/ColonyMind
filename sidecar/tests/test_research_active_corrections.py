"""Check the current research goal at worker pull and again before settlement."""
import pytest

from test_mind_drives_loop import fx, idle  # noqa: F401
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_mind_research_replication import SECOND, first_two, replicate
from test_research_corrections import reopen


@pytest.mark.parametrize("target,verdict,eligible", [
    ("goal", "wrong", False),
    ("step", "not_useful", False),
    ("goal", "useful", True),
    ("step", "ignored", True),
])
async def test_correction_after_approval_stops_the_worker_pull(fx, monkeypatch, target, verdict, eligible):
    goal, _ = await first_two(fx, monkeypatch)
    fx.shift(minutes=2)
    await idle(fx)
    verifier = fx.store.goal_steps(goal.id)[-1]
    assert verifier.status == "approved"
    fx.mind.rate(goal.id if target == "goal" else verifier.id, verdict)
    reopen(fx)
    assert [t["id"] for t in fx.mind.dispatch()] == ([verifier.id] if eligible else [])
    if not eligible:
        assert fx.store.get(verifier.id).status == "cancelled"
        fx.mind._tend_goals(fx.mind.clock())
        assert not fx.mind.goals.open()


@pytest.mark.parametrize("verdict", ["wrong", "dismissed", "useful"])
async def test_recheck_current_goal_after_last_result_before_closure(fx, monkeypatch, verdict):
    goal, _ = await first_two(fx, monkeypatch)
    verifier = await replicate(fx, goal)
    checked = fx.mind.outcomes.record(verifier, status="done", result=SECOND)
    assert checked.result_metadata["research_review"]["assessment"] == "corroborated"
    fx.mind.rate(goal.id, verdict)
    reopen(fx)
    fx.mind.faculties["outreach"] = True
    fx.mind._tend_goals(fx.mind.clock())
    closed = fx.store.get(goal.id)
    valid = verdict == "useful"
    assert closed.outcome == ("done" if valid else "cancelled")
    assert fx.mind.goals.render(closed)["research_review"]["replication"] == (
        "corroborated" if valid else "invalidated"
    )
    assert bool(fx.mind._pending_findings(fx.mind.clock())) == valid
    hits = fx.ledger.search_sources("two reports agreed", contact_id=OWNER, session_id="elsewhere")
    assert bool(hits) == valid
