"""Late corrections are authoritative even across completed follow-up rounds."""
import pytest

from colonymind.initiatives.store import InitiativeStore
from colonymind.mind import goal_continuity
from test_mind_drives_loop import fx, idle  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_mind_research_replication import POLICY, SECOND, first_two, replicate

FRESH = "finding: 1913-05-17\nevidence: Journal 73 | part 82\ngap: none"


def reopen(fx):
    fx.store.close()
    fx.store = InitiativeStore(state_dir=fx.state)
    fx.restart()


async def follow_up(fx, monkeypatch):
    monkeypatch.setenv("COLONYMIND_GOAL_CONTINUITY", "1")
    root, claim = await first_two(fx, monkeypatch)
    prior = await replicate(fx, root)
    fx.mind.outcomes.record(prior, status="done", result={**SECOND, "finding": "1913-05-18"})
    await idle(fx)
    monkeypatch.setenv(POLICY, "1")
    reopen(fx)
    fx.shift(days=8)
    await idle(fx)
    successor, = fx.mind.goals.open()
    assert successor.context[goal_continuity.FIELD]["root"] == root.id
    for i, summary in enumerate(("finding: Matching deed located\nevidence: Card register 43 | Page 1",
                                 "finding: 1913-05-17.\nevidence: Copy 92 | Plate 4\ngap: none")):
        fx.shift(minutes=2)
        tick, = await idle(fx)
        assert not tick["model_calls"]
        step, = fx.mind.dispatch()
        receipt = f"kanban:review-{i}"
        fx.mind.bound(step["id"], receipt)
        assert fx.mind.outcomes.record(step["id"], status="done", summary=summary).outcome == "done"
    verifier = await replicate(fx, successor, receipt="kanban:review-check")
    fx.mind.faculties["outreach"] = True
    return successor, verifier, {"root": root.id, "claim": claim.id, "check": prior}


@pytest.mark.parametrize("target", ["root", "claim", "check"])
async def test_correction_to_ancestor_supersedes_a_completed_review(fx, monkeypatch, target):
    successor, verifier, old = await follow_up(fx, monkeypatch)
    assert fx.mind.outcomes.record(verifier, status="done", summary=FRESH).outcome == "done"
    fx.mind._tend_goals(fx.mind.clock())
    closed = fx.store.get(successor.id)
    assert closed.outcome == "done"
    at_close = closed.result_metadata["research_review"]
    assert at_close["replication"] == "corroborated"
    assert fx.mind.goals.render(closed)["research_review"] == at_close
    assert len(fx.mind._pending_findings(fx.mind.clock())) == 1
    fx.mind.outcomes.rate(old[target], "wrong")
    reopen(fx)
    closed = fx.store.get(successor.id)
    assert not fx.mind._pending_findings(fx.mind.clock())
    assert fx.mind.goals.render(closed)["research_review"]["replication"] == "invalidated"
    assert fx.mind.trials.methods._result(closed) != "checked"
    assert closed.result_metadata["research_review"] == at_close
    fx.mind.outcomes.rate(old[target], "useful")
    fx.shift(days=60)
    assert not goal_continuity.current(fx.store, fx.mind.mind_state, closed, fx.mind.clock())
    assert fx.mind.goals.render(closed)["research_review"] == at_close


async def test_correction_after_successor_dispatch_prevents_worker_credit(fx, monkeypatch):
    successor, verifier, old = await follow_up(fx, monkeypatch)
    fx.mind.outcomes.rate(old["claim"], "wrong")
    reopen(fx)
    row = fx.mind.outcomes.record(verifier, status="done", summary=FRESH)
    assert row.outcome == "failed"
    assert row.result_metadata["research_review"]["assessment"] == "prerequisite_lost"
    assert not row.result_metadata["breaker"]["counted"]
    fx.mind._tend_goals(fx.mind.clock())
    assert fx.store.get(successor.id).outcome == "cancelled"
    assert not fx.mind._pending_findings(fx.mind.clock())
