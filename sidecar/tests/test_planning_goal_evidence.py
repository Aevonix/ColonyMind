"""A first-pass research goal owns one pilot use even when its steps need fresh planning."""
import pytest

from colonymind.mind import deliberate, strategy
from test_mind_drives_loop import fx, goal, idle  # noqa: F401
from test_mind_loop import pinned_clock, strict_verification  # noqa: F401
from test_planning_methods import KEYS, authorize, finish, pilot  # noqa: F401


@pytest.mark.parametrize(("strict_verification", "receipt"), [(False, False), (True, False), (True, True)],
                         indirect=["strict_verification"], ids=["legacy", "strict", "strict-receipt"])
@pytest.mark.parametrize("mode", ["checked", "missing", "ordinary"])
async def test_open_goal_reports_evidence_without_reusing_the_method(strict_verification, pilot, mode, receipt):
    trial = mode != "ordinary"
    if trial:
        authorize(pilot)
    topic = "municipal bridge records"
    pilot.router.proposals[topic] = goal(topic, check={"kind": "steps_done", "count": 2})
    pilot.mind.add_interest(topic)
    await idle(pilot)
    assert (strategy.render(KEYS) in pilot.router.system[0]) == trial
    parent = pilot.mind.goals.open()[0]
    if trial:
        assert parent.context["planning_pilot"] == pilot.mind.trials.methods.review()["pilot"]
    else:
        assert "planning_pilot" not in parent.context

    for i, summary in enumerate(("finding: approved in May\nevidence: council minutes 28",
                                 "finding: opened in July\nevidence: works register 17")):
        pilot.shift(minutes=2)
        pilot.restart()
        await idle(pilot)
        task, = pilot.mind.dispatch()
        methods = pilot.mind.trials.methods
        assert task["parent_goal_id"] == parent.id
        assert pilot.router.system[-1] == deliberate.SYSTEM
        assert "planning_pilot" not in pilot.store.get(task["id"]).context
        assert strategy.render(KEYS) not in task["body"]
        assert ("separate finding: and evidence:" in task["body"]) == trial
        if trial:
            assert methods.review()["rows"] == [parent.id]
            assert methods.review()["checked"] == 0 and not methods.reserve()
        pilot.mind.bound(task["id"], "kanban:" + task["id"])
        if i == 1 and mode == "missing":
            summary = "finding: opened in July according to works register 17"
        if receipt:
            start = pilot.now.replace(microsecond=0)
            pilot.shift(seconds=4)
            run = {"id": i + 1, "outcome": "completed", "status": "done",
                   "started_at": start.isoformat(), "ended_at": pilot.now.replace(microsecond=0).isoformat()}
            result = pilot.mind.outcomes.record(task["id"], status="done", hermes_ref="kanban:" + task["id"],
                                                summary=summary, run=run)
        else:
            result = finish(pilot, task, summary)
        assert result.verified == "check"
        if strict_verification:
            assert result.result_metadata["objective"]["assessment"] == "reported"
            assert len(pilot.mind.goals.steps_done(parent)) == (i + 1 if receipt else 0)

    await idle(pilot)
    if strict_verification and not receipt:
        assert pilot.store.get(parent.id).status == "expired"
        if trial:
            state = methods.review()
            assert state["phase"] == "retired" and state["checked"] == 0
            assert state["reason"] == "failed_or_unverified"
        else:
            assert not methods.review()
        return
    assert pilot.store.get(parent.id).status == "done"
    if mode == "checked":
        assert methods.review()["checked"] == 1
        assert methods.review()["phase"] == "canary"
        pilot.mind.outcomes.rate(task["id"], "wrong")
        assert methods.review()["reason"] == "corrected_step"
    elif mode == "missing":
        assert methods.review()["reason"] == "missing_evidence"
    else:
        assert not methods.review()
