"""Use the persisted research requirement for trial credit and replay corrections after restart."""
import pytest

from test_mind_drives_loop import fx, idle, research  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_planning_methods import authorize, finish, pilot, submit  # noqa: F401
from test_research_corrections import reopen


@pytest.mark.parametrize("policy,slots", [(True, 2), (True, 3), (False, 2)])
async def test_pilot_needs_a_current_conclusion_under_the_adopted_policy(pilot, monkeypatch, policy, slots):
    authorize(pilot)
    finish(pilot, await submit(pilot, "harbour opening"))
    assert pilot.mind.trials.methods.review()["checked"] == 1
    pilot.shift(hours=16)
    flag = "COLONYMIND_RESEARCH_REPLICATION"
    monkeypatch.setenv(flag, "1" if policy else "0")
    pilot.mind.policy.budgets.goal_tasks = slots
    topic = "landing register"
    pilot.router.proposals[topic] = dict(research(topic), steps=["Find the register", "Read the date"],
                                         goal={"description": "What day did the ship arrive?", "tasks": 2})
    pilot.mind.add_interest(topic)
    await idle(pilot)
    goal, = pilot.mind.goals.open()
    monkeypatch.setenv(flag, "0" if policy else "1")
    reports = ["finding: arrival entry located\nevidence: Annual index | entry 14",
               "finding: 1901-06-12\nevidence: Ledger 5 | page 23",
               "finding: 1901-06-12\nevidence: Pier log | page 91"]
    for report in reports[:slots]:
        reopen(pilot)
        pilot.shift(minutes=2)
        await idle(pilot)
        task, = pilot.mind.dispatch()
        assert task["parent_goal_id"] == goal.id
        pilot.mind.bound(task["id"], "kanban:" + task["id"])
        assert finish(pilot, task, report).outcome == "done"
    await idle(pilot)
    reopen(pilot)
    closed = pilot.store.get(goal.id)
    assert closed.outcome == "done"
    methods = pilot.mind.trials.methods
    review = closed.result_metadata["research_review"]
    if policy and slots == 2:
        assert review["replication"] == "provisional"
        assert methods.feedback()["reason"] == "unverified_sequence"
        assert methods.feedback()["checked"] == 1
        assert not methods.reserve()
    else:
        assert review.get("replication") == ("corroborated" if policy else None)
        assert methods.feedback()["phase"] == "active"
        assert methods.feedback()["checked"] == 2
        pilot.mind.rate(task["id"], "wrong")
        reopen(pilot)
        feedback = pilot.mind.trials.methods.feedback()
        assert feedback["phase"] == "retired" and feedback["reason"] == "corrected_step"
        assert feedback["checked"] == 1
        assert pilot.store.get(goal.id).result_metadata["research_review"] == review


async def test_correcting_an_earlier_use_preserves_the_other_checked_outcome(pilot):
    methods = authorize(pilot)
    first = await submit(pilot, "harbour opening")
    finish(pilot, first)
    pilot.shift(hours=16)
    finish(pilot, await submit(pilot, "concert date"), "finding: 1911\nevidence: season schedule 9")
    assert methods.review()["phase"] == "active"
    pilot.mind.rate(first["id"], "wrong")
    reopen(pilot)
    state = pilot.mind.trials.methods.review()
    assert state["phase"] == "retired"
    assert state["checked"] == 1 and len(state["rows"]) == 2
