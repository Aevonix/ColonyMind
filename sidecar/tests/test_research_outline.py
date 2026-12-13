"""Invalid explicit research plans never receive generic goal credit."""
import json
import re

import pytest

from colonymind.mind import research_plan, research_replication as replication
from test_mind_drives_loop import fx, idle, research  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_planning_methods import authorize, pilot  # noqa: F401
from test_research_corrections import reopen

TOPIC = "assembly drawings"
STEPS = ["Locate the workshop drawings", "Identify the frame material"]


def propose(pilot, monkeypatch, *, steps=STEPS, tasks=2, count=2, slots=4, enabled=True):
    monkeypatch.setenv("COLONYMIND_RESEARCH_REPLICATION", "1" if enabled else "0")
    authorize(pilot)
    pilot.mind.policy.budgets.goal_tasks = slots
    proposal = dict(research(TOPIC), kind="goal", steps=steps, goal={
        "description": "Which material is listed for the frame?", "tasks": tasks,
        "success_check": {"kind": "steps_done", "count": count}})
    pilot.router.proposals[TOPIC] = proposal
    pilot.mind.add_interest(TOPIC)
    return proposal


@pytest.mark.parametrize("change", [
    {"steps": ["Repeat", "Repeat "]}, {"steps": ["Locate", "X" * 301]},
    {"steps": ["Find", "Compare", "Summarize"], "tasks": 3, "slots": 2, "count": 3},
    {"steps": ["Locate"]}, {"steps": ["Locate", ""]}, {"tasks": 1},
    {"steps": ["Locate", {"effect": "anything"}]}, {"count": 3}, {"count": True},
])
async def test_explicit_invalid_outline_costs_one_thought_and_no_field_use(pilot, monkeypatch, change):
    propose(pilot, monkeypatch, **change)
    tick, = await idle(pilot)
    assert not tick["formed"] and not pilot.mind.goals.open() and not pilot.mind.dispatch()
    note, = pilot.store.intentions(types=["deliberation"])
    assert note.cost_tokens == 120 and note.outcome == "done"
    state = pilot.mind.trials.methods.feedback()
    assert state["reason"] == "unformed" and state["checked"] == 0
    concern, = pilot.mind.concerns.open()
    assert concern.thoughts_spent == 1 and research_plan.REVISION_NOTE in concern.detail["last_note"]


async def test_repeated_rejections_remain_bounded_after_restart(pilot, monkeypatch):
    propose(pilot, monkeypatch, steps=["Locate", "Locate"])
    await idle(pilot)
    reopen(pilot)
    await idle(pilot, 7)
    concern, = pilot.mind.concerns.open()
    assert concern.exhausted and len(pilot.router.calls) == concern.max_thoughts
    assert len(pilot.store.intentions(types=["deliberation"])) == concern.max_thoughts
    assert pilot.mind.stats()["mind_tokens"] == concern.max_thoughts * 120
    assert not pilot.store.intentions(kind=["task", "goal", "message"])


async def test_new_valid_outline_can_resume_without_credit_for_the_rejected_one(pilot, monkeypatch):
    proposal = propose(pilot, monkeypatch, steps=["Locate", "Locate"])
    await idle(pilot)
    reopen(pilot)
    proposal["steps"] = STEPS
    await idle(pilot)
    goal, = pilot.mind.goals.open()
    assert research_plan.REVISION_NOTE in pilot.router.prompts[-1]
    assert "function_role" not in pilot.router.calls[-1]
    assert goal.context["plan"][-1][replication.ROLE] == replication.CHECK
    assert not goal.context.get("planning_pilot")
    assert pilot.mind.trials.methods.feedback()["phase"] == "retired"


@pytest.mark.parametrize("slots", [2, 3, 6])
async def test_short_count_only_strengthens_valid_steps_within_existing_budget(pilot, monkeypatch, slots):
    propose(pilot, monkeypatch, slots=slots, count=1)
    await idle(pilot)
    goal, = pilot.mind.goals.open()
    plan = goal.context["plan"]
    assert goal.context["tasks"] == len(plan) == min(3, slots)
    assert json.loads(goal.success_check) == {"kind": "steps_done", "count": len(plan)}
    assert plan[-1][replication.ROLE] == (replication.CHECK if slots > 2 else replication.PROVISIONAL)
    assert [item["title"] for item in plan[:2]] == STEPS


@pytest.mark.parametrize("change", [
    {"steps": None}, {"steps": []}, {"steps": ["One run"], "tasks": 1, "count": 1},
    {"steps": ["Locate", "Locate"], "enabled": False},
])
async def test_optional_and_replication_off_goals_retain_existing_behavior(pilot, monkeypatch, change):
    propose(pilot, monkeypatch, **change)
    await idle(pilot)
    goal, = pilot.mind.goals.open()
    assert "plan" not in goal.context
    assert not pilot.store.intentions(types=["deliberation"])


async def test_strengthened_count_cannot_override_a_denied_step(pilot, monkeypatch):
    proposal = propose(pilot, monkeypatch, count=1)
    proposal["body"] = "Inspect the reserved workshop ledger."
    pilot.mind.policy.deny_text = (re.compile("reserved workshop ledger"),)
    await idle(pilot)
    goal, = pilot.mind.goals.open()
    pilot.shift(minutes=2)
    await idle(pilot)
    step, = pilot.store.goal_steps(goal.id)
    assert step.status == "dropped" and not pilot.mind.dispatch()
    await idle(pilot)
    assert not pilot.mind.goals.open() and not pilot.mind._pending_findings(pilot.now)
    assert pilot.mind.trials.methods.feedback()["checked"] == 0
