"""Exercise adoption, real persisted task formation and the worker pull boundary."""
from datetime import timedelta
from types import SimpleNamespace

import pytest

from colonymind.mind import agenda, deliberate, research_plan
from colonymind.mind.drives import research_candidate
from test_mind_drives_loop import DeliberationRouter, fx, idle, research  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401

TOPIC = "local history"
PROPOSAL = {**research(TOPIC, body="Check the original deed and record its date."),
            "steps": ["Check deed", "Compare dates with the town history"]}


async def adopt(fx):
    router = DeliberationRouter({TOPIC: PROPOSAL})
    fx.router = fx.mind.router = router
    fx.mind.add_interest(TOPIC)
    summary, = await idle(fx)
    goal = fx.store.get(summary["formed"][0]["id"])
    assert goal.kind == "goal" and goal.cost_tokens == 120
    assert len(goal.context["plan"]) == 2
    fx.shift(minutes=1)
    tick, = await idle(fx)
    assert tick["model_calls"] == 0
    first, = fx.mind.dispatch()
    assert "original deed" in first["body"] and first["parent_goal_id"] == goal.id
    assert not (await idle(fx))[0]["formed"]
    fx.mind.bound(first["id"], "kanban:s1")
    return goal, first["id"]


def finish(fx, step, summary="finding: Deed A dates to 1913."):
    return fx.mind.outcomes.record(step, status="done", hermes_ref="kanban:s1", summary=summary)


async def test_steps_resume_after_restart_with_source_and_no_replanning(fx, monkeypatch):
    monkeypatch.setenv("COLONYMIND_RESEARCH_ROLE", "planning")
    goal, first = await adopt(fx)
    assert fx.router.calls[0]["function_role"] == "planning"
    assert research_plan.SEQUENCE_GUIDANCE in fx.router.prompts[0]
    assert finish(fx, first).verified == "check"
    fx.restart()
    fx.shift(minutes=5)
    await idle(fx)
    second, = fx.mind.dispatch()
    assert "Compare dates" in second["body"]
    assert "Deed A dates to 1913." in second["body"].split("quoted context")[-1]
    assert first in second["body"]
    fx.mind.bound(second["id"], "kanban:s2")
    fx.mind.outcomes.record(second["id"], status="done", hermes_ref="kanban:s2",
                            summary="finding: Volume 4 agrees with the deed.")
    await idle(fx)
    assert fx.store.get(goal.id).outcome == "done"
    assert len(fx.router.calls) == 1 and not fx.mind.dispatch()


@pytest.mark.parametrize("change", ["correction", "deadline"])
async def test_recheck_approved_work_before_worker_pull(fx, change):
    goal, first = await adopt(fx)
    finish(fx, first)
    fx.shift(minutes=2)
    await idle(fx)
    _, second = fx.store.goal_steps(goal.id)
    assert second.status == "approved"
    if change == "correction":
        fx.mind.outcomes.rate(first, "wrong")
    else:
        fx.shift(days=30)
    assert not fx.mind.dispatch()
    assert fx.store.get(second.id).status == "cancelled"
    await idle(fx)
    assert fx.store.get(goal.id).outcome == "expired"


@pytest.mark.parametrize("legacy", [False, True])
async def test_settled_interest_retires_its_goal_and_waiting_step_after_restart(fx, legacy):
    goal, first = await adopt(fx)
    assert goal.dedup_base == "research:local-history"
    finish(fx, first)
    fx.shift(minutes=2)
    await idle(fx)
    _, second = fx.store.goal_steps(goal.id)
    assert second.status == "approved"
    if legacy:
        fx.store.update(goal.id, dedup_base=None)
        assert fx.store.get(goal.id).dedup_base is None
    fx.restart()
    fx.mind.settle_interest("other topic", cause="turn:other")
    assert fx.store.get(goal.id).status == "approved"
    fx.mind.settle_interest(TOPIC, cause="turn:answered")
    assert fx.store.get(goal.id).status == fx.store.get(second.id).status == "cancelled"
    assert fx.store.get(first).status == "done"
    assert not fx.mind.dispatch()
    assert not (await idle(fx))[0]["formed"]


async def test_missing_result_prevents_dependent_work(fx):
    goal, first = await adopt(fx)
    assert finish(fx, first, "No finding: source inaccessible").outcome == "failed"
    await idle(fx)
    assert fx.store.get(goal.id).outcome == "expired"
    assert len(fx.store.goal_steps(goal.id)) == len(fx.router.calls) == 1


@pytest.mark.parametrize("text", ["finding:  \nblocked: no record", "No finding: source unavailable",
                                  "finding: <what you found or made>", '{"finding":null}', '{"finding":""}',
                                  "finding: none.", "finding: **", "finding: n/a"])
def test_placeholders_are_not_prerequisites(text):
    row = SimpleNamespace(status="done", outcome="done", verified="check", verdict=None,
                          result_metadata={}, result=text)
    assert research_plan.finding(row) == ""


def test_role_and_outline_are_scoped(monkeypatch):
    candidate = SimpleNamespace(type="research", drive="curiosity", parent_goal_id=None)
    monkeypatch.delenv("COLONYMIND_RESEARCH_ROLE", raising=False)
    assert deliberate.request_context(candidate) == {"task": deliberate.TASK}
    monkeypatch.setenv("COLONYMIND_RESEARCH_ROLE", "planning")
    assert "function_role" not in deliberate.request_context(candidate, failing=object())
    assert "function_role" not in deliberate.request_context(candidate, recurring=True)
    assert "function_role" not in deliberate.request_context(candidate, retry=True)
    check = {"kind": "steps_done", "count": 2}
    for steps in (["One", "One "], ["One", {"kind": "effect"}], ["One"], ["One", "Two", "Three"]):
        assert not research_plan.from_proposal(candidate, dict(PROPOSAL, steps=steps), 2, check)
    assert not research_plan.from_proposal(candidate, PROPOSAL, 3, dict(check, count=3))
    candidate.parent_goal_id = "parent"
    assert "function_role" not in deliberate.request_context(candidate)
    assert not research_plan.from_proposal(candidate, PROPOSAL, 2, check)


async def test_look_past_deferred_concerns_without_an_extra_call(fx, monkeypatch):
    fx.mind.router = DeliberationRouter()
    reads = []

    async def no_lessons(candidate):
        reads.append(candidate.title)
        return [], []

    monkeypatch.setattr(fx.mind, "_lessons_for", no_lessons)
    for index in range(8):
        candidate = research_candidate(topic=f"Topic {index}", why="a test", sources=[],
                                       salience=1 - index * .01, now=fx.now)
        if index >= 5:
            candidate.open_ended = False
            candidate.text = "Read the original source."
        fx.mind.concerns.bump(drive="curiosity", kind="interest", summary=candidate.title,
                              salience=candidate.salience, dedup_key=candidate.dedup_key,
                              detail=candidate.as_detail())
    formed, below = await fx.mind._act(fx.now)
    assert len(formed) == len(reads) == 3 and below == 0
    assert len(fx.mind.router.calls) == 1
    assert [fx.store.get(row["id"]).source_id for row in formed] == ["topic-0", "topic-5", "topic-6"]


def test_no_double_interrupt_or_template_when_tokens_spent():
    outreach = SimpleNamespace(type="outreach_loop", open_ended=False)
    needs_call = SimpleNamespace(type="research", open_ended=True)
    ready = SimpleNamespace(type="goal_step", open_ended=False)
    d = SimpleNamespace(available=True, may_call=lambda: False)
    chosen, _ = agenda.ready([(outreach, 1), (outreach, .99), (needs_call, .9), (ready, .8)],
                             owed=0, limit=3, deliberation=d)
    assert chosen == [(outreach, 1), (ready, .8)]


def test_goal_steps_survive_unrelated_traffic(fx):
    args = dict(kind="task", type="goal_step", title="step", drive="curiosity", cls="internal",
                decision="act", decision_reason="test", status="approved", dedup_key=None,
                parent_goal_id="goal", cost_tokens=24, lesson_ids=["one"])
    row, _ = fx.store.create_intention(**args, created_at=fx.now)
    assert row.parent_goal_id == "goal" and row.cost_tokens == 24 and row.lesson_ids == '["one"]'
    later = dict(args, parent_goal_id="other", created_at=fx.now + timedelta(minutes=2))
    for _ in range(501):
        fx.store.create_intention(**later)
    assert [step.id for step in fx.store.goal_steps("goal")] == [row.id]
