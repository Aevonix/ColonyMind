"""A deferred goal has one open slot. Its tasks each need their own current decision."""

import pytest

from colonymind.initiatives.store import InitiativeStore
from test_mind_drives_loop import DeliberationRouter, fx, idle, research  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401


async def test_full_deferred_goals_resume_after_reopen(fx):
    budgets = fx.mind.policy.budgets
    topics = ["beekeeping", "archives"]
    assert budgets.open_goals == len(topics)
    fx.router = fx.mind.router = DeliberationRouter({
        t: {**research(t), "steps": ["Find an original source", "Compare dates"]} for t in topics
    })
    for i in range(budgets.tasks_per_hour):
        task, _ = fx.store.create_intention(kind="task", type="research", title="Earlier work", drive="duty",
                                             cls="internal", decision="act", decision_reason="fixture", status="approved",
                                             dedup_key=f"earlier:{i}", created_at=fx.now)
        fx.store.transition(task.id, "approved", action="queued", at=fx.now)
        fx.store.transition(task.id, "done", action="outcome_done", outcome="done", at=fx.now)
    for topic in topics:
        fx.mind.add_interest(topic)
        await idle(fx)
        fx.shift(minutes=1)
    original = fx.mind.goals.open()
    assert len(original) == budgets.open_goals and all(g.decision == "defer" for g in original)
    fx.store.close()
    fx.store = InitiativeStore(state_dir=fx.state)
    fx.restart()
    await idle(fx)
    assert not fx.mind.goals.approved() and not fx.mind.dispatch()
    fx.shift(minutes=65)
    assert not fx.mind.goals.may_adopt()
    assert fx.mind.authority.decide(kind="goal", recipient=None, text="fresh").decision == "defer"
    tick, = await idle(fx)
    assert tick["reconsidered"] == len(original) and not tick["model_calls"]
    assert {g.id for g in fx.mind.goals.approved()} == {g.id for g in original}
    work = fx.mind.dispatch()
    assert len(work) == budgets.concurrent_tasks
    assert {item["parent_goal_id"] for item in work} == {g.id for g in original}
    assert not fx.mind.goals.may_adopt()


def proposed(fx, *, kind="goal", key="one", context=None):
    row, _ = fx.store.create_intention(kind=kind, type=kind, title="Review archive", drive="curiosity",
                                       cls="internal", decision="defer", decision_reason="fixture", status="proposed",
                                       dedup_key=key, context=context or {}, created_at=fx.now)
    return row


async def test_lowered_limit_still_defers(fx):
    a, b = proposed(fx), proposed(fx, key="two")
    fx.mind.policy.budgets.open_goals = 1
    assert await fx.mind._reconsider(fx.now) == 0
    assert not fx.mind.goals.approved()
    fx.store.transition(b.id, "cancelled", action="cancelled", at=fx.now)
    assert await fx.mind._reconsider(fx.now) == 1
    assert [goal.id for goal in fx.mind.goals.approved()] == [a.id]


@pytest.mark.parametrize("kind,field", [("goal", "description"), ("goal", "text"), ("goal", "body"), ("task", "body")])
async def test_changed_denial_applies_to_stored_work(fx, kind, field):
    context = {"text": "earlier", "body": "draft", "description": "goal"} if kind == "goal" else {}
    row = proposed(fx, kind=kind, context={**context, field: "excluded"})
    fx.config.update(deny={"text": [r"^Review archive\nexcluded$"]})
    fx.restart()
    assert await fx.mind._reconsider(fx.now) == 1
    assert fx.store.get(row.id).status == "dropped" and not fx.mind.dispatch()


@pytest.mark.parametrize("change,expected", [("executor", "asked"), ("breaker", "asked"), ("disabled", "dropped")])
async def test_proposal_has_no_authority_of_its_own(fx, monkeypatch, change, expected):
    row = proposed(fx, context={"_deferred_goal": "fabricated"})
    fx.mind.policy.budgets.open_goals = 1
    if change == "executor":
        fx.mind.policy.worker_toolsets = ("terminal",)
    elif change == "breaker":
        monkeypatch.setattr(fx.mind.authority, "breaker_state", lambda *_: {"tripped": True, "failures": 3})
    else:
        fx.mind.authority.set_enabled(False)
    assert await fx.mind._reconsider(fx.now) == 1
    assert fx.store.get(row.id).status == expected
    assert not fx.mind.dispatch()


def test_deferred_slot_is_bound_to_exact_current_row(fx, monkeypatch):
    row = proposed(fx)
    authority = fx.mind.authority
    authority.policy.budgets.open_goals = 1
    args = {"kind": "goal", "type": row.type, "recipient": row.entity_id, "text": authority.deferred_text(row)}
    assert authority.decide(**args).decision == "defer"
    for change in ({"text": "other"}, {"kind": "task"}, {"type": "other"}, {"recipient": "other"}):
        with pytest.raises(ValueError):
            authority.decide(**{**args, **change}, _deferred_goal=row)
    with pytest.raises(ValueError):
        authority.decide(**args, _deferred_goal={"id": row.id})
    with monkeypatch.context() as m:
        m.setattr(fx.store, "intentions", lambda **_: (row,))
        assert authority.decide(**args, _deferred_goal=row).decision == "act"
        assert authority.decide(**args).decision == "defer"
    fx.store.update(row.id, context={"description": "changed"})
    assert authority.decide(**args, _deferred_goal=row).decision == "defer"
    fx.store.transition(row.id, "cancelled", action="cancelled", at=fx.now)
    assert authority.decide(**args, _deferred_goal=row).decision == "defer"
