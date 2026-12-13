"""A restart can expose the project queue before its private sources become readable."""

import sqlite3
from datetime import timedelta

import pytest
import test_project_execution as workflow
from colonymind.initiatives.store import InitiativeStore
from colonymind.secrets.vault import Vault
from test_mind_loop import pinned_clock  # noqa: F401

fx = workflow.fx


def reopen(fx):
    fx.store.close()
    fx.store = InitiativeStore(state_dir=fx.state)
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")


async def interrupt(fx, approved):
    card = await workflow.offer(fx)
    if approved:
        await fx.mind.ideas.tick(fx.now)
    reopen(fx)
    row = fx.store.get(card.id)
    assert row.status == ("approved" if approved else "proposed")
    key = fx.mind.ideas.vault.key_path
    parked = fx.state / "unavailable"
    key.rename(parked)
    try:
        await fx.mind.ideas.tick(fx.now)
        assert not fx.mind.ideas.valid(row) and not fx.mind.ideas.catalog()
        assert not fx.mind.dispatch()
    finally:
        parked.rename(key)
    return row


@pytest.mark.parametrize("approved", [True, False])
async def test_wait_for_the_same_project_without_repeating_approval(fx, approved):
    row = await interrupt(fx, approved)
    assert fx.store.get(row.id).status == row.status
    # An existing approval still occupies its slot. A proposal must still earn one.
    fx.mind.policy.budgets.concurrent_tasks = 1
    reason = fx.mind.authority.budget_check(
        kind="task", recipient=row.entity_id, now=fx.now
    )
    assert bool(reason) is approved
    fx.shift(minutes=12)
    reopen(fx)
    await fx.mind.ideas.tick(fx.now)
    (plan,) = fx.mind.dispatch()
    assert plan["id"] == row.id and fx.store.get(row.id).expires_at == row.expires_at
    assert (
        fx.store.count_transitions("queued", fx.now - timedelta(hours=1), kind="task")
        == 1
    )
    workflow.submit(fx, plan, workflow.PLAN, receipt="plan")
    await fx.mind.ideas.tick(fx.now)
    (step,) = fx.mind.dispatch()
    assert (
        step["type"] == "project_execution"
        and fx.store.get(step["id"]).source_id == row.id
    )


async def test_wait_does_not_reserve_a_new_grant(fx):
    row = await interrupt(fx, False)
    fx.mind.policy.budgets.tasks_per_hour = 0
    await fx.mind.ideas.tick(fx.now)
    assert fx.store.get(row.id).status == "proposed" and not fx.mind.dispatch()
    fx.mind.policy.budgets.tasks_per_hour = 1
    fx.mind.policy.worker_toolsets += ("terminal",)
    await fx.mind.ideas.tick(fx.now)
    assert fx.store.get(row.id).status == "proposed" and not fx.mind.dispatch()


@pytest.mark.parametrize(
    "change", ["withdrawn", "forgotten", "expired", "reassigned", "disabled"]
)
async def test_no_handoff_after_project_changes_during_wait(fx, monkeypatch, change):
    row = await interrupt(fx, True)
    if change == "withdrawn":
        fx.commitments.update(fx.b["id"], status="cancelled")
    elif change == "forgotten":
        assert fx.mind.ideas.vault.forget(row.context["idea"]["private"])
    elif change == "expired":
        fx.now = row.expires_at
    elif change == "reassigned":
        fx.commitments.update(fx.a["id"], metadata={"project_id": "Alder"})
    else:
        monkeypatch.delenv("COLONYMIND_PROJECT_OWNERSHIP")
    assert not fx.mind.dispatch()  # A pull may precede the first maintenance tick.
    await fx.mind.ideas.tick(fx.now)
    assert fx.store.get(row.id).status == "expired" and not fx.mind.dispatch()


async def test_source_database_busy_is_not_a_source_retraction(fx, monkeypatch):
    row = await workflow.offer(fx)
    await fx.mind.ideas.tick(fx.now)

    def busy(_):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as outage:
        outage.setattr(fx.commitments, "get", busy)
        await fx.mind.ideas.tick(fx.now, schedule=False)
        assert not fx.mind.dispatch()
    (work,) = fx.mind.dispatch()
    assert work["id"] == row.id


async def test_an_approved_plan_still_expires_before_the_first_pull_after_restart(fx):
    card = await workflow.offer(fx)
    await fx.mind.ideas.tick(fx.now)
    assert fx.store.get(card.id).status == "approved"
    fx.now = card.expires_at
    reopen(fx)
    assert not fx.mind.dispatch()
