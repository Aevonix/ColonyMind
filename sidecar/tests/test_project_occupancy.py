"""A blocked board task can outlive its plan and the owner's original commitments."""
from datetime import timedelta

import pytest

from colonymind.mind import project_execution as execution
from colonymind.secrets.vault import Vault
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, fx, submit, work  # noqa: F401

NEW = ("Review Orchid invoice discounts", "Compare Orchid invoice credits")
PLAN = ("result: Check the discounts (S1) against the credits (S2) for the new invoice.\n"
        "next_private: checklist S1")


async def blocked(fx, monkeypatch, *, report=True):
    monkeypatch.setenv("COLONYMIND_PROJECT_SEQUENCE", "1")
    plan, task = await work(fx)
    worker = fx.mind.bound(task["id"], "first-work")
    if report:
        worker = fx.mind.outcomes.record(worker.id, status="blocked", hermes_ref="first-work",
                                         summary="Waiting for a missing entry.", final=True)
    assert worker.status == "dispatched" and worker.expires_at == plan.expires_at
    return plan, worker


async def later_plan(fx):
    fx.shift(days=7, minutes=1)
    for n, text in enumerate(NEW, 8):
        fx.commitments.create(OWNER, text, due_at=(fx.now + timedelta(days=n)).isoformat())
    fx.shift(minutes=2)
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    await fx.mind.ideas.tick(fx.now)
    await fx.mind.ideas.job
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert task["type"] == "grounded_offer" and all(text in task["body"] for text in NEW)
    plan = submit(fx, task, PLAN, receipt="second-plan")
    assert execution._request(plan, fx.now)
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    return plan


async def test_new_assignment_after_all_old_work_closed(fx, monkeypatch):
    _, worker = await blocked(fx, monkeypatch)
    fx.commitments.update(fx.a["id"], status="fulfilled")
    fx.commitments.update(fx.b["id"], status="cancelled")
    plan = await later_plan(fx)
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert fx.store.get(task["id"]).source_id == plan.id
    assert "invoice registration" not in task["body"]
    report = ("result: Discount reconciliation\nstep: Match each discount to the corresponding credit.\n"
              "verify: Flag amounts appearing twice.\nbasis S1: invoice discounts\nbasis S2: invoice credits")
    assert submit(fx, task, report, receipt="second-work").verified == "check"
    assert report in fx.mind.ideas.card(plan)["result"]["packet"]
    assert fx.store.get(worker.id).outcome == "blocked"
    late = fx.mind.outcomes.record(worker.id, status="done", summary=ARTIFACT, hermes_ref="first-work")
    assert late.result_metadata[execution.TYPE]["assessment"] == "stale"
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


@pytest.mark.parametrize("hold", ["pending", "overdue", "unreported", "unreadable"])
async def test_expiry_alone_does_not_free_the_project(fx, monkeypatch, hold):
    first, worker = await blocked(fx, monkeypatch, report=hold != "unreported")
    fx.commitments.update(fx.a["id"], status="fulfilled")
    if hold != "pending":
        fx.commitments.update(fx.b["id"], status="overdue" if hold == "overdue" else "fulfilled")
    plan = await later_plan(fx)
    if hold == "unreadable":
        read = fx.mind.ideas.open

        def missing(ref):
            if ref == first.context["idea"]["private"]:
                raise OSError("unavailable")
            return read(ref)

        monkeypatch.setattr(fx.mind.ideas, "open", missing)
    assert worker.expires_at < fx.now
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    assert not fx.store.get_by_dedup_key(execution.key(plan.id))
    assert fx.store.get(worker.id).status == "dispatched"
