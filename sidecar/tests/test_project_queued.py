"""A confirmed board input wait can preserve a queued sibling's existing slot."""
import pytest

from colonymind.mind import project_execution as execution
from test_mind_loop import pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, fx, submit  # noqa: F401
from test_project_input import SIGNAL, complete, reopen, report
from test_project_sequence import (  # noqa: F401
    PARALLEL, REVIEW, STANDALONE, branches, card, pull, sequence_on,
)


async def queue(fx, monkeypatch, index):
    plan, a, b = await branches(fx, monkeypatch)
    tasks = ((a, "A", ARTIFACT), (b, "B", STANDALONE))
    task, ref, _ = tasks[index]
    fx.mind.bound(task["id"], ref)
    await report(fx, task, ref)
    reopen(fx)
    return plan, tasks[index], tasks[1 - index]


@pytest.mark.parametrize("index", [0, 1])
async def test_approved_partner_waits_through_polls_and_restarts(fx, monkeypatch, index):
    plan, blocked, peer = await queue(fx, monkeypatch, index)
    approval = fx.store.get(peer[0]["id"])
    assert approval.status == "approved" and not approval.hermes_ref
    assert (await complete(fx, blocked[0], "another-job", blocked[2])).outcome == "blocked"
    assert (await complete(fx, *blocked, final=False)).outcome == "blocked"
    for _ in range(2):
        assert not fx.mind.dispatch()
        fx.mind._invalidate(fx.now)
        await fx.mind.ideas.tick(fx.now)
        assert not fx.mind.dispatch() and fx.store.get(approval.id) == approval
        assert not execution.current(fx.mind.ideas, approval, fx.now) and not fx.mind.ideas.brief(approval)
        assert not fx.store.get_by_dedup_key(execution.key(plan.id, 2))
        assert SIGNAL in card(fx, plan) and blocked[2] not in card(fx, plan)
        reopen(fx)
    assert (await complete(fx, *blocked)).status == "done"
    reopen(fx)
    same, = fx.mind.dispatch()
    assert same == peer[0] and fx.store.get(approval.id) == approval
    assert submit(fx, same, peer[2], receipt=peer[1]).status == "done"
    assert peer[2] not in card(fx, plan)
    fx.mind.policy.budgets.tasks_per_hour = 0
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 2))
    assert submit(fx, await pull(fx, hours=2), REVIEW, receipt="C").status == "done"
    assert ARTIFACT in card(fx, plan) and STANDALONE in card(fx, plan)
    assert len(fx.store.intentions(types=[execution.TYPE])) == 3
    assert not fx.store.intentions(kind=["message"])


@pytest.mark.parametrize("change", [
    "receipt", "marker", "untyped", "bad_resolution", "owner", "deadline", "tools", "authority",
    "cancelled", "fulfilled", "revision", "disabled", "approval",
])
async def test_wait_never_protects_a_stale_approval(fx, monkeypatch, change):
    plan, blocked, peer = await queue(fx, monkeypatch, 0)
    task, ref, _ = blocked
    if change == "receipt":
        fx.store.update(task["id"], hermes_ref="another")
    elif change == "marker":
        fx.store.update(task["id"], result="another reason")
    elif change == "approval":
        fx.store.update(peer[0]["id"], decision="defer")
    elif change == "untyped":
        await report(fx, task, ref, block_kind=None)
    elif change == "bad_resolution":
        assert (await complete(fx, task, ref, "result: incomplete")).status == "failed"
    elif change == "owner":
        fx.mind.outcomes.rate(plan.id, "wrong")
    elif change == "deadline":
        fx.now = plan.expires_at
    elif change == "tools":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif change == "authority":
        fx.config["autonomy"] = "standard"
        reopen(fx)
    elif change in {"cancelled", "fulfilled"}:
        fx.commitments.update(fx.a["id"], status=change)
    elif change == "revision":
        fx.commitments.update(fx.a["id"], description="Recheck the corrected registration")
    else:
        monkeypatch.delenv(PARALLEL)
    fx.mind._invalidate(fx.now)
    assert fx.store.get(peer[0]["id"]).status == "cancelled"
    reopen(fx)
    await complete(fx, *blocked)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 2))
    assert ARTIFACT not in card(fx, plan) and not fx.store.intentions(kind=["message"])
