"""Only the original project card identifies a confirmed board input request."""
import json

import pytest

from colonymind.api.routers import mind as routes
from colonymind.initiatives.store import InitiativeStore
from colonymind.mind import project_execution as execution
from colonymind.secrets.vault import Vault
from test_mind_loop import pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, fx, planned, submit, work  # noqa: F401
from test_project_sequence import (  # noqa: F401
    INDEPENDENT, PARALLEL, REVIEW, SECOND, STANDALONE, branches, card, pair, pull, sequence_on,
)


REASON = "The private batch number is not supplied.\nnext_private: draft S2"
SIGNAL = "The board requests input"


async def report(fx, task, ref, **changes):
    routes.set_mind(fx.mind)
    values = {"id": task["id"], "hermes_ref": ref, "hermes_kind": "kanban", "status": "blocked",
              "outcome": "blocked", "final": True, "summary": REASON, "block_kind": "needs_input",
              "run": {"id": 41, "status": "blocked", "outcome": "blocked", "ended_at": fx.now.isoformat()}}
    await routes.outcome(routes.OutcomeBody(**{**values, **changes}))
    return fx.store.get(task["id"])


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("blocked_first", [True, False])
@pytest.mark.parametrize("typed", [True, False])
async def test_input_request_follows_the_blocked_draft_in_either_order(fx, monkeypatch, index, blocked_first, typed):
    plan, a, b = await branches(fx, monkeypatch)
    tasks = ((a, "A", ARTIFACT), (b, "B", STANDALONE))
    for item, receipt, _ in tasks:
        fx.mind.bound(item["id"], receipt)
    for i in (index, 1 - index) if blocked_first else (1 - index, index):
        item, receipt, draft = tasks[i]
        if i == index:
            blocked = await report(fx, item, receipt, block_kind="needs_input" if typed else None)
            assert blocked.status == "dispatched" and blocked.outcome == "blocked"
            assert blocked.result == REASON and REASON not in json.dumps(blocked.result_metadata)
        else:
            sibling = fx.mind.outcomes.record(item["id"], status="done", hermes_ref=receipt, summary=draft)
            assert sibling.status == ("failed" if blocked_first and not typed else "done")
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    packet = card(fx, plan)
    expected = ("checklist (S1)", "test plan (S2)")[index]
    if typed:
        assert SIGNAL in packet and expected in packet and "needs review" not in packet
    else:
        assert SIGNAL not in packet and ("checklist needs review", "test plan needs review")[index] in packet
    assert "batch number" not in packet and "next_private" not in packet
    assert ARTIFACT not in packet and STANDALONE not in packet
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(kind=["message"])
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 2))


@pytest.mark.parametrize("change", [
    {"block_kind": None}, {"block_kind": "capability"}, {"block_kind": "dependency"}, {"status": "review"},
    {"run": None}, {"run": {"status": "blocked", "outcome": "failed", "ended_at": "x"}},
    {"outcome": None}, {"final": False}, {"summary": " "}, {"result": {"instruction": "send"}},
    {"error": "old failure"}, {"hermes_kind": "message"}, {"summary": "x" * 4001},
    {"hermes_ref": None}, {"hermes_ref": "other"},
])
async def test_only_explicit_bound_input_report_can_identify_a_missing_input(fx, change):
    plan, draft = await work(fx)
    fx.mind.bound(draft["id"], "A")
    await report(fx, draft, "A", **change)
    assert SIGNAL not in card(fx, plan)


@pytest.mark.parametrize("change", [
    "receipt", "reason", "target", "revocation", "expire", "wrong", "retyped", "reuse", "tools", "other",
])
async def test_input_advisory_retracts(fx, monkeypatch, change):
    plan, a, b = await branches(fx, monkeypatch)
    fx.mind.bound(a["id"], "A")
    fx.mind.bound(b["id"], "B")
    row = await report(fx, b, "B")
    assert SIGNAL in card(fx, plan)
    if change == "receipt":
        fx.store.update(row.id, hermes_ref="new")
    elif change == "reason":
        fx.store.update(row.id, result="new")
    elif change == "target":
        fx.store.update(row.id, context=fx.store.get(a["id"]).context)
    elif change == "revocation":
        fx.commitments.update(fx.b["id"], status="cancelled")
    elif change == "expire":
        fx.shift(days=7)
    elif change == "wrong":
        fx.mind.outcomes.rate(row.id, "wrong")
    elif change == "retyped":
        await report(fx, b, "B", block_kind="transient")
    elif change == "tools":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif change == "other":
        await report(fx, a, "A")
    else:
        fx.store.update(a["id"], hermes_ref="B")
    assert SIGNAL not in card(fx, plan)


@pytest.mark.parametrize("serial", [True, False])
async def test_input_report_does_not_change_later_settlement(fx, serial):
    if serial:
        plan, _ = await pair(fx)
        draft = await pull(fx)
        summary = SECOND
    else:
        plan, draft = await work(fx)
        summary = ARTIFACT
    fx.mind.bound(draft["id"], "B")
    await report(fx, draft, "B")
    assert SIGNAL in card(fx, plan)
    row = fx.mind.outcomes.record(draft["id"], status="done", hermes_ref="B", summary=summary)
    assert row.status == "done" and row.result_metadata[execution.TYPE]["assessment"] == "supported"
    assert SIGNAL not in card(fx, plan)


async def complete(fx, task, ref, draft, **changes):
    fields = {"status": "done", "outcome": "done", "summary": draft, "block_kind": None,
              "run": {"id": 42, "status": "done", "outcome": "done", "ended_at": fx.now.isoformat()}}
    return await report(fx, task, ref, **{**fields, **changes})


def reopen(fx):
    fx.store.close()
    fx.store = InitiativeStore(state_dir=fx.state)
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")


async def waiting(fx, monkeypatch, index=0):
    plan, a, b = await branches(fx, monkeypatch)
    tasks = ((a, "A", ARTIFACT), (b, "B", STANDALONE))
    for worker, ref, _ in tasks:
        fx.mind.bound(worker["id"], ref)
    task, ref, _ = tasks[index]
    await report(fx, task, ref)
    return plan, tasks[index], tasks[1 - index]


@pytest.mark.parametrize("index", [0, 1])
async def test_bound_sibling_settles_during_input_wait_but_only_both_can_reach_review(fx, monkeypatch, index):
    plan, blocked, peer = await waiting(fx, monkeypatch, index)
    await report(fx, *blocked[:2])
    reopen(fx)
    assert (await complete(fx, peer[0], blocked[1], peer[2])).status == "dispatched"
    saved = await complete(fx, *peer)
    assert saved.status == "done" and saved.result_metadata["check"]["passed"]
    ref = saved.result_metadata[execution.TYPE]["artifact_ref"]
    assert fx.mind.ideas.open(ref)["report"] == peer[2]
    assert (await complete(fx, *peer[:2], "late replacement")).result_metadata == saved.result_metadata
    assert (await complete(fx, blocked[0], peer[1], blocked[2])).outcome == "blocked"
    assert (await complete(fx, *blocked, final=False)).outcome == "blocked"
    reopen(fx)
    assert SIGNAL in card(fx, plan) and peer[2] not in card(fx, plan)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 2))
    assert (await complete(fx, *blocked)).status == "done"
    assert SIGNAL not in card(fx, plan) and peer[2] not in card(fx, plan)
    fx.mind.policy.budgets.tasks_per_hour = 0
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 2))
    review = await pull(fx, hours=2)
    check = fx.store.get(review["id"])
    assert check.expires_at == plan.expires_at and len(check.context[execution.TYPE]["dependencies"]) == 2
    assert REASON not in review["body"] and "Challenge both" in review["body"]
    assert submit(fx, review, REVIEW, receipt="C").status == "done"
    assert peer[2] in card(fx, plan) and blocked[2] in card(fx, plan)
    fx.mind.outcomes.rate(saved.id, "wrong")
    assert peer[2] not in card(fx, plan) and blocked[2] not in card(fx, plan)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(kind=["message"])
    assert len(fx.store.intentions(types=[execution.TYPE])) == 3


@pytest.mark.parametrize("change", [
    "swap", "reuse", "marker", "untyped", "wrong", "disabled", "tools", "authority",
    "deadline", "revoked", "bad_basis", "malformed", "both_blocked",
])
async def test_wait_cannot_validate_an_unbound_or_unsupported_sibling(fx, monkeypatch, change):
    plan, blocked, peer = await waiting(fx, monkeypatch, int(change == "malformed"))
    task, ref, _ = blocked
    if change == "swap":
        fx.store.update(task["id"], hermes_ref="rebound")
    elif change == "reuse":
        fx.store.update(task["id"], hermes_ref=peer[1])
        await report(fx, task, peer[1])
    elif change == "marker":
        fx.store.update(task["id"], result="another reason")
    elif change == "untyped":
        await report(fx, task, ref, block_kind=None)
    elif change == "wrong":
        fx.mind.outcomes.rate(task["id"], "wrong")
    elif change == "disabled":
        monkeypatch.delenv(PARALLEL)
    elif change == "tools":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif change == "authority":
        fx.config["autonomy"] = "standard"
        reopen(fx)
    elif change == "deadline":
        fx.now = plan.expires_at
    elif change == "revoked":
        fx.commitments.update(fx.a["id"], status="cancelled")
    elif change == "malformed":
        peer = (*peer[:2], "result: incomplete")
    elif change == "bad_basis":
        peer = (*peer[:2], peer[2].replace("invoice totals", "other totals"))
    else:
        await report(fx, *peer[:2])
    result = await complete(fx, *peer)
    assert result.status == "failed" and not result.result_metadata["check"]["passed"]
    assert "artifact_ref" not in result.result_metadata[execution.TYPE]
    if change in {"bad_basis", "malformed"}:
        assert result.result_metadata[execution.TYPE]["assessment"] == "stale"
        assert SIGNAL in card(fx, plan)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 2))


@pytest.mark.parametrize("change", ["cancelled", "fulfilled", "revision", "deadline", "receipt", "bad_resolution"])
async def test_saved_draft_never_revives_closed_or_changed_work(fx, monkeypatch, change):
    plan, blocked, peer = await waiting(fx, monkeypatch)
    saved = await complete(fx, *peer)
    assert saved.status == "done"
    if change in {"cancelled", "fulfilled"}:
        fx.commitments.update(fx.a["id"], status=change)
    elif change == "revision":
        fx.commitments.update(fx.b["id"], description="Check updated Orchid invoice totals")
    elif change == "deadline":
        fx.now = plan.expires_at
    elif change == "receipt":
        fx.store.update(saved.id, hermes_ref="another")
    else:
        blocked = (*blocked[:2], "result: incomplete")
    reopen(fx)
    assert (await complete(fx, *blocked)).status == "failed"
    assert (await complete(fx, *blocked[:2], ARTIFACT)).status == "failed"
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 2))
    assert peer[2] not in card(fx, plan)
    if change in {"cancelled", "fulfilled"}:
        assert fx.commitments.get(fx.a["id"])["status"] == change


async def test_confirmed_wait_cannot_start_an_unscheduled_partner(fx, monkeypatch):
    monkeypatch.setenv(PARALLEL, "1")
    plan, _ = await planned(fx, INDEPENDENT)
    limits = fx.mind.policy.budgets
    original = limits.concurrent_tasks
    limits.concurrent_tasks = 1
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    fx.mind.bound(task["id"], "A")
    await report(fx, task, "A")
    limits.concurrent_tasks = original
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 1))
    assert (await complete(fx, task, "A", ARTIFACT)).status == "done"
    peer = await pull(fx)
    assert "test plan for S2" in peer["body"]
