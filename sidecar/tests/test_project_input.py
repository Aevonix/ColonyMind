"""Only the original project card identifies a confirmed board input request."""
import json

import pytest

from colonymind.api.routers import mind as routes
from colonymind.mind import project_execution as execution
from colonymind.secrets.vault import Vault
from test_mind_loop import pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, fx, work  # noqa: F401
from test_project_sequence import SECOND, STANDALONE, branches, card, pair, pull, sequence_on  # noqa: F401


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
            assert sibling.status == ("failed" if blocked_first else "done")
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
