"""Only a storage outage leaves a bound Kanban result for normal reconciliation."""
from contextlib import closing
import sqlite3

from fastapi import HTTPException
import pytest

from colonymind.mind import project_execution as execution
from colonymind.secrets.vault import SecretForgotten, UnknownReference, VaultUnavailable
from test_mind_loop import pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, fx, submit, work  # noqa: F401
from test_project_input import complete, reopen
from test_project_sequence import REVIEW, STANDALONE, branches, card, pull, sequence_on  # noqa: F401


def unavailable(*_, **__):
    raise VaultUnavailable("private storage error")


async def deferred(fx, task, receipt, draft):
    before = fx.store.get(task["id"])
    with pytest.raises(HTTPException) as response:
        await complete(fx, task, receipt, draft)
    assert response.value.status_code == 503
    assert response.value.detail == {"code": "project_evidence_unavailable"}
    assert fx.store.get(task["id"]) == before


@pytest.mark.parametrize("failure", ["read", "seal", "busy"])
async def test_board_redelivery_after_storage_outage(fx, monkeypatch, failure):
    plan, a, b = await branches(fx, monkeypatch)
    assert submit(fx, a, ARTIFACT, receipt="A").status == "done"
    assert submit(fx, b, STANDALONE, receipt="B").status == "done"
    review = await pull(fx)
    fx.mind.bound(review["id"], "C")
    vault = fx.mind.ideas.vault
    with monkeypatch.context() as patch, closing(sqlite3.connect(vault.db_path)) as writer:
        if failure == "busy":
            connect = vault._connect

            def short_timeout():
                conn = connect()
                conn.execute("PRAGMA busy_timeout=2")
                return conn

            patch.setattr(vault, "_connect", short_timeout)
            writer.execute("BEGIN IMMEDIATE")
        else:
            patch.setattr(vault, "resolve" if failure == "read" else "seal", unavailable)
        assert (await complete(fx, review, "B", REVIEW)).hermes_ref == "C"
        await deferred(fx, review, "C", REVIEW)
    reopen(fx)
    assert ARTIFACT not in card(fx, plan) and not fx.mind.dispatch()
    saved = await complete(fx, review, "C", REVIEW)
    assert saved.status == "done" and saved.verified == "check"
    assert (await complete(fx, review, "C", "changed")) == saved
    assert ARTIFACT in card(fx, plan) and STANDALONE in card(fx, plan)
    assert not fx.store.intentions(kind=["message"]) and fx.router.calls == 1


@pytest.mark.parametrize("change", ["cancelled", "fulfilled", "revision", "deadline", "tools", "authority",
                                   "owner", "receipt", "bad_basis", "malformed"])
async def test_deferred_receipt_still_needs_every_check(fx, monkeypatch, change):
    plan, task = await work(fx)
    fx.mind.bound(task["id"], "A")
    draft = ARTIFACT
    if change == "bad_basis":
        draft = draft.replace("invoice totals", "other totals")
    elif change == "malformed":
        draft = "result: incomplete"
    with monkeypatch.context() as patch:
        patch.setattr(fx.mind.ideas, "open", unavailable)
        row = fx.store.get(task["id"])
        assert execution.assess(fx.mind.ideas, row, draft, "A", fx.now) == "stale"
        await deferred(fx, task, "A", draft)
    reopen(fx)
    if change in {"cancelled", "fulfilled"}:
        fx.commitments.update(fx.a["id"], status=change)
    elif change == "revision":
        fx.commitments.update(fx.a["id"], description="Recheck the corrected registration")
    elif change == "deadline":
        fx.now = plan.expires_at
        monkeypatch.setattr(fx.mind.ideas, "open", unavailable)
    elif change == "tools":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif change == "authority":
        fx.config["autonomy"] = "standard"
        reopen(fx)
    elif change == "owner":
        fx.mind.outcomes.rate(plan.id, "wrong")
    elif change == "receipt":
        fx.store.update(task["id"], hermes_ref="replacement")
    row = await complete(fx, task, "A", draft)
    if change == "receipt":
        assert row.status == "dispatched" and row.hermes_ref == "replacement"
    else:
        assert row.status == "failed" and not row.result_metadata["check"]["passed"]
        assert "artifact_ref" not in row.result_metadata[execution.TYPE]
        assert (await complete(fx, task, "A", ARTIFACT)).status == "failed"
    reopen(fx)
    assert ARTIFACT not in card(fx, plan) and not fx.mind.dispatch()


@pytest.mark.parametrize("error", [UnknownReference(), SecretForgotten(), sqlite3.OperationalError("no such table")])
async def test_permanent_loss_is_terminal(fx, monkeypatch, error):
    plan, task = await work(fx)
    fx.mind.bound(task["id"], "A")

    def lost(_):
        raise error

    monkeypatch.setattr(fx.mind.ideas, "open", lost)
    failed = await complete(fx, task, "A", ARTIFACT)
    assert failed.status == "failed" and failed.result_metadata[execution.TYPE]["assessment"] == "stale"
    reopen(fx)
    assert (await complete(fx, task, "A", ARTIFACT)).status == "failed"
    assert ARTIFACT not in card(fx, plan)
