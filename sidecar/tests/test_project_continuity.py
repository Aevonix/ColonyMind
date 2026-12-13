"""Continuation depends on source evidence and holds, even across busy catalog pages."""
import json

import pytest

from colonymind.mind import project_execution as execution
from colonymind.mind.ideas import MARKER
from colonymind.secrets.vault import Vault
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_project_execution import fx, planned, submit  # noqa: F401
from test_project_repair import challenged, repair_on, sequence_on  # noqa: F401


def crowd(fx, kind="grounded_offer"):
    """Bury the target under more than a page of unrelated completed work."""
    fx.shift(minutes=1)

    def context(i):
        if kind == execution.TYPE:
            return {kind: {"project": f"other-{i}"}}
        return {"idea": {"generator": MARKER, "action_key": f"other-{i}", "owner": OWNER}}

    fx.store._db.executemany(
        "INSERT INTO initiatives(id,dedup_key,type,description,kind,drive,entity_id,status,"
        "source_id,created_at,context,decision) VALUES(?,?,?,'Unrelated','task','duty',?,"
        "'done',?,?,?,'ask')",
        [(f"{kind}-{i}", f"other-{kind}-{i}", kind, OWNER, f"other-{i}", fx.now.isoformat(), json.dumps(context(i)))
         for i in range(550)])
    fx.store._db.commit()
    fx.shift(hours=2)
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")


async def test_continue_one_eligible_plan_after_catalog_churn(fx):
    plan, _ = await planned(fx)
    crowd(fx)
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert task["type"] == execution.TYPE and task["recipient"] == OWNER
    assert fx.store.get(task["id"]).dedup_key == execution.key(plan.id)
    assert submit(fx, task).status == "done"
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(kind=["message"])
    assert len(fx.store.intentions(types=[execution.TYPE])) == 1 and fx.router.calls == 1


async def test_resume_only_on_requested_evidence_after_review_churn(fx, monkeypatch):
    await challenged(fx, monkeypatch, choice="await S2")
    crowd(fx, execution.TYPE)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    fx.commitments.update(fx.b["id"], description=fx.b["description"] + " for the annual register")
    fx.shift(hours=2)
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert task["type"] == "grounded_offer" and "annual register" in task["body"]
    await fx.mind.ideas.tick(fx.now)
    assert len(fx.store.intentions(types=["grounded_offer"])) == 2
    assert not fx.store.intentions(kind=["message"]) and fx.router.calls == 1


async def test_rewrite_only_challenged_part_after_review_churn(fx, monkeypatch):
    await challenged(fx, monkeypatch)
    crowd(fx, execution.TYPE)
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert task["type"] == execution.TYPE and "test plan for S2" in task["body"]
    assert "registration entry" not in task["body"]


@pytest.mark.parametrize("hold", ["withdrawn", "negative", "expired", "idle", "disabled",
                                  "busy", "tokens", "downgraded", "overflow"])
async def test_old_plan_still_respects_holds(fx, monkeypatch, hold):
    plan, _ = await planned(fx)
    if hold == "busy":
        fx.store.create_intention(kind="task", type="grounded_offer", title="Occupied", drive="duty",
                                  cls="routine", decision="act", decision_reason="active", status="dispatched",
                                  dedup_key="occupied", recipient=OWNER, context=plan.context, created_at=fx.now)
    if hold == "downgraded":
        fx.config["autonomy"] = "suggest"
    crowd(fx)
    if hold == "negative":
        fx.mind.outcomes.rate(plan.id, "wrong")
    elif hold == "withdrawn":
        fx.commitments.update(fx.a["id"], status="cancelled")
    elif hold == "disabled":
        monkeypatch.delenv("COLONYMIND_PROJECT_EXECUTION")
    elif hold == "expired":
        fx.now = plan.expires_at
    elif hold == "tokens":
        fx.mind.policy.budgets.llm_tokens_per_day = 0
    elif hold == "overflow":
        crowd(fx, execution.TYPE)
        fx.store._db.execute("UPDATE initiatives SET status='dispatched' WHERE type=?", (execution.TYPE,))
        fx.store._db.commit()
    await fx.mind.ideas.tick(fx.now, schedule=hold != "idle")
    assert not fx.store.get_by_dedup_key(execution.key(plan.id))
    assert not fx.store.intentions(kind=["message"])
