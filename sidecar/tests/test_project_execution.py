"""Real plan, authority, worker pulls and outcome settlement with synthetic owner evidence."""
from datetime import timedelta
import json

import pytest

from colonymind.mind import project_execution as execution
from colonymind.secrets.vault import Vault
from test_grounded_ideas import Model
from test_mind_loop import Fixture, OWNER, pinned_clock  # noqa: F401
from test_project_ideas import joint

FLAG = "COLONYMIND_PROJECT_EXECUTION"
PLAN = ("result: Check invoice registration (S1) against the totals review (S2) before preparing the worksheet.\n"
        "next_private: checklist S1")
ARTIFACT = ("result: Invoice reconciliation controls\nstep: Match each recorded invoice to one registration entry.\n"
            "verify: Compare totals after excluding duplicate entries.\n"
            "basis S1: invoice registration\nbasis S2: invoice totals")


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from colonymind.api.routers import mind as routes

    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", OWNER)
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "incremental")
    monkeypatch.setenv("COLONYMIND_PROJECT_OWNERSHIP", "1")
    monkeypatch.setenv("COLONYMIND_PROJECT_NAMES", "Orchid")
    monkeypatch.setenv(FLAG, "1")
    model = Model()
    model.rewrite = joint
    env = Fixture(tmp_path, router=model, autonomy="trusted")
    env.mind.ideas._vault = Vault(env.state, key_store="file")
    try:
        yield env
    finally:
        routes.set_mind(None)
        env.store.close()


async def offer(fx):
    fx.a, fx.b = [fx.commitments.create(OWNER, text, due_at=(fx.now + timedelta(days=i)).isoformat())
                  for i, text in enumerate(("Review Orchid invoice registration", "Compare Orchid invoice totals"), 8)]
    fx.shift(minutes=2)
    await fx.mind.ideas.tick(fx.now)
    await fx.mind.ideas.job
    row, = fx.mind.ideas.catalog()
    return row


async def planned(fx, report=PLAN, *, bind=True):
    row = await offer(fx)
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    if bind:
        fx.mind.bound(row.id, "work-plan")
    row = fx.mind.outcomes.record(row.id, status="done", hermes_ref="work-plan", summary=report)
    assert row.outcome == "done"
    return row, task


async def work(fx):
    row, _ = await planned(fx)
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert task["type"] == execution.TYPE
    return row, task


def submit(fx, task, report=ARTIFACT, *, receipt="work-artifact"):
    fx.mind.bound(task["id"], receipt)
    return fx.mind.outcomes.record(task["id"], status="done", hermes_ref=receipt, summary=report)


async def test_one_private_artifact_survives_restart_and_cites_each_commitment(fx):
    plan, original = await planned(fx)
    assert "next_private:" in original["body"]
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert task["type"] == execution.TYPE and task["recipient"] == OWNER
    assert "checklist for S1" in task["body"] and "No external" in task["body"]
    assert "invoice registration" in task["body"] and "invoice totals" in task["body"]
    assert "worksheet" not in task["body"]  # plan prose is not delegated
    assert "invoice" not in json.dumps(fx.store.get(task["id"]).context).lower()
    await fx.mind.ideas.tick(fx.now)
    assert [t["id"] for t in fx.mind.dispatch()] == [task["id"]]
    settled = submit(fx, task)
    assert settled.status == "done" and settled.verified == "check"
    assert settled.result_metadata[execution.TYPE]["assessment"] == "supported"
    assert ARTIFACT in fx.mind.ideas.card(plan)["result"]["packet"]
    assert "Invoice" not in str(settled.result) + json.dumps(settled.result_metadata)
    assert not fx.ledger.search_sources("reconciliation", contact_id=OWNER, session_id="elsewhere")
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(kind=["message"])
    assert len(fx.store.intentions(types=[execution.TYPE])) == 1 and fx.router.calls == 1
    assert all(fx.commitments.get(item["id"])["status"] == "pending" for item in (fx.a, fx.b))
    fx.mind.outcomes.rate(settled.id, "wrong")
    assert ARTIFACT not in fx.mind.ideas.card(plan)["result"]["packet"]


@pytest.mark.parametrize("report", ["result: Pending owner decision", PLAN + "\nnext_private: draft S1",
                                   PLAN.replace("checklist", "send"), PLAN.replace("checklist S1", "draft S9"),
                                   PLAN.replace("checklist S1", "draft S1 send now"),
                                   PLAN.replace("(S1)", "(unknown)")])
async def test_no_new_authority_or_implicit_work(fx, report):
    await planned(fx, report)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    assert not fx.store.intentions(types=[execution.TYPE])


async def test_missing_binding_is_not_earned_by_a_completion_report(fx):
    await planned(fx, bind=False)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


async def test_enabling_does_not_backfill_older_plans(fx, monkeypatch):
    monkeypatch.delenv(FLAG)
    _, task = await planned(fx)
    assert "next_private:" not in task["body"]
    monkeypatch.setenv(FLAG, "1")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


async def test_budget_deferral_retains_one_key_and_schedule_false_starts_nothing(fx):
    plan, _ = await planned(fx)
    fx.mind.policy.budgets.tasks_per_hour = 1
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id))
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now, schedule=False)
    assert not fx.mind.dispatch()
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert fx.store.get(task["id"]).expires_at == plan.expires_at
    assert fx.store.count_transitions("queued", fx.now - timedelta(minutes=5), kind="task") == 1


@pytest.mark.parametrize("change", ["withdraw", "expire", "correct", "disable", "downgrade", "tool_change"])
async def test_recheck_at_dispatch(fx, monkeypatch, change):
    plan, task = await work(fx)
    if change == "withdraw":
        fx.commitments.update(fx.b["id"], status="cancelled")
    elif change == "expire":
        fx.shift(days=1)
    elif change == "correct":
        fx.mind.outcomes.rate(plan.id, "wrong")
    elif change == "disable":
        monkeypatch.delenv(FLAG)
    elif change == "tool_change":
        fx.mind.policy.worker_toolsets += ("terminal",)
    else:
        fx.config["autonomy"] = "suggest"
        fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    assert not fx.mind.dispatch()
    assert fx.store.get(task["id"]).status == "cancelled"


@pytest.mark.parametrize("report,expected", [
    ("result: done", "citation"),
    (ARTIFACT.replace("invoice totals", "invented material"), "citation"),
    (ARTIFACT.replace("invoice totals", "invoice registration"), "citation"),
    (ARTIFACT.replace("invoice registration", "invoice"), "citation"),
    (ARTIFACT.replace("verify:", "step:"), "format"),
    (ARTIFACT.replace("Invoice reconciliation controls", "done"), "format"),
])
async def test_incomplete_artifact_cannot_count_as_success(fx, report, expected):
    plan, task = await work(fx)
    settled = submit(fx, task, report)
    assert settled.status == "failed" and settled.verified == "check"
    assert not settled.result_metadata["breaker"]["counted"]
    assert settled.result_metadata[execution.TYPE]["assessment"] == expected
    assert fx.mind.ideas.card(plan)["result"]["packet"] == PLAN.splitlines()[0]
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


@pytest.mark.parametrize("cause", ["withdraw", "reuse"])
async def test_work_changed_or_receipt_reused_after_dispatch(fx, cause):
    _, task = await work(fx)
    fx.mind.bound(task["id"], "work-plan" if cause == "reuse" else "child")
    if cause == "withdraw":
        fx.commitments.update(fx.a["id"], status="cancelled")
    row = fx.mind.outcomes.record(task["id"], status="done", summary=ARTIFACT)
    assert row.status == "failed"
    assert row.result_metadata[execution.TYPE]["assessment"] == ("receipt" if cause == "reuse" else "stale")


@pytest.mark.parametrize("kind", ["comparison", "test_plan", "draft"])
async def test_other_deliverables_are_bound_to_selected_fields(fx, kind):
    plan, _ = await planned(fx, PLAN.replace("checklist", kind))
    fx.mind.outcomes.rate(plan.id, "useful")
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    first, second = execution.TEMPLATES[kind]
    assert f"{first}:" in task["body"] and f"{second}:" in task["body"]
    output = ARTIFACT.replace("step:", first + ":").replace("verify:", second + ":")
    assert submit(fx, task, output).status == "done"
    fx.commitments.update(fx.b["id"], status="cancelled")
    assert output not in fx.mind.ideas.card(plan)["result"]["packet"]


async def test_lost_vault_does_not_publish_report(fx, monkeypatch):
    plan, task = await work(fx)

    def unavailable(_):
        raise OSError("vault unavailable")

    monkeypatch.setattr(fx.mind.ideas, "seal", unavailable)
    row = submit(fx, task)
    assert row.status == "failed"
    assert row.result_metadata[execution.TYPE]["assessment"] == "unavailable"
    assert "Invoice" not in str(row.result) + json.dumps(row.result_metadata)
    assert ARTIFACT not in fx.mind.ideas.card(plan)["result"]["packet"]


async def test_swapped_receipt_cannot_settle_or_rebind(fx):
    plan, task = await work(fx)
    fx.mind.bound(task["id"], "work-child")
    before = fx.mind.outcomes.record(task["id"], status="done", hermes_ref="work-plan", summary=ARTIFACT)
    assert before.status == "dispatched" and before.hermes_ref == "work-child"
    row = fx.mind.outcomes.record(task["id"], status="done", hermes_ref="work-child", summary=ARTIFACT)
    assert row.status == "done"
    fx.mind.outcomes.record(plan.id, status="done", hermes_ref="swapped", summary="result: fabricated")
    assert fx.store.get(plan.id).hermes_ref == "work-plan"
    assert ARTIFACT in fx.mind.ideas.card(plan)["result"]["packet"]


async def test_negative_owner_choice_prevents_creation(fx):
    plan, _ = await planned(fx)
    fx.mind.outcomes.rate(plan.id, "not_useful")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id))


async def test_disabling_never_downgrades_to_ordinary_dispatch(fx, monkeypatch):
    _, task = await work(fx)
    monkeypatch.delenv("COLONYMIND_PROJECT_OWNERSHIP")
    assert not fx.mind.dispatch()
    assert fx.store.get(task["id"]).status == "cancelled"


@pytest.mark.parametrize("limit", ["executor_floor", "tokens", "drive_off"])
async def test_fresh_authority_and_budget_are_required_before_queuing(fx, limit):
    plan, _ = await planned(fx)
    if limit == "executor_floor":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif limit == "tokens":
        fx.mind.policy.budgets.llm_tokens_per_day = 0
    else:
        fx.mind.drive_weights["duty"] = 0
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id))
    assert not fx.mind.dispatch()
