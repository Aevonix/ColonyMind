"""Exercise scheduled project work across restarts, days, withdrawals and review."""
from datetime import timedelta
import json

import pytest

from colonymind.mind import project_execution as execution
from colonymind.secrets.vault import Vault
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, PLAN, fx, planned, submit  # noqa: F401

FLAG = "COLONYMIND_PROJECT_SEQUENCE"
PAIR = PLAN + " -> test_plan S2"
PARALLEL = "COLONYMIND_PROJECT_PARALLEL"
INDEPENDENT = PLAN + " + test_plan S2"
BASIS = "basis S1: invoice registration\nbasis S2: invoice totals"
SECOND = ("result: Totals integrity test\ntest: Load a duplicate invoice and compare the balance.\n"
          "expected: Each invoice contributes exactly once.\nuses: registration entry\n" + BASIS)
STANDALONE = SECOND.replace("uses: registration entry\n", "")
REVIEW = ("result: Duplicate handling review\nstatus: consistent\nclaim 1: Match each recorded invoice\n"
          "claim 2: Load a duplicate invoice\nreason: Both checks address double counting.\n"
          "next: Choose a batch to reconcile.\n" + BASIS)


@pytest.fixture(autouse=True)
def sequence_on(monkeypatch):
    monkeypatch.setenv(FLAG, "1")


async def pull(fx, hours=0):
    fx.shift(hours=hours)
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert task["recipient"] == OWNER and task["type"] == execution.TYPE
    return task


def card(fx, plan):
    return fx.mind.ideas.card(plan)["result"]["packet"]


async def pair(fx):
    plan, task = await planned(fx, PAIR)
    assert " -> " in task["body"]
    first = submit(fx, await pull(fx), receipt="A")
    assert first.status == "done"
    return plan, first


async def review(fx):
    plan, first = await pair(fx)
    second = submit(fx, await pull(fx), SECOND, receipt="B")
    assert second.status == "done"
    return plan, first, second, await pull(fx)


@pytest.mark.parametrize("concern", [True, False])
async def test_separate_challenge_and_owner_next_step_after_restart(fx, concern):
    plan, _ = await planned(fx, PAIR)
    assert plan.expires_at == fx.now + timedelta(days=7)
    first = submit(fx, await pull(fx, hours=25), receipt="A")
    assert first.status == "done" and ARTIFACT not in card(fx, plan)
    dependent = await pull(fx, hours=25)
    assert "uses:" in dependent["body"] and "registration entry" in dependent["body"]
    assert "worksheet" not in dependent["body"]
    second = submit(fx, dependent, SECOND, receipt="B")
    assert second.status == "done" and SECOND not in card(fx, plan)
    task = await pull(fx, hours=25)
    assert "Challenge both" in task["body"]
    assert "registration entry" in task["body"] and "contributes exactly once" in task["body"]
    report = REVIEW.replace("consistent", "concern") if concern else REVIEW
    last = submit(fx, task, report, receipt="C")
    assert last.status == "done" and last.verified == "check"
    packet = card(fx, plan)
    assert "Choose a batch to reconcile." in packet and "next_private" not in packet
    assert (ARTIFACT in packet) == (SECOND in packet) == (not concern)
    assert ("needs a decision" in packet) == concern
    for i, row in enumerate((first, second, last)):
        assert len(row.context[execution.TYPE].get("dependencies", [])) == i
        text = json.dumps(row.context) + json.dumps(row.result_metadata) + row.result
        assert "invoice" not in text.lower() and "reconcile" not in text.lower()
    assert not fx.ledger.search_sources("reconcile", contact_id=OWNER, session_id="elsewhere")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(kind=["message"])
    assert len(fx.store.intentions(types=[execution.TYPE])) == 3
    assert all(fx.commitments.get(item["id"])["status"] == "pending" for item in (fx.a, fx.b))
    fx.mind.outcomes.rate(first.id, "wrong")
    assert card(fx, plan) == PLAN.splitlines()[0]


@pytest.mark.parametrize("request_text", [
    PAIR.replace("test_plan", "checklist"),
    PAIR.replace("test_plan", "send"),
    PAIR + " -> draft S2",
    PAIR.replace("S2)", "excerpt)"),
    PAIR.replace("S2", "S4"),
    PAIR + " extra",
    PAIR + "\nnext_private: draft S1",
    PAIR.replace("test_plan S2", "review both"),
])
async def test_invalid_plans_do_not_start_even_the_first_step(fx, request_text):
    await planned(fx, request_text)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    assert not fx.store.intentions(types=[execution.TYPE])


async def test_enabling_does_not_backfill_even_if_worker_guessed_syntax(fx, monkeypatch):
    monkeypatch.delenv(FLAG)
    plan, task = await planned(fx, PAIR)
    assert plan.expires_at == fx.now + timedelta(days=1)
    assert " -> " not in task["body"]
    monkeypatch.setenv(FLAG, "1")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


async def test_legacy_single_request_on_new_card_stays_single(fx):
    plan, _ = await planned(fx)
    assert submit(fx, await pull(fx)).status == "done"
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and ARTIFACT in card(fx, plan)


async def test_each_step_competes_for_budget_and_keeps_deadline(fx):
    plan, _ = await pair(fx)
    fx.mind.policy.budgets.tasks_per_hour = 2
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 1))
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now, schedule=False)
    assert not fx.mind.dispatch()
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert fx.store.get(task["id"]).expires_at == plan.expires_at
    await fx.mind.ideas.tick(fx.now)
    assert [row["id"] for row in fx.mind.dispatch()] == [task["id"]]


@pytest.mark.parametrize("change", ["withdraw", "expire", "downgrade", "disable", "tools", "rate", "receipt"])
async def test_dependent_step_checks_earlier_work_again_at_dispatch(fx, monkeypatch, change):
    plan, first = await pair(fx)
    task = await pull(fx)
    if change == "withdraw":
        fx.commitments.update(fx.a["id"], status="cancelled")
    elif change == "expire":
        fx.shift(days=7)
    elif change == "downgrade":
        fx.config["autonomy"] = "standard"
        fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    elif change == "disable":
        monkeypatch.delenv(FLAG)
    elif change == "tools":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif change == "rate":
        fx.mind.outcomes.rate(first.id, "wrong")
    else:
        fx.store.update(first.id, hermes_ref="replacement")
    assert not fx.mind.dispatch()
    assert fx.store.get(task["id"]).status == "cancelled"
    assert ARTIFACT not in card(fx, plan)


@pytest.mark.parametrize("change", ["wrong", "reused", "uncited", "duplicate"])
async def test_unearned_second_step_never_unlocks_review(fx, change):
    plan, first = await pair(fx)
    task = await pull(fx)
    assert len(fx.store.get(task["id"]).context[execution.TYPE]["dependencies"]) == 1
    if change == "wrong":
        fx.mind.outcomes.rate(first.id, "wrong")
    report = SECOND
    if change == "uncited":
        report = report.replace("registration entry", "invented input")
    if change == "duplicate":
        report = report.replace("Each invoice contributes exactly once.", "Compare totals after excluding duplicate entries.")
    child = submit(fx, task, report, receipt="A" if change == "reused" else "B")
    assert child.status == "failed"
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and ARTIFACT not in card(fx, plan)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 2))


@pytest.mark.parametrize("change", ["wrong", "source", "citation", "claim", "no_next", "status", "first", "second"])
async def test_review_checks_locked_claims_and_sources(fx, change):
    plan, first, _, task = await review(fx)
    report = REVIEW
    if change == "wrong":
        fx.mind.outcomes.rate(first.id, "wrong")
    elif change == "source":
        fx.commitments.update(fx.b["id"], status="cancelled")
    elif change == "citation":
        report = report.replace("invoice totals", "invented")
    elif change == "claim":
        report = report.replace("Match each recorded invoice", "Load a duplicate")
    elif change == "no_next":
        report = report.replace("Choose a batch to reconcile.", "none")
    elif change == "status":
        report = report.replace("consistent", "send")
    receipt = {"first": "A", "second": "B"}.get(change, "C")
    row = submit(fx, task, report, receipt=receipt)
    assert row.status == "failed"
    assert ARTIFACT not in card(fx, plan) and SECOND not in card(fx, plan)
    assert "Choose a batch" not in card(fx, plan)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


async def test_blocked_worker_keeps_owner_decision_on_card(fx):
    plan, _ = await pair(fx)
    task = await pull(fx)
    fx.mind.bound(task["id"], "B")
    fx.mind.outcomes.record(task["id"], status="blocked", summary="missing a private number")
    packet = card(fx, plan)
    assert "test plan needs review" in packet and "missing a private number" not in packet
    assert ARTIFACT not in packet
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(kind=["message"])


@pytest.mark.parametrize("change", ["plan", "second", "review", "source", "swapped"])
async def test_handoff_retracts_with_any_stale_dependency(fx, change):
    plan, first, second, task = await review(fx)
    last = submit(fx, task, REVIEW, receipt="C")
    assert last.result_metadata[execution.TYPE]["judgment"] == "consistent"
    assert "Choose a batch" in card(fx, plan)
    if change == "source":
        fx.commitments.update(fx.a["id"], status="cancelled")
    elif change == "swapped":
        fx.store.update(first.id, result_metadata=second.result_metadata)
    else:
        row = {"plan": plan, "second": second, "review": last}[change]
        fx.mind.outcomes.rate(row.id, "wrong")
    assert card(fx, plan) == PLAN.splitlines()[0]


async def test_nearest_commitment_caps_even_a_weeklong_card(fx):
    due = fx.now + timedelta(days=4)
    fx.commitments.create(OWNER, "Review Orchid invoice registration", due_at=due.isoformat())
    fx.commitments.create(OWNER, "Compare Orchid invoice totals", due_at=(due + timedelta(days=2)).isoformat())
    fx.shift(minutes=2)
    await fx.mind.ideas.tick(fx.now)
    await fx.mind.ideas.job
    plan, = fx.mind.ideas.catalog()
    assert plan.expires_at == due
    await fx.mind.ideas.tick(fx.now)
    fx.mind.bound(plan.id, "board-plan")
    fx.mind.outcomes.record(plan.id, status="done", hermes_ref="board-plan", summary=PAIR)
    first = submit(fx, await pull(fx), receipt="A")
    assert first.expires_at == due
    fx.shift(days=4)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 1))


async def test_changed_predecessor_receipt_before_scheduling_is_not_a_new_binding(fx):
    plan, first = await pair(fx)
    fx.store.update(first.id, hermes_ref="replacement")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 1))
    assert not fx.mind.dispatch()


async def branches(fx, monkeypatch):
    monkeypatch.setenv(PARALLEL, "1")
    plan, task = await planned(fx, INDEPENDENT)
    assert " + test_plan S2" in task["body"]
    await fx.mind.ideas.tick(fx.now)
    a, b = (fx.store.get_by_dedup_key(execution.key(plan.id, i)) for i in (0, 1))
    assert a.status == b.status == "approved"
    assert a.expires_at == b.expires_at == plan.expires_at
    assert all("dependencies" not in row.context[execution.TYPE] for row in (a, b))
    tasks = {item["id"]: item for item in fx.mind.dispatch()}
    assert set(tasks) == {a.id, b.id}
    assert "checklist for S1" in tasks[a.id]["body"]
    assert "test plan for S2" in tasks[b.id]["body"]
    for item in tasks.values():
        assert "uses:" not in item["body"] and "worksheet" not in item["body"]
        assert item["recipient"] == OWNER and "No external" in item["body"]
    return plan, tasks[a.id], tasks[b.id]


@pytest.mark.parametrize("first_done,concern", [(0, False), (1, False), (1, True)])
async def test_both_branches_can_run_before_either_completes(fx, monkeypatch, first_done, concern):
    plan, a, b = await branches(fx, monkeypatch)
    tasks = ((a, "A", ARTIFACT), (b, "B", STANDALONE))
    for item, receipt, _ in tasks:
        fx.mind.bound(item["id"], receipt)
        assert fx.store.get(item["id"]).status == "dispatched"
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    for i in (first_done, 1 - first_done):
        fx.restart().ideas._vault = Vault(fx.state, key_store="file")
        await fx.mind.ideas.tick(fx.now)
        assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 2))
        item, receipt, report = tasks[i]
        row = fx.mind.outcomes.record(item["id"], status="done", summary=report, hermes_ref=receipt)
        assert row.status == "done"
        assert ARTIFACT not in card(fx, plan) and STANDALONE not in card(fx, plan)
    check = await pull(fx)
    assert "stand on its own" in check["body"]
    assert check["body"].index("registration entry") < check["body"].index("contributes exactly once")
    assert len(fx.store.get(check["id"]).context[execution.TYPE]["dependencies"]) == 2
    report = REVIEW.replace("consistent", "concern") if concern else REVIEW
    assert submit(fx, check, report, receipt="C").status == "done"
    packet = card(fx, plan)
    assert (ARTIFACT in packet) == (STANDALONE in packet) == (not concern)
    assert "Choose a batch" in packet and "next_private" not in packet
    monkeypatch.delenv(PARALLEL)
    assert card(fx, plan) == packet
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and len(fx.store.intentions(types=[execution.TYPE])) == 3
    assert not fx.store.intentions(kind=["message"])
    assert all(fx.commitments.get(item["id"])["status"] == "pending" for item in (fx.a, fx.b))
    fx.mind.outcomes.rate(b["id"], "wrong")
    assert card(fx, plan) == PLAN.splitlines()[0]


@pytest.mark.parametrize("budget", ["concurrent_tasks", "tasks_per_hour"])
async def test_deferred_branch_gets_its_own_slot_while_first_still_running(fx, monkeypatch, budget):
    monkeypatch.setenv(PARALLEL, "1")
    plan, _ = await planned(fx, INDEPENDENT)
    limits = fx.mind.policy.budgets
    setattr(limits, budget, 1 if budget == "concurrent_tasks" else 2)
    await fx.mind.ideas.tick(fx.now)
    a, = fx.mind.dispatch()
    fx.mind.bound(a["id"], "A")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 1))
    setattr(limits, budget, 3)
    await fx.mind.ideas.tick(fx.now, schedule=False)
    assert not fx.mind.dispatch()
    await fx.mind.ideas.tick(fx.now)
    b, = fx.mind.dispatch()
    assert "test plan for S2" in b["body"] and "uses:" not in b["body"]
    assert fx.store.get(a["id"]).status == "dispatched"
    await fx.mind.ideas.tick(fx.now)
    assert [item["id"] for item in fx.mind.dispatch()] == [b["id"]]
    assert len(fx.store.intentions(types=[execution.TYPE])) == 2


@pytest.mark.parametrize("change", ["withdraw", "disable", "wrong", "swap", "reused", "failed", "blocked"])
async def test_adverse_or_stale_sibling_cannot_unlock_review(fx, monkeypatch, change):
    plan, a, b = await branches(fx, monkeypatch)
    fx.mind.bound(a["id"], "A")
    fx.mind.bound(b["id"], "A" if change == "reused" else "B")
    state = change if change in {"failed", "blocked"} else "done"
    second = fx.mind.outcomes.record(b["id"], status=state, summary=STANDALONE if state == "done" else "unavailable")
    if change == "withdraw":
        fx.commitments.update(fx.b["id"], status="cancelled")
    elif change == "disable":
        monkeypatch.delenv(PARALLEL)
    elif change == "wrong":
        fx.mind.outcomes.rate(second.id, "wrong")
    elif change == "swap":
        fx.store.update(second.id, hermes_ref="replacement")
    first = fx.mind.outcomes.record(a["id"], status="done", summary=ARTIFACT)
    assert first.status == "failed"
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 2))
    assert ARTIFACT not in card(fx, plan) and STANDALONE not in card(fx, plan)


@pytest.mark.parametrize("change", ["stale", "swapped", "wrong", "disabled"])
async def test_independent_review_checks_both_sealed_artifacts_again(fx, monkeypatch, change):
    plan, a, b = await branches(fx, monkeypatch)
    second = submit(fx, b, STANDALONE, receipt="B")
    first = submit(fx, a, ARTIFACT, receipt="A")
    assert first.status == second.status == "done"
    check = await pull(fx)
    if change == "wrong":
        fx.mind.outcomes.rate(second.id, "wrong")
    elif change == "stale":
        fx.store.update(second.id, hermes_ref="replaced")
    elif change == "disabled":
        monkeypatch.delenv(PARALLEL)
    else:
        fx.store.update(first.id, result_metadata=second.result_metadata)
    assert not fx.mind.dispatch()
    assert fx.store.get(check["id"]).status == "cancelled"
    assert ARTIFACT not in card(fx, plan)


async def test_parallel_flag_never_backfills_an_old_plan(fx, monkeypatch):
    monkeypatch.delenv(PARALLEL, raising=False)
    _, task = await planned(fx, INDEPENDENT)
    assert " + test_plan S2" not in task["body"]
    monkeypatch.setenv(PARALLEL, "1")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(types=[execution.TYPE])


@pytest.mark.parametrize("report", [
    INDEPENDENT + " -> draft S2", PAIR + " + draft S2", INDEPENDENT + " + draft S1",
    INDEPENDENT.replace("test_plan", "checklist"), INDEPENDENT.replace("test_plan", "send"),
    INDEPENDENT.replace("test_plan S2", "draft S4"), INDEPENDENT.replace("(S2)", "(unknown)"),
])
async def test_parallel_parser_rejects_ambiguous_or_unsupported_work(fx, monkeypatch, report):
    monkeypatch.setenv(PARALLEL, "1")
    await planned(fx, report)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(types=[execution.TYPE])


async def test_parallel_flag_keeps_arrow_dependencies(fx, monkeypatch):
    monkeypatch.setenv(PARALLEL, "1")
    plan, first = await pair(fx)
    second = await pull(fx)
    assert "uses:" in second["body"]
    assert "registration entry" in second["body"]
    assert first.status == "done" and ARTIFACT not in card(fx, plan)


async def test_branch_queued_after_first_completion_still_gets_no_hint(fx, monkeypatch):
    monkeypatch.setenv(PARALLEL, "1")
    plan, _ = await planned(fx, INDEPENDENT)
    fx.mind.policy.budgets.concurrent_tasks = 1
    await fx.mind.ideas.tick(fx.now)
    first, = fx.mind.dispatch()
    assert submit(fx, first, receipt="A").status == "done"
    second = await pull(fx)
    assert "registration entry" not in second["body"] and "uses:" not in second["body"]
    assert "dependencies" not in fx.store.get(second["id"]).context[execution.TYPE]
    assert submit(fx, second, STANDALONE, receipt="B").status == "done"
    assert submit(fx, await pull(fx), REVIEW, receipt="C").status == "done"
    assert ARTIFACT in card(fx, plan) and STANDALONE in card(fx, plan)


async def test_unrelated_active_work_in_same_project_blocks_the_sibling(fx, monkeypatch):
    monkeypatch.setenv(PARALLEL, "1")
    plan, _ = await planned(fx, INDEPENDENT)
    fx.mind.policy.budgets.concurrent_tasks = 1
    await fx.mind.ideas.tick(fx.now)
    first, = fx.mind.dispatch()
    fx.mind.bound(first["id"], "A")
    fx.mind.policy.budgets.concurrent_tasks = 3
    other, _ = fx.store.create_intention(
        kind="task", type=execution.TYPE, drive="duty", cls="owner", title="Other plan",
        recipient=OWNER, status="approved", decision="act", decision_reason="other project work",
        dedup_key=execution.key("other"), source_type=plan.type, source_id="other",
        context={execution.TYPE: {"project": plan.context["idea"]["project_key"]}},
        expires_at=plan.expires_at, created_at=fx.now)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 1))
    fx.store.transition(other.id, "cancelled", action="cancelled", at=fx.now)
    await fx.mind.ideas.tick(fx.now)
    assert fx.store.get_by_dedup_key(execution.key(plan.id, 1)).status == "approved"


async def test_injected_marker_does_not_enable_an_old_sealed_plan(fx, monkeypatch):
    monkeypatch.delenv(PARALLEL, raising=False)
    plan, _ = await planned(fx, INDEPENDENT)
    monkeypatch.setenv(PARALLEL, "1")
    plan.context["idea"]["project_parallel"] = 1
    fx.store.update(plan.id, context=plan.context)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(types=[execution.TYPE])
