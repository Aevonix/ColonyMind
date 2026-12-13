"""Bounded corrections and fresh owner-only planning after an input arrives."""
from datetime import timedelta
import json

import pytest

from colonymind.mind import project_execution as execution
from colonymind.secrets.vault import Vault
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, PLAN, fx, planned, submit  # noqa: F401
from test_project_sequence import (BASIS, INDEPENDENT, PAIR, PARALLEL, REVIEW, SECOND, STANDALONE,
                                   branches, card, pull, review, sequence_on)  # noqa: F401

FLAG = "COLONYMIND_PROJECT_REPAIR"
CAUTION = "Provisional private drafts. Check the facts against the source records before use."
CONCERN = (REVIEW.replace("consistent", "concern").replace("Both checks address double counting.",
           "The selected claim assumes an unavailable duplicate."))
REPLACEMENT = ("result: Revised totals integrity test\ntest: Sum each invoice total independently.\n"
               "expected: Each invoice contributes exactly once.\n" + BASIS)
RECHECK = REVIEW.replace("Load a duplicate invoice", "Sum each invoice total")


@pytest.fixture(autouse=True)
def repair_on(monkeypatch):
    monkeypatch.setenv(FLAG, "1")


async def challenged(fx, monkeypatch, *, choice="part 2", report=CONCERN):
    plan, a, b = await branches(fx, monkeypatch)
    first = submit(fx, a, ARTIFACT, receipt="A")
    second = submit(fx, b, STANDALONE, receipt="B")
    task = await pull(fx)
    assert "repair: part 1" in task["body"] and "repair: await S1" in task["body"]
    text = report if choice is None else report + "\nrepair: " + choice
    check = submit(fx, task, text, receipt="C")
    return plan, first, second, check


async def test_one_rewrite_and_fresh_review_survive_restart(fx, monkeypatch):
    plan, first, second, check = await challenged(fx, monkeypatch)
    assert check.status == "done"
    original = card(fx, plan)
    assert "needs a decision" in original and STANDALONE not in original and CAUTION not in original
    task = await pull(fx, hours=2)
    assert "Load a duplicate invoice" in task["body"] and "test plan for S2" in task["body"]
    assert "uses:" not in task["body"] and "registration entry" not in task["body"]
    assert "unavailable duplicate" not in task["body"] and "Choose a batch" not in task["body"]
    edited = submit(fx, task, REPLACEMENT, receipt="D")
    assert edited.status == "done" and card(fx, plan) == original
    task = await pull(fx, hours=2)
    assert "stand on its own" in task["body"] and "registration entry" in task["body"]
    assert "Sum each invoice total" in task["body"] and "Load a duplicate" not in task["body"]
    assert "repair:" not in task["body"] and "unavailable duplicate" not in task["body"]
    reviewed = submit(fx, task, RECHECK, receipt="E")
    assert reviewed.status == "done"
    for row, count in [(first, 0), (second, 0), (check, 2), (edited, 3), (reviewed, 4)]:
        binding = row.context[execution.TYPE]
        assert len(binding.get("dependencies", [])) == count
        assert row.expires_at == plan.expires_at
        record = json.dumps(row.context) + json.dumps(row.result_metadata) + row.result
        assert "invoice" not in record.lower() and "duplicate" not in record.lower()
    packet = card(fx, plan)
    assert REPLACEMENT in packet and ARTIFACT in packet and STANDALONE not in packet
    assert packet.index(CAUTION) < packet.index(ARTIFACT)
    assert "Load a duplicate invoice" not in packet and "unavailable duplicate" not in packet
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    monkeypatch.delenv(FLAG)
    assert card(fx, plan) == packet
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(kind=["message"])
    assert len(fx.store.intentions(types=[execution.TYPE])) == 5
    assert all(fx.commitments.get(item["id"])["status"] == "pending" for item in (fx.a, fx.b))


async def test_replan_once_after_explicit_missing_input(fx, monkeypatch):
    plan, _, _, check = await challenged(fx, monkeypatch, choice="await S2")
    assert check.status == "done"
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    fx.commitments.update(fx.b["id"], description=fx.b["description"] + " for the annual register")
    fx.shift(hours=2)
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    assert task["type"] == "grounded_offer"
    assert "annual register" in task["body"]
    assert "next_private: checklist S1 + test_plan S2" in task["body"]
    assert "unavailable duplicate" not in task["body"] and "Load a duplicate" not in task["body"]
    assert card(fx, plan) == PLAN.splitlines()[0]
    resumed = submit(fx, task, INDEPENDENT, receipt="new-plan")
    a, b = await resumed_tasks(fx, resumed)
    assert "annual register" in b["body"] and "annual register" in a["body"]
    def fresh(report):
        return report.replace("basis S2: invoice totals", "basis S2: annual register")

    assert "For basis S2" in a["body"]
    assert submit(fx, a, fresh(ARTIFACT), receipt="D").status == "done"
    assert submit(fx, b, fresh(REPLACEMENT), receipt="E").status == "done"
    challenge = await pull(fx)
    assert "repair:" not in challenge["body"]
    assert submit(fx, challenge, fresh(RECHECK), receipt="F").status == "done"
    assert fresh(REPLACEMENT) in card(fx, resumed)
    assert card(fx, resumed).index(CAUTION) < card(fx, resumed).index(fresh(ARTIFACT))
    assert resumed.expires_at == plan.expires_at
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.intentions(kind=["message"])
    assert all(fx.commitments.get(item["id"])["status"] == "pending" for item in (fx.a, fx.b))
    assert fx.router.calls == 1
    fx.mind.outcomes.rate(check.id, "wrong")
    assert not fx.mind.ideas.valid(resumed) and fresh(REPLACEMENT) not in card(fx, resumed)


async def resumed_tasks(fx, resumed):
    await fx.mind.ideas.tick(fx.now)
    by_id = {t["id"]: t for t in fx.mind.dispatch()}
    assert len(by_id) == 2
    return [by_id[fx.store.get_by_dedup_key(execution.key(resumed.id, i)).id] for i in range(2)]


async def test_dependent_second_rewrite_still_requires_first_claim(fx):
    plan, first, second, challenge = await review(fx)
    assert "repair: part 2" in challenge["body"] and "repair: part 1" not in challenge["body"]
    assert submit(fx, challenge, CONCERN + "\nrepair: part 2", receipt="C").status == "done"
    task = await pull(fx, hours=2)
    assert "uses:" in task["body"] and "registration entry" in task["body"]
    changed = REPLACEMENT + "\nuses: registration entry"
    assert submit(fx, task, changed, receipt="D").status == "done"
    assert submit(fx, await pull(fx), RECHECK, receipt="E").status == "done"
    assert changed in card(fx, plan) and SECOND not in card(fx, plan)
    fx.mind.outcomes.rate(second.id, "wrong")
    assert card(fx, plan) == PLAN.splitlines()[0]


async def test_cannot_replace_a_prerequisite_on_which_the_other_part_relies(fx):
    plan, _, _, task = await review(fx)
    assert submit(fx, task, CONCERN + "\nrepair: part 1", receipt="C").status == "failed"
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and ARTIFACT not in card(fx, plan)


async def test_independent_first_replacement_and_new_review_order(fx, monkeypatch):
    plan, _, _, _ = await challenged(fx, monkeypatch, choice="part 1")
    task = await pull(fx, hours=2)
    assert "checklist for S1" in task["body"] and "Load a duplicate" not in task["body"]
    revised = ARTIFACT.replace("Match each recorded invoice", "Link every unique invoice")
    assert submit(fx, task, revised, receipt="D").status == "done"
    task = await pull(fx)
    assert task["body"].index("Link every unique") < task["body"].index("Load a duplicate")
    final = REVIEW.replace("Match each recorded invoice", "Link every unique invoice")
    assert submit(fx, task, final, receipt="E").status == "done"
    assert revised in card(fx, plan) and STANDALONE in card(fx, plan)


@pytest.mark.parametrize("option", ["part 3", "part 1 + part 2", "await S4", "send", "part 2\nrepair: part 1"])
async def test_closed_set_of_interventions(fx, monkeypatch, option):
    plan, _, _, check = await challenged(fx, monkeypatch, choice=option)
    assert check.status == "failed"
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and ARTIFACT not in card(fx, plan)


async def test_consistency_cannot_open_a_rewrite(fx, monkeypatch):
    plan, _, _, check = await challenged(fx, monkeypatch, report=REVIEW)
    assert check.status == "failed"
    assert STANDALONE not in card(fx, plan)


async def test_owner_only_concern_no_retry(fx, monkeypatch):
    plan, _, _, check = await challenged(fx, monkeypatch, choice=None)
    assert check.status == "done" and "needs a decision" in card(fx, plan)
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


@pytest.mark.parametrize("failure", ["unchanged", "title", "move", "reuse", "case", "withdraw", "changed"])
async def test_never_recheck_unearned_replacement(fx, monkeypatch, failure):
    plan, first, _, _ = await challenged(fx, monkeypatch)
    task = await pull(fx, hours=2)
    report = REPLACEMENT
    if failure == "unchanged":
        report = STANDALONE
    elif failure == "title":
        report = STANDALONE.replace("Totals integrity", "New totals integrity")
    elif failure == "move":
        report = REPLACEMENT.replace("Each invoice contributes exactly once.", "Load a duplicate invoice")
    elif failure == "case":
        report = STANDALONE.replace("Load a duplicate invoice", "LOAD-A-DUPLICATE, INVOICE")
    elif failure == "withdraw":
        fx.commitments.update(fx.b["id"], status="cancelled")
    elif failure == "changed":
        fx.mind.outcomes.rate(first.id, "wrong")
    edited = submit(fx, task, report, receipt="C" if failure == "reuse" else "D")
    assert edited.status == "failed" and REPLACEMENT not in card(fx, plan)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and not fx.store.get_by_dedup_key(execution.key(plan.id, 4))


@pytest.mark.parametrize("failure", ["stale", "unchanged_field", "reuse", "wrong", "disabled", "repeat", "concern"])
async def test_second_review_is_independent_and_terminal(fx, monkeypatch, failure):
    plan, _, _, initial_review = await challenged(fx, monkeypatch)
    assert submit(fx, await pull(fx, hours=2), REPLACEMENT, receipt="D").status == "done"
    task = await pull(fx)
    report = RECHECK
    if failure == "stale":
        report = REVIEW
    elif failure == "unchanged_field":
        report = RECHECK.replace("Sum each invoice total", "Each invoice contributes")
    elif failure == "wrong":
        fx.mind.outcomes.rate(initial_review.id, "wrong")
    elif failure == "disabled":
        monkeypatch.delenv(FLAG)
    elif failure in {"repeat", "concern"}:
        report = RECHECK.replace("consistent", "concern")
        if failure == "repeat":
            report += "\nrepair: part 2"
    final = submit(fx, task, report, receipt="D" if failure == "reuse" else "E")
    assert final.status == ("done" if failure == "concern" else "failed")
    assert REPLACEMENT not in card(fx, plan)
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and len(fx.store.intentions(types=[execution.TYPE])) == 5


@pytest.mark.parametrize("fault", ["cancel", "replace", "reschedule", "metadata", "different", "revoked",
                                    "owner", "invalid_link", "expire", "tools", "disabled", "whitespace"])
async def test_replan_only_after_an_eligible_append_to_the_named_source(fx, monkeypatch, fault):
    plan, first, _, _ = await challenged(fx, monkeypatch, choice="await S2")
    fx.commitments.update(fx.b["id"], description=fx.b["description"] + " for the annual register")
    if fault == "cancel":
        fx.commitments.update(fx.b["id"], status="cancelled")
    elif fault == "replace":
        fx.commitments.update(fx.b["id"], description="Review another Orchid invoice")
    elif fault == "reschedule":
        fx.commitments.update(fx.b["id"], due_at=(fx.now + timedelta(days=6)).isoformat())
    elif fault == "metadata":
        fx.commitments.update(fx.b["id"], metadata={"kind": "notice"})
    elif fault == "different":
        fx.commitments.update(fx.a["id"], description=fx.a["description"] + " also supplied")
    elif fault == "revoked":
        fx.mind.outcomes.rate(first.id, "wrong")
    elif fault == "owner":
        fx.mind.outcomes.rate(plan.id, "dismissed")
    elif fault == "invalid_link":
        fx.commitments.update(fx.b["id"], description=fx.b["description"] + " [project: Different]")
    elif fault == "expire":
        fx.shift(days=7)
    elif fault == "tools":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif fault == "disabled":
        monkeypatch.delenv(FLAG)
    elif fault == "whitespace":
        fx.commitments.update(fx.b["id"], description=fx.b["description"] + "  ...")
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 3))
    assert not fx.mind.dispatch()


@pytest.mark.parametrize("fault", ["scope", "receipt", "stale", "wrong", "disable", "refreshed"])
async def test_resumed_plan_still_bound_to_original_request(fx, monkeypatch, fault):
    plan, _, _, check = await challenged(fx, monkeypatch, choice="await S2")
    fx.commitments.update(fx.b["id"], description=fx.b["description"] + " for the annual register")
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    if fault == "stale":
        fx.commitments.update(fx.b["id"], description=fx.b["description"] + " revised again")
    elif fault == "wrong":
        fx.mind.outcomes.rate(check.id, "not_useful")
    elif fault == "disable":
        monkeypatch.delenv(FLAG)
    elif fault == "refreshed":
        fx.store.update(check.id, hermes_ref="another")
    receipt = "B" if fault == "receipt" else "new-plan"
    result = INDEPENDENT.replace("test_plan", "draft") if fault == "scope" else INDEPENDENT
    submit(fx, task, result, receipt=receipt)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch() and len(fx.store.intentions(types=["grounded_offer"])) == 2


@pytest.mark.parametrize("choice", ["part 2", "await S2"])
async def test_deferral_preserves_one_key_and_never_replays_on_idle_tick(fx, monkeypatch, choice):
    plan, _, _, _ = await challenged(fx, monkeypatch, choice=choice)
    if choice.startswith("await"):
        fx.commitments.update(fx.b["id"], description=fx.b["description"] + " for the annual register")
    fx.mind.policy.budgets.tasks_per_hour = 4
    await fx.mind.ideas.tick(fx.now)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 3))
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now, schedule=False)
    assert not fx.store.get_by_dedup_key(execution.key(plan.id, 3))
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    await fx.mind.ideas.tick(fx.now)
    assert [t["id"] for t in fx.mind.dispatch()] == [task["id"]]
    assert fx.store.get(task["id"]).expires_at == plan.expires_at


async def test_flag_never_backfills_old_reviews(fx, monkeypatch):
    monkeypatch.delenv(FLAG)
    plan, a, b = await branches(fx, monkeypatch)
    monkeypatch.setenv(FLAG, "1")
    submit(fx, a, ARTIFACT, receipt="A")
    submit(fx, b, STANDALONE, receipt="B")
    task = await pull(fx)
    assert "repair:" not in task["body"]
    assert submit(fx, task, CONCERN + "\nrepair: part 2", receipt="C").status == "failed"
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


@pytest.mark.parametrize("stage", ["part", "review"])
async def test_replan_cannot_recycle_only_the_original_evidence(fx, monkeypatch, stage):
    await challenged(fx, monkeypatch, choice="await S2")
    fx.commitments.update(fx.b["id"], description=fx.b["description"] + " for the annual register")
    fx.shift(hours=2)
    await fx.mind.ideas.tick(fx.now)
    task, = fx.mind.dispatch()
    resumed = submit(fx, task, INDEPENDENT, receipt="new-plan")
    a, b = await resumed_tasks(fx, resumed)
    fresh = ARTIFACT.replace("basis S2: invoice totals", "basis S2: annual register")
    revised = REPLACEMENT.replace("basis S2: invoice totals", "basis S2: annual register")
    assert submit(fx, a, fresh, receipt="D").status == "done"
    if stage == "part":
        failed = submit(fx, b, REPLACEMENT, receipt="E")
    else:
        assert submit(fx, b, revised, receipt="E").status == "done"
        failed = submit(fx, await pull(fx), RECHECK, receipt="F")
    assert failed.status == "failed" and failed.result_metadata[execution.TYPE]["assessment"] == "citation"
    assert fresh not in card(fx, resumed)
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


async def test_unchallenged_pair_keeps_original_presentation(fx, monkeypatch):
    plan, _, _, _ = await challenged(fx, monkeypatch, choice=None, report=REVIEW)
    assert STANDALONE in card(fx, plan) and CAUTION not in card(fx, plan)


async def test_false_factual_approval_is_still_labeled_provisional(fx, monkeypatch):
    plan, _, _, _ = await challenged(fx, monkeypatch)
    invented = REPLACEMENT.replace("Sum each invoice total independently.", "Assume the sample has 99 invoices.")
    check = RECHECK.replace("Sum each invoice total", "Assume the sample has 99 invoices")
    assert submit(fx, await pull(fx, hours=2), invented, receipt="D").status == "done"
    assert submit(fx, await pull(fx), check, receipt="E").status == "done"
    packet = card(fx, plan)
    assert packet.index(CAUTION) < packet.index(invented)
