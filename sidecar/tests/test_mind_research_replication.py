"""Ordinary goal formation, separate worker receipts, corroboration and correction."""
import json
from types import SimpleNamespace

import pytest

from colonymind.mind import research_plan, research_replication, research_review
from test_mind_drives_loop import DeliberationRouter, fx, idle  # noqa: F401
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_mind_research_plan import PROPOSAL, TOPIC

POLICY = "COLONYMIND_RESEARCH_REPLICATION"
QUESTION = "When did the registry record transfer of parcel 47?"
PRIMARY = "finding: 1913-05-17.\nevidence: https://deeds.example/files/47 | Volume 3, page 79\ngap: none"
SECOND = {"finding": "**1913-05-17**", "evidence": "Index 14 | Leaf 8", "gap": "none"}


async def first_two(fx, monkeypatch, *, limit=4, structured=False):
    monkeypatch.setenv(POLICY, "1")
    fx.mind.policy.budgets.goal_tasks = limit
    proposal = {**PROPOSAL, "goal": {"description": QUESTION, "tasks": 2}}
    fx.router = fx.mind.router = DeliberationRouter({TOPIC: proposal})
    fx.mind.add_interest(TOPIC)
    tick, = await idle(fx)
    goal = fx.store.get(tick["formed"][0]["id"])
    assert goal.kind == "goal" and goal.context["tasks"] == min(limit, 3)
    assert json.loads(goal.success_check) == {"kind": "steps_done", "count": min(limit, 3)}
    assert len(goal.context["plan"]) == min(limit, 3)
    assert all(item[research_review.EVIDENCE_VERSION] == 1 for item in goal.context["plan"])
    monkeypatch.delenv(POLICY)
    fx.restart()
    for index, summary in enumerate(("finding: inspect original index\nevidence: Bookshelf 45", PRIMARY)):
        fx.shift(minutes=2)
        tick, = await idle(fx)
        assert not tick["model_calls"]
        task, = fx.mind.dispatch()
        if index and limit > 2:
            assert QUESTION in task["body"] and "Bookshelf 45" in task["body"]
        receipt = f"kanban:research-{index}"
        fx.mind.bound(task["id"], receipt)
        if index and structured:
            result = dict(line.split(": ", 1) for line in summary.splitlines())
            summary = "An irrelevant worker summary."
        else:
            result = None
        row = fx.mind.outcomes.record(task["id"], status="done", hermes_ref=receipt, summary=summary, result=result)
        assert row.outcome == "done"
    return goal, row


async def replicate(fx, goal, receipt="kanban:independent"):
    fx.restart()
    fx.shift(minutes=2)
    tick, = await idle(fx)
    assert not tick["model_calls"]
    task, = fx.mind.dispatch()
    assert task["parent_goal_id"] == goal.id
    assert QUESTION in task["body"] and "Independently" in task["body"]
    for secret in ("1913-05-17", "deeds.example", "Bookshelf 45", "Volume 3", "quoted context"):
        assert secret not in task["body"]
    assert research_plan.replica(fx.store.get(task["id"]).context)
    fx.mind.bound(task["id"], receipt)
    return task["id"]


async def test_independent_answer_survives_restart_and_a_late_correction_wins(fx, monkeypatch):
    goal, claim = await first_two(fx, monkeypatch)
    verifier = await replicate(fx, goal)
    assert not fx.ledger.search_sources("1913-05-17", contact_id=OWNER, session_id="elsewhere")
    row = fx.mind.outcomes.record(verifier, status="done", hermes_ref="kanban:independent", result=SECOND)
    assert row.result_metadata["research_review"]["assessment"] == "corroborated"
    assert row.outcome == "done" and fx.mind.lessons.use_result(row) is None
    fx.restart()
    await idle(fx)
    closed = fx.store.get(goal.id)
    assert closed.outcome == "done" and not fx.mind.dispatch()
    review = closed.result_metadata["research_review"]
    assert review["replication"] == "corroborated" and review["accepted"][-2:] == [claim.id, verifier]
    assert research_plan.conclusion(goal.context["plan"], fx.store.goal_steps(goal.id)).id == claim.id
    hits = fx.ledger.search_sources("two reports agreed", contact_id=OWNER, session_id="elsewhere")
    assert any(claim.id in r["content"] and verifier in r["content"] for r in hits)
    fx.mind.outcomes.rate(claim.id, "wrong")
    assert fx.mind.goals.render(closed)["research_review"]["replication"] == "invalidated"
    assert research_plan.conclusion(goal.context["plan"], fx.store.goal_steps(goal.id)) is None
    assert fx.store.get(goal.id).result_metadata["research_review"] == review


async def test_only_checked_primary_fields_are_eligible_for_outreach(fx, monkeypatch):
    goal, claim = await first_two(fx, monkeypatch, structured=True)
    verifier = await replicate(fx, goal)
    fx.mind.faculties["outreach"] = True
    row = fx.mind.outcomes.record(verifier, status="done", result=SECOND)
    assert row.outcome == "done"
    fx.mind._tend_goals(fx.mind.clock())
    primary, = fx.mind._pending_findings(fx.mind.clock())
    assert primary.id == claim.id and primary.result == PRIMARY
    assert primary.result_metadata["worker_summary"] == "An irrelevant worker summary."
    replay = fx.mind.outcomes.record(verifier, status="done", hermes_ref="kanban:replayed")
    assert replay.hermes_ref == row.hermes_ref
    fx.mind.outcomes.rate(verifier, "wrong")
    assert not fx.mind._pending_findings(fx.mind.clock())


@pytest.mark.parametrize(("change", "expected"), [
    ({"finding": "1913-05-18", "verification": "agreed"}, "conflict"),
    ({"evidence": "https://www.deeds.example/other#1 | Other page"}, "same_source"),
    ({"evidence": "Index 14"}, "unresolved"),
    ({"evidence": "Bookshelf 45 | Leaf 6"}, "same_source"),
    ({"evidence": "deeds.example/alternate | Leaf 6"}, "same_source"),
    ({"evidence": "N/A | Leaf 6"}, "unresolved"),
    ({"evidence": "Index 14 | 1913-05-17"}, "unresolved"),
    ({"evidence": "Index 14 | <placeholder>"}, "unresolved"),
    ({"gap": "unknown"}, "unresolved"),
    ({"gap": "Conflicting records."}, "unresolved"),
    ({"evidence": "none"}, "unsupported"),
])
async def test_a_disagreement_or_no_distinct_evidence_cannot_finish_a_goal(fx, monkeypatch, change, expected):
    goal, _ = await first_two(fx, monkeypatch)
    verifier = await replicate(fx, goal)
    row = fx.mind.outcomes.record(verifier, status="done", result={**SECOND, **change})
    assert row.result_metadata["research_review"]["assessment"] == expected
    assert row.outcome == "failed" and not row.result_metadata["breaker"]["counted"]
    await idle(fx)
    assert fx.store.get(goal.id).outcome == "expired"
    review = fx.mind.goals.render(fx.store.get(goal.id))["research_review"]
    assert review["replication"] == (expected if expected != "unsupported" else "unresolved")
    assert not fx.mind.dispatch() and not research_plan.conclusion(goal.context["plan"], fx.store.goal_steps(goal.id))
    assert not fx.ledger.search_sources("1913-05-17", contact_id=OWNER, session_id="elsewhere")


@pytest.mark.parametrize("receipt", [None, "kanban:other"])
async def test_prior_task_receipt_or_assigned_reference_swap_is_not_a_new_run(fx, monkeypatch, receipt):
    goal, claim = await first_two(fx, monkeypatch)
    verifier = await replicate(fx, goal, claim.hermes_ref)
    row = fx.mind.outcomes.record(verifier, status="done", hermes_ref=receipt, result=SECOND)
    assert row.outcome == "failed" and row.result_metadata["research_review"]["assessment"] == "same_run"


async def test_correction_after_replication_dispatch_invalidates_report(fx, monkeypatch):
    goal, claim = await first_two(fx, monkeypatch)
    verifier = await replicate(fx, goal)
    fx.mind.outcomes.rate(claim.id, "wrong")
    row = fx.mind.outcomes.record(verifier, status="done", result=SECOND)
    assert row.outcome == "failed" and row.result_metadata["research_review"]["assessment"] == "prerequisite_lost"
    await idle(fx)
    assert fx.mind.goals.render(fx.store.get(goal.id))["research_review"]["replication"] == "invalidated"


async def test_budget_preserves_finished_work_without_asserting_verification(fx, monkeypatch):
    goal, _ = await first_two(fx, monkeypatch, limit=2)
    await idle(fx)
    closed = fx.store.get(goal.id)
    assert closed.outcome == "done" and not fx.mind.dispatch()
    assert closed.result_metadata["research_review"]["replication"] == "provisional"
    assert research_plan.conclusion(goal.context["plan"], fx.store.goal_steps(goal.id)) is None
    assert not fx.ledger.search_sources("1913-05-17", contact_id=OWNER, session_id="elsewhere")


@pytest.mark.parametrize(("a", "b", "expected"), [
    ("YES.", "Yes", "corroborated"),
    ("1 MW", "1 mW", "conflict"),
    ("-2.5", "2.5", "conflict"),
    ("3.1415", "31415", "conflict"),
])
def test_significant_answer_format_is_preserved(a, b, expected):
    source = SimpleNamespace(context={"research_replication": "claim"}, hermes_ref="kanban:a")
    first = research_review.Report(a, "Record A | line 5")
    second = research_review.Report(b, "Book B | p.14")
    assert research_replication.compare([source], first, second, "kanban:b") == expected
