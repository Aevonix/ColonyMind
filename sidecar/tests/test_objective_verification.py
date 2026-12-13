"""Distinguish external confirmation from a worker report or a native workflow receipt."""
from datetime import datetime, timedelta, timezone

import pytest

from colonymind.mind import objective_evidence as evidence
from colonymind.mind.outcomes import evaluate_check
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_mind_opinions import FINDING_CHECK, approach, attempt, fx, three_failures  # noqa: F401
from test_temporal_followups import ack, fixture as followup_fixture, match


@pytest.fixture(autouse=True)
def require_evidence(monkeypatch):
    monkeypatch.setenv("COLONYMIND_OBJECTIVE_VERIFICATION", "1")


@pytest.mark.parametrize("text", [
    "finding:", "finding: <what you found or made>", 'I omitted "finding"',
    '{"finding":null}', "finding: earlier\nfinding: unknown", "finding: none",
])
def test_empty_report_does_not_even_meet_the_output_contract(text):
    assert evaluate_check(FINDING_CHECK, summary=text) is False
    assert evaluate_check(FINDING_CHECK, summary="finding: the record arrived") is True


async def test_report_is_a_lead_not_a_preference_or_lesson(fx):
    await three_failures(fx)
    report = await attempt(fx, 4, "done", check=FINDING_CHECK, summary="finding: solved", verified="owner",
                           result={"objective": {"assessment": "confirmed"}, "verified": "check"})
    assert report.outcome == "done" and evidence.pending(report)
    assert report.result_metadata["objective"]["assessment"] == "reported"
    assert not fx.mind.lessons.use_result(report)
    assert approach(fx)["stance_class"] == "avoid"
    checked = await attempt(fx, 5, "done", check=FINDING_CHECK, by="owner", verified="owner",
                            summary="finding: owner checked the result")
    assert evidence.confirmed(checked)
    assert approach(fx)["stance_class"] == "prefer"
    assert not evidence.confirmed(fx.mind.outcomes.rate(checked.id, "wrong", by="owner"))


@pytest.mark.parametrize("resolver, outcome, expected", [
    ("owner", "done", "confirmed"), ("conversation", "done", "confirmed"),
    ("body", "done", "missing"), ("worker", "done", "missing"),
    ("owner", "obsolete", "contradicted"),
])
async def test_resolution_requires_independent_provenance(fx, resolver, outcome, expected):
    item = fx.commitments.create(OWNER, "Verify the return")
    fx.commitments.resolve(item["id"], outcome=outcome, resolved_by=resolver)
    check = {"kind": "commitment_resolved", "commitment_id": item["id"]}
    row = await attempt(fx, 1, "done", check=check, summary="I finished it")
    assert row.result_metadata["objective"]["assessment"] == expected
    assert evidence.confirmed(row) == (expected == "confirmed")
    assert (row.outcome == "failed") == (expected == "contradicted")
    if expected == "missing":
        assert row.verified == "none"
        assert fx.mind.lessons.use_result(row) is None
    if expected == "confirmed":
        assert fx.mind.lessons.use_result(row) == "win"


def test_exact_reply_observation_and_temporal_bounds(tmp_path):
    stamp, _, waits, _, _ = followup_fixture(tmp_path)
    ack(stamp, waits)
    point = datetime.fromtimestamp(stamp[0], timezone.utc)
    check = {"kind": "reply_recorded", "wait_id": "wait-one"}
    waits.apply_reply("wait-one", match(contact_id="elsewhere"))
    assert evaluate_check(check, followups=waits, now=point) is None
    waits.apply_reply("wait-one", match())
    assert evaluate_check(check, followups=waits, now=point) is True
    assert evaluate_check(check, followups=waits, now=point - timedelta(seconds=1)) is None


def _goal(fx, check):
    goal, _ = fx.store.create_intention(kind="goal", type="goal", title="Review records", drive="curiosity",
                                        cls="internal", status="approved", decision="act", decision_reason="test",
                                        dedup_key="goal:test", context={"tasks": 5}, success_check=check, created_at=fx.now)
    return goal


def _step(fx, goal, num, *, run=None):
    task, _ = fx.store.create_intention(kind="task", type="goal_step", title="Check record", drive="curiosity",
                                        cls="internal", status="approved", decision="act", decision_reason="test",
                                        dedup_key=f"step:{num}", parent_goal_id=goal.id, success_check=FINDING_CHECK,
                                        source_type="goal", source_id=goal.id, created_at=fx.now)
    ref = f"kanban:{num}"
    fx.mind.bound(task.id, ref)
    fx.shift(seconds=5)
    return fx.mind.outcomes.record(task.id, status="done", summary="finding: checked", hermes_ref=ref, run=run)


def _run(fx, ident):
    return {"id": ident, "status": "done", "outcome": "completed", "started_at": fx.now.isoformat(),
            "ended_at": (fx.now + timedelta(seconds=3)).isoformat()}


def test_plan_counts_native_completion_only_once_and_rechecks_owner_corrections(fx):
    goal = _goal(fx, {"kind": "steps_done", "count": 2})
    _step(fx, goal, 1)
    _step(fx, goal, 2, run=_run(fx, 11))
    _step(fx, goal, 3, run=_run(fx, 11))
    assert fx.mind.goals.render(goal)["steps_done"] == 1
    assert not fx.mind.goals.check(goal, evaluate=evaluate_check)
    final = _step(fx, goal, 4, run=_run(fx, 12))
    assert fx.mind.goals.check(goal, evaluate=evaluate_check)
    old = fx.mind.outcomes.record(final.id, status="done", hermes_ref="different")
    assert old.hermes_ref == final.hermes_ref
    fx.mind.outcomes.rate(final.id, "wrong", by="owner")
    assert not fx.restart().goals.check(goal, evaluate=evaluate_check)


def test_run_completion_cannot_verify_an_external_claim(fx):
    goal = _goal(fx, FINDING_CHECK)
    row = _step(fx, goal, 1, run=_run(fx, 11))
    assert fx.mind.goals.check(goal, evaluate=evaluate_check) is None
    fx.mind.outcomes.rate(row.id, "useful", by="owner")
    assert fx.mind.goals.check(goal, evaluate=evaluate_check) is True


@pytest.mark.parametrize("mutation", [
    {"id": True}, {"status": "blocked"}, {"outcome": "failed"},
    {"ended_at": "yesterday"}, {"started_at": "2000-01-01T00:00:00Z"},
])
def test_invalid_or_inconsistent_run_does_not_count(fx, mutation):
    goal = _goal(fx, {"kind": "steps_done", "count": 1})
    _step(fx, goal, 1, run=_run(fx, 1) | mutation)
    assert not fx.mind.goals.check(goal, evaluate=evaluate_check)


async def _pending_commitment(fx):
    item = fx.commitments.create(OWNER, "Check the invoice", due_at=(fx.now + timedelta(minutes=1)).isoformat())
    fx.shift(minutes=2)
    await fx.mind.tick(force=True)
    [payload] = fx.mind.dispatch()
    fx.mind.bound(payload["id"], "kanban:review")
    done = fx.mind.outcomes.record(payload["id"], status="done", hermes_ref="kanban:review", summary="I checked it")
    assert done.outcome == "done" and done.verified == "none"
    assert evidence.pending(done)
    assert fx.commitments.get(item["id"])["status"] == "overdue"
    [notice] = await fx.mind.outbox_ready()
    assert "awaiting verification" in notice["text"] and "I checked it" not in notice["text"]
    await fx.restart().tick(force=True)
    assert fx.mind.dispatch() == []
    return item, done


@pytest.mark.parametrize("change, expected", [
    ("owner", "confirmed"), ("conversation", "confirmed"), ("cancel", "contradicted"),
    ("new_schedule", "contradicted"), ("same_deadline_new_turn", "contradicted"),
    ("not_resolved", "missing"), ("body", "missing"),
])
async def test_late_proof_never_reissues_an_effect_or_crosses_schedules(fx, change, expected):
    item, done = await _pending_commitment(fx)
    if change == "new_schedule":
        fx.commitments.update(item["id"], due_at=(fx.now + timedelta(hours=1)).isoformat())
    if change == "same_deadline_new_turn":
        fx.commitments.update(item["id"], metadata={"reschedule": {"by": "conversation", "note": "turn-2"}})
    if change != "not_resolved":
        fx.commitments.resolve(item["id"], outcome="obsolete" if change == "cancel" else "done",
                               resolved_by=change if change in ("conversation", "body") else "owner")
    await fx.restart().tick(force=True)
    row = fx.store.get(done.id)
    assert row.dedup_key == done.dedup_key and row.hermes_ref == done.hermes_ref
    assert row.result_metadata["objective"]["assessment"] == expected
    assert evidence.confirmed(row) == (expected == "confirmed")
    assert evidence.pending(row) == (expected == "missing")
    assert fx.mind.dispatch() == []
    assert await fx.restart().outcomes.recheck(fx.now) == 0
    history = [entry.action for entry in fx.store.get_history(done.id) if entry.action.startswith("objective_")]
    assert history == ([] if expected == "missing" else ["objective_" + expected])


async def test_owner_correction_while_rechecking_wins(fx, monkeypatch):
    item, done = await _pending_commitment(fx)
    fx.commitments.resolve(item["id"], resolved_by="owner")

    async def correct_during_read(func, *args):
        fx.mind.outcomes.rate(done.id, "wrong")
        return func(*args)

    monkeypatch.setattr("colonymind.mind.outcomes.asyncio.to_thread", correct_during_read)
    assert await fx.mind.outcomes.recheck(fx.now) == 0
    row = fx.store.get(done.id)
    assert not evidence.confirmed(row) and row.verdict == "wrong"
    assert row.result_metadata["objective"]["assessment"] == "contradicted"
