"""Recovery is bounded to hints for already approved work and native binding receipts."""
from datetime import timedelta

import pytest
from httpx import ASGITransport, AsyncClient

from colonymind.commitments.work import CommitmentWork
from colonymind.mind.recovery import ACK_GRACE, BACKOFF, MAX_AGE, PAGE
from test_mind_loop import AUTH, OWNER, fx, pinned_clock  # noqa: F401


def approved(fx, name="one", *, status="approved", since=None, expires=None, **fields):
    item, _ = fx.store.create_intention(
        kind="task", type="research", title="not a credential", status=status,
        decision="act", cls="internal", drive="duty", decision_reason="test", dedup_key=name,
        created_at=since or fx.now, expires_at=expires or fx.now + timedelta(hours=1), **fields)
    return item


def worker_claim(fx, item):
    reservation = CommitmentWork(fx.commitments, clock=lambda: fx.now.timestamp(), lease_seconds=40)
    holder = dict(principal_id="user", contact_id=OWNER, session_id="session", task_id="task", turn_id="turn")
    result = reservation.operate(item["id"], operation="claim", **holder)
    assert result["accepted"]

    def operate(operation):
        return reservation.operate(item["id"], operation=operation, claim_id=result["claim_id"], **holder)

    return operate


def board(fx, item, **fields):
    task = dict(id="t_abc", intention_id=item.id, idempotency_key="mind:" + item.id, status="ready",
                assignee="colonymind-act", created_by="colonymind", created_at=fx.now.isoformat())
    return {"observed_at": fx.now.isoformat(), "body": {"dispatcher": True, "stale": False},
            "mind_tasks": [{**task, **fields}]}


def events(fx, row, action="dispatch_recovery"):
    return [e for e in fx.store.get_history(row.id) if e.action == action]


async def test_missing_pickup_bounded_and_idempotent_across_restart(fx):
    row = approved(fx)
    scheduler = fx.mind.recovery
    assert await scheduler.due(fx.now, fx.mind._blocked) == 0
    assert fx.mind.deadlines.defer_until == fx.now + ACK_GRACE
    fx.now += ACK_GRACE
    assert await scheduler.due(fx.now, fx.mind._blocked) == 1
    fx.restart()
    scheduler = fx.mind.recovery
    assert await scheduler.due(fx.now, fx.mind._blocked) == 0
    assert fx.mind.deadlines.defer_until == fx.now + BACKOFF
    fx.now += BACKOFF
    assert await scheduler.due(fx.now, fx.mind._blocked) == 1
    fx.now += BACKOFF
    assert await scheduler.due(fx.now, fx.mind._blocked) == 0
    assert {x.details["attempt"] for x in events(fx, row)} == {1, 2}
    assert [p["idempotency_key"] for p in fx.mind.dispatch()] == ["mind:" + row.id]
    assert len(fx.store.intentions(kind=["task"])) == 1


async def test_no_early_retry_for_old_unapproved_expired_or_bound(fx):
    old = fx.now - MAX_AGE - timedelta(seconds=5)
    rows = [approved(fx, "old", since=old), approved(fx, "expired", expires=fx.now),
            approved(fx, "bound"), approved(fx, "waiting", status="asked"),
            approved(fx, "blocked"), approved(fx, "failed", status="failed")]
    fx.mind.bound(rows[2].id, "t_bound")
    fx.store.update(rows[4].id, outcome="blocked")
    fx.now += ACK_GRACE
    assert await fx.mind.recovery.due(fx.now, fx.mind._blocked) == 0
    assert all(not events(fx, r) for r in rows)


async def test_a_renewed_lease_postpones_pickup_until_expiry(fx):
    item = fx.commitments.create(OWNER, "Check report", (fx.now - timedelta(seconds=10)).isoformat(),
                                 metadata={"obligor": "assistant"}, allow_overdue=True)
    await fx.mind.tick(force=True)
    [row] = fx.store.intentions(status=["approved"], kind=["task"])
    update = worker_claim(fx, item)
    fx.shift(seconds=25)
    assert update("renew")["accepted"]
    fx.restart()
    scheduler = fx.mind.recovery
    assert await scheduler.due(fx.now, fx.mind._blocked) == 0
    assert fx.mind.deadlines.defer_until == fx.now + timedelta(seconds=40)
    assert fx.mind.dispatch() == []
    fx.shift(seconds=40)
    assert await scheduler.due(fx.now, fx.mind._blocked) == 1
    assert [h.details["reason"] for h in events(fx, row)] == ["reservation_ended"]
    assert [p["id"] for p in fx.mind.dispatch()] == [row.id]
    fx.mind.bound(row.id, "t_bound")
    fx.now += BACKOFF
    assert await scheduler.due(fx.now, fx.mind._blocked) == 0


async def test_release_wakes_early_but_hold_cancels_reoffer(fx):
    item = fx.commitments.create(OWNER, "Check report", (fx.now - timedelta(seconds=5)).isoformat(),
                                 metadata={"obligor": "assistant"}, allow_overdue=True)
    await fx.mind.tick(force=True)
    [row] = fx.store.intentions(status=["approved"], kind=["task"])
    update = worker_claim(fx, item)
    fx.shift(seconds=1)
    assert update("release")["accepted"]
    scheduler = fx.mind.recovery
    assert await scheduler.due(fx.now, fx.mind._blocked) == 1
    fx.commitments.update(item["id"], clear_due_at=True)
    fx.now += BACKOFF
    assert await scheduler.due(fx.now, fx.mind._blocked) == 0
    assert fx.store.get(row.id).status == "cancelled"
    assert fx.mind.dispatch() == []


def test_lost_ack_rebinds_only_original_approved_row_and_never_settles_it(fx):
    row = approved(fx)
    scheduler = fx.mind.recovery
    receipt = board(fx, row)
    assert scheduler.reconcile(receipt, fx.now, fx.mind._blocked) == 1
    assert scheduler.reconcile(receipt, fx.now, fx.mind._blocked) == 0
    fx.restart()
    assert fx.mind.dispatch() == []
    current = fx.store.get(row.id)
    assert (current.status, current.hermes_ref, current.outcome) == ("dispatched", "t_abc", None)
    assert len(events(fx, row, "bound")) == 1
    assert len(fx.store.intentions(kind=["task"])) == 1


@pytest.mark.parametrize("changes", [
    {"status": "blocked"}, {"status": "archived"}, {"block_kind": "needs_input"},
    {"assignee": "owner"}, {"created_by": "operator"}, {"idempotency_key": "mind:another"},
    {"created_at": "invalid"}, {"created_at": "2020-01-01T00:00:00Z"},
])
def test_wrong_board_entry_is_not_binding_evidence(fx, changes):
    row = approved(fx)
    scheduler = fx.mind.recovery
    assert scheduler.reconcile(board(fx, row, **changes), fx.now, fx.mind._blocked) == 0
    assert fx.store.get(row.id).status == "approved"


def test_stale_partial_and_ambiguous_observations_do_not_create_or_release_work(fx):
    row = approved(fx)
    scheduler = fx.mind.recovery
    receipt = board(fx, row)
    for override in [
        {"body": {}}, {"observations": []}, {"body": {"stale": True, "dispatcher": True}},
        {"observed_at": (fx.now + timedelta(seconds=1)).isoformat()},
        {"observed_at": (fx.now - MAX_AGE - timedelta(seconds=1)).isoformat()},
        {"mind_tasks": receipt["mind_tasks"] * 2},
    ]:
        assert scheduler.reconcile({**receipt, **override}, fx.now, fx.mind._blocked) == 0
    fx.mind.bound(row.id, "t_confirmed")
    assert scheduler.reconcile(receipt, fx.now, fx.mind._blocked) == 0
    assert fx.store.get(row.id).hermes_ref == "t_confirmed"


def test_pages_do_not_starve_the_tail_or_offer_expired_rows(fx):
    before = fx.now - timedelta(minutes=1)
    approved(fx, "lapsed", since=before, expires=fx.now)
    expected = {approved(fx, str(index)).id for index in range(PAGE + 3)}
    # The expired row still gets checked for withdrawal, but never offered to a worker.
    first = fx.mind.dispatch()
    second = fx.mind.dispatch()
    assert len(first) == PAGE - 1 and len(second) == 4
    assert {r["id"] for r in first + second} == expected


async def test_regular_tick_reissues_only_a_pull_hint_and_keeps_the_original_key(fx):
    row = approved(fx)
    before = fx.store.readiness.changes
    fx.now += ACK_GRACE
    summary = await fx.mind.tick()
    assert summary["recovered_dispatches"] == 1 and fx.store.readiness.changes == before + 1
    [first] = fx.mind.dispatch()
    assert first["id"] == row.id
    fx.restart()
    assert (await fx.mind.tick())["recovered_dispatches"] == 0
    [again] = fx.mind.dispatch()
    assert again["idempotency_key"] == first["idempotency_key"]
    fx.mind.bound(row.id, "t_existing")
    fx.now += BACKOFF
    assert (await fx.mind.tick())["recovered_dispatches"] == 0 and not fx.mind.dispatch()


async def test_ack_recovery_requires_service_observation_and_works_once(fx):
    row = approved(fx)
    snapshot = board(fx, row)
    async with AsyncClient(transport=ASGITransport(app=fx.app()), base_url="http://test") as client:
        reply = await client.post("/v1/mind/observations", json=snapshot,
                                  headers={**AUTH, "X-ColonyMind-Session": "non-service"})
        assert reply.status_code in (200, 403) and fx.store.get(row.id).status == "approved"
        for _ in range(2):
            reply = await client.post("/v1/mind/observations", json=snapshot, headers=AUTH)
            assert reply.status_code == 200
    assert fx.store.get(row.id).status == "dispatched"
    assert len(events(fx, row, "bound")) == 1 and not fx.mind.dispatch()


def test_existing_or_stale_binding_cannot_be_reused(fx):
    attached, target = approved(fx), approved(fx, "another")
    fx.mind.bound(attached.id, "t_abc")
    fx.mind.observe(board(fx, target))
    assert fx.store.get(target.id).status == "approved"
    fx.mind.observe(board(fx, target, id="t_live", status="running"))
    assert fx.store.get(target.id).status == "approved"
    fx.mind.observe(board(fx, target, id="t_live", status="running",
                          started_at=fx.now.isoformat(), run={"id": 1, "ended_at": None}))
    assert fx.store.get(target.id).hermes_ref == "t_live"
