"""Real commitment stores and loop. No network, dispatch or real clock changes."""
from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from colonymind.commitments.work import CommitmentWork
from colonymind.mind.deadlines import Deadlines
from test_mind_loop import OWNER, TARGET, fx, pinned_clock  # noqa: F401


def schedule(fx, *, seconds=120, **metadata):
    return fx.commitments.create(OWNER, "Check the report", (fx.now + timedelta(seconds=seconds)).isoformat(),
                                 source_type="cognition", metadata=metadata, allow_overdue=True)


def claim(fx, row):
    work = CommitmentWork(fx.commitments, clock=lambda: fx.now.timestamp(), lease_seconds=90)
    return work.operate(row["id"], operation="claim", contact_id=OWNER, principal_id="worker",
                        session_id="session", task_id="task", turn_id="turn")


async def test_existing_worker_defers_duplicate_until_lease_expires_even_on_restart(fx):
    row = schedule(fx, seconds=-5, obligor="assistant")
    assert claim(fx, row)["accepted"]
    for _ in range(2):
        result = await fx.mind.tick(force=True)
        assert not result["formed"] and not fx.mind.dispatch()
        assert fx.mind.deadlines.defer_until == fx.now + timedelta(seconds=90)
        fx.restart()
    fx.shift(seconds=90)
    assert [x["type"] for x in (await fx.mind.tick(force=True))["formed"]] == ["commitment_overdue"]
    fx.restart()
    assert not (await fx.mind.tick(force=True))["formed"]
    assert len(fx.mind.dispatch()) == 1


async def test_claim_after_approval_blocks_pickup_but_does_not_consume_it(fx):
    row = schedule(fx, seconds=-10, obligor="assistant")
    assert (await fx.mind.tick(force=True))["formed"]
    assert claim(fx, row)["accepted"]
    assert fx.mind.dispatch() == []
    fx.shift(seconds=91)
    assert len(fx.mind.dispatch()) == 1


async def test_old_warning_and_due_item_behind_a_full_feed(fx):
    old = schedule(fx)
    warning = schedule(fx, seconds=600, lead_minutes=9)
    for index in range(510):
        fx.commitments.create(OWNER, f"Undated {index}")
    fx.shift(seconds=125)
    tick = await fx.mind.tick(force=True)
    assert tick["overdue_flipped"] == 1
    assert fx.commitments.get(old["id"])["status"] == "overdue"
    assert fx.commitments.get(warning["id"])["status"] == "pending"
    assert {x["type"] for x in tick["formed"]} == {"commitment_due_soon", "commitment_reminder"}
    assert not (await fx.restart().tick(force=True))["formed"]


async def test_saved_concern_cannot_resurrect_a_held_or_cancelled_task(fx):
    row = schedule(fx, seconds=-5, obligor="assistant")
    claim(fx, row)
    assert not (await fx.mind.tick(force=True))["formed"]
    fx.commitments.update(row["id"], clear_due_at=True)
    fx.shift(seconds=120)
    assert not (await fx.restart().tick(force=True))["formed"]
    fx.commitments.update(row["id"], status="cancelled")
    assert not (await fx.restart().tick(force=True))["formed"]
    assert not fx.mind.dispatch()


async def test_rescheduled_to_another_overdue_time_replaces_old_unsent_message(fx):
    row = schedule(fx, seconds=-60)
    assert (await fx.mind.tick(force=True))["formed"]
    fx.commitments.update(row["id"], due_at=(fx.now - timedelta(seconds=15)).isoformat())
    assert not await fx.mind.outbox_ready()
    assert len((await fx.mind.tick(force=True))["formed"]) == 1
    assert len(await fx.mind.outbox_ready()) == 1


async def test_grace_rearmed_from_sent_receipt_on_restart(fx):
    schedule(fx, lead_minutes=5)
    await fx.mind.tick(force=True)
    [warning] = await fx.mind.outbox_ready()
    fx.mind.outbox.sending(warning["id"], target=TARGET)
    sent = fx.mind.outbox.sent(warning["id"], result="sent")
    fx.shift(minutes=3)
    assert not (await fx.restart().tick(force=True))["formed"]
    assert fx.mind.deadlines.defer_until == sent.completed_at + fx.mind.heads_up_grace
    fx.now = fx.mind.deadlines.defer_until
    assert [item["type"] for item in (await fx.mind.tick(force=True))["formed"]] == ["commitment_reminder"]


async def test_boundary_crossed_inside_a_tick_and_no_repeated_deadline(fx):
    schedule(fx)
    before = fx.now
    fx.shift(seconds=124)
    deadlines = Deadlines(fx.commitments)
    await asyncio.wait_for(deadlines.wait(asyncio.Event(), 60, before, lambda: fx.now), timeout=2)
    assert deadlines.wakes == 1 and deadlines.last_lag_s == 4
    await deadlines.wait(asyncio.Event(), .02, fx.now, lambda: fx.now)
    assert deadlines.wakes == 1


async def test_edit_in_worker_rearms_idle_loop_and_stop_unsubscribes(fx):
    row = schedule(fx)
    loop = asyncio.get_running_loop()
    start, origin = loop.time(), fx.now
    fx.mind.clock = lambda: origin + timedelta(seconds=loop.time() - start)
    fx.mind.interval = 60
    task = fx.mind.start()
    try:
        async def wait_until(predicate):
            while not predicate():
                assert not task.done()
                await asyncio.sleep(.01)

        await asyncio.wait_for(wait_until(lambda: fx.mind.ticks == 1 and not fx.mind._lock.locked()), 3)
        deadline = fx.mind.clock() + timedelta(seconds=.25)
        await asyncio.to_thread(fx.commitments.update, row["id"], due_at=deadline.isoformat())
        await asyncio.wait_for(wait_until(lambda: fx.mind.ticks >= 2 and not fx.mind._lock.locked()), 3)
        assert fx.mind.last_tick_at >= deadline
        assert fx.commitments.get(row["id"])["status"] == "overdue"
        await asyncio.sleep(.1)
        assert fx.mind.ticks == 2 and fx.mind.deadlines.wakes == 1
    finally:
        await fx.mind.stop()
    assert task.done() and not fx.commitments._deadline_listeners


@pytest.mark.parametrize("change", [{"clear_due_at": True}, {"status": "cancelled"}])
async def test_disarmed_while_waiting_preserves_manual_wake(fx, change):
    row = schedule(fx, seconds=1)
    deadlines = Deadlines(fx.commitments)
    unsubscribe = deadlines.listen(lambda: fx.now)
    wake = asyncio.Event()
    waiting = asyncio.create_task(deadlines.wait(wake, 60, fx.now, lambda: fx.now))
    try:
        await asyncio.sleep(.02)
        await asyncio.to_thread(fx.commitments.update, row["id"], **change)
        fx.shift(seconds=2)
        await asyncio.sleep(.05)
        assert not waiting.done()
        wake.set()
        await asyncio.wait_for(waiting, 1)
        assert deadlines.wakes == 0
    finally:
        unsubscribe()
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)


async def test_past_import_wakes_once_and_seen_edits_do_not_wake_again(fx):
    deadlines = fx.mind.deadlines
    unsubscribe = deadlines.listen(lambda: fx.now)
    try:
        deadlines.begin()
        await asyncio.to_thread(schedule, fx, seconds=-1)
        await asyncio.wait_for(deadlines.wait(asyncio.Event(), 60, fx.now, lambda: fx.now), timeout=2)
        assert deadlines.wakes == 1
        assert len((await fx.mind.tick(force=True))["formed"]) == 1
        await deadlines.wait(asyncio.Event(), .03, fx.now, lambda: fx.now)
        assert deadlines.wakes == 1
    finally:
        unsubscribe()


async def test_quiet_hours_stale_body_and_off_are_still_enforced(fx):
    schedule(fx, seconds=60)
    fx.shift(minutes=8)
    assert (await fx.mind.tick())["skipped"] == "body stale"
    assert not fx.mind.dispatch()
    fx.mind.quiet = (0, 1439)
    assert len((await fx.mind.tick())["formed"]) == 1
    assert not await fx.mind.outbox_ready()
    fx.mind.off()
    assert (await fx.mind.tick())["skipped"] == "off"
    assert not await fx.mind.outbox_ready()


def test_extra_page_rotates_even_if_earlier_rows_remain_open(fx):
    items = [schedule(fx, seconds=-n) for n in range(1, 135)]
    base = [{"id": f"unrelated-{n}"} for n in range(500)]
    pages = [fx.mind.deadlines.supplement(base, fx.now)[500:] for _ in range(3)]
    assert [len(page) for page in pages] == [128, 6, 128]
    assert {r["id"] for page in pages[:2] for r in page} == {r["id"] for r in items}
    assert pages[0] == pages[2]
