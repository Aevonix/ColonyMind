"""Persistent deadline selection, mutation hints and atomic overdue transitions."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest

from colonymind.commitments.store import CommitmentStore
from colonymind.memory import curated
from colonymind.turns import TurnIdempotencyLedger


NOW = datetime(2035, 11, 4, 6, 30, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("colonymind.commitments.store.now_utc", lambda: NOW - timedelta(days=1))
    return CommitmentStore(tmp_path / "commitments.db")


def stamp(minutes):
    return (NOW + timedelta(minutes=minutes)).isoformat()


def test_deadline_windows_survive_restart_and_apply_exclusions_before_limit(store, tmp_path):
    oldest = store.create("owner", "Earlier", stamp(-10))
    assert store.mark_overdue(oldest, NOW)
    warning = store.create("owner", "Warn early", stamp(30), metadata={"lead_minutes": 35})
    high = store.create("owner", "High", stamp(0), priority=90)
    low = store.create("owner", "Low", stamp(0), priority=10)
    with closing(sqlite3.connect(tmp_path / "commitments.db")) as db:
        db.executemany(
            "INSERT INTO commitments (id, person_id, description, made_at) VALUES (?, 'owner', 'Other', ?)",
            [(f"undated-{i}", stamp(-1)) for i in range(550)],
        )
        db.commit()

    reopened = CommitmentStore(tmp_path / "commitments.db")
    assert reopened.list(limit=1)["commitments"][0]["due_at"] is None
    assert reopened.deadline_window(NOW) == [store.get(oldest["id"]), warning, high, low]
    assert reopened.deadline_window(NOW, limit=1, offset=1) == [warning]
    assert reopened.deadline_window(NOW, exclude_ids=[oldest["id"], warning["id"]], limit=1) == [high]
    assert reopened.deadline_window(NOW, pending_only=True, due_only=True) == [high, low]
    assert reopened.upcoming_deadlines(NOW) == [warning]
    assert reopened.next_deadline(NOW) == NOW + timedelta(minutes=30)


def test_warning_and_due_edges_are_distinct_in_utc(store):
    row = store.create("owner", "Cross offset", "2035-11-04T01:30:00-05:00", metadata={
        "heads_up_at": "2035-11-04T01:30:00-04:00", "lead_minutes": 10,
    })
    warning = NOW - timedelta(hours=1)
    before = warning - timedelta(microseconds=1)
    assert row["due_at"] == stamp(0)
    assert store.next_deadline(before) == warning
    assert store.deadline_window(before) == []
    assert store.deadline_window(warning) == [row]
    assert store.deadline_window(warning, due_only=True) == []
    assert store.next_deadline(warning) == NOW
    assert store.deadline_window(NOW.replace(tzinfo=None), due_only=True) == [row]
    assert store.next_deadline(NOW) is None
    assert store.upcoming_deadlines(NOW) == []


def test_earliest_warning_is_independent_of_due_order(store):
    first = store.create("owner", "Due first", stamp(20))
    later = store.create("owner", "Warn first", stamp(90), metadata={"lead_minutes": 85})
    assert store.upcoming_deadlines(NOW, limit=1) == [first]
    assert store.upcoming_deadlines(NOW, limit=1, offset=1) == [later]
    assert store.next_deadline(NOW) == NOW + timedelta(minutes=5)
    assert store.next_deadline(NOW + timedelta(minutes=5)) == NOW + timedelta(minutes=20)
    store.update(first["id"], status="cancelled")
    assert store.next_deadline(NOW + timedelta(minutes=5)) == NOW + timedelta(minutes=90)
    store.resolve(later["id"])
    assert store.next_deadline(NOW) is None
    assert store.deadline_window(NOW + timedelta(days=1)) == []


@pytest.mark.parametrize("metadata", [
    {"heads_up_at": "not-a-date"}, {"heads_up_at": stamp(10)}, {"heads_up_at": 1e300},
    {"lead_minutes": True}, {"lead_minutes": "inf"}, {"lead_minutes": -1},
])
def test_bad_warnings_and_legacy_dates_do_not_break_the_next_valid_deadline(store, tmp_path, metadata):
    bad = store.create("owner", "Legacy", stamp(1))
    with closing(sqlite3.connect(tmp_path / "commitments.db")) as db:
        db.execute("UPDATE commitments SET due_at='invalid' WHERE id=?", (bad["id"],))
        db.commit()
    good = store.create("owner", "Valid", stamp(10), metadata=metadata)
    assert store.next_deadline(NOW) == NOW + timedelta(minutes=10)
    assert store.upcoming_deadlines(NOW) == [good]
    assert store.deadline_window(NOW) == []
    assert store.deadline_window(NOW + timedelta(minutes=10)) == [good]


def test_forgotten_source_cannot_fill_page_or_wake_or_flip(store, tmp_path):
    ledger = TurnIdempotencyLedger(tmp_path / "turn-idempotency.db")
    ledger.record_source("source", contact_id="owner", session_id="session",
                         messages=[{"role": "user", "content": "File the report."}], derive_claims=False)
    forgotten = store.create("owner", "Report", stamp(1), metadata={"source_turn": "source"})
    visible = store.create("owner", "Other", stamp(2))
    assert store.next_deadline(NOW) == NOW + timedelta(minutes=1)
    curated.forget_sources(ledger, "owner", source_ids=["source"])
    assert store.next_deadline(NOW) == NOW + timedelta(minutes=2)
    assert store.upcoming_deadlines(NOW, limit=1) == [visible]
    later = NOW + timedelta(minutes=5)
    assert store.deadline_window(later, limit=1) == [visible]
    assert not store.mark_overdue(forgotten, later)


def test_listener_after_commit_is_reentrant_isolated_and_unsubscribable(store):
    seen = []

    def faulty(row):
        row["metadata"].clear()
        raise RuntimeError("listener failed")

    def record(row):
        # A synchronous callback can re-read without waiting on its own transaction.
        seen.append((row, store.get(row["id"])))

    unsubscribe_faulty = store.subscribe_deadlines(faulty)
    unsubscribe = store.subscribe_deadlines(record)
    store.create("owner", "Undated")
    item = store.create("owner", "Deliver", stamp(15), metadata={"lead_minutes": 5})
    duplicate = store.create("owner", "Deliver", stamp(10), dedupe=True)
    assert duplicate["deduped"]
    store.update(item["id"], priority=10, metadata={"unrelated": "value"})
    assert seen == [(item, item)]
    moved = store.update(item["id"], metadata={"lead_minutes": 20})
    due = store.update(item["id"], due_at=stamp(-1))
    assert store.mark_overdue(due, NOW)
    cleared = store.update(item["id"], clear_due_at=True)
    reopened = store.update(item["id"], due_at=stamp(5))
    closed = store.resolve(item["id"])
    assert [a for a, b in seen] == [item, moved, due, cleared, reopened, closed]
    assert all(a == b for a, b in seen)
    unsubscribe()
    unsubscribe()
    unsubscribe_faulty()
    store.create("owner", "After unsubscribe", stamp(0))
    assert len(seen) == 6


def test_stale_sweep_does_not_override_edits_or_settlement(store):
    item = store.create("owner", "Reschedule", stamp(0))
    assert not store.mark_overdue(item, NOW - timedelta(microseconds=1))
    moved = store.update(item["id"], due_at=stamp(60))
    assert not store.mark_overdue(item, NOW)
    assert store.get(item["id"]) == moved
    later = NOW + timedelta(hours=1)
    edited = store.update(item["id"], description="Edited")
    assert not store.mark_overdue(moved, later)
    store.resolve(item["id"])
    assert not store.mark_overdue(edited, later)
    assert store.get(item["id"])["status"] == "fulfilled"


def test_two_writers_can_only_claim_one_overdue_transition(store, tmp_path):
    row = store.create("owner", "Concurrent", stamp(0))
    other = CommitmentStore(tmp_path / "commitments.db")
    barrier = Barrier(2)

    def mark(writer):
        barrier.wait(timeout=5)
        return writer.mark_overdue(row, NOW)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(mark, [store, other])) == [False, True]
    assert not store.mark_overdue(row, NOW)
    assert store.get(row["id"])["status"] == "overdue"
