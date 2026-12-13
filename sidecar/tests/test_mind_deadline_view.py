"""Owner deadline readout over real commitment, receipt, identity and authority stores."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
from threading import get_ident
from types import SimpleNamespace

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest

from onekey import KEY
from colonymind.api.credentials import CredentialTable
from colonymind.api.middleware import ApiKeyMiddleware
from colonymind.api.routers import mind as router
from colonymind.commitments.store import CommitmentStore
from colonymind.commitments.work import CommitmentWork
from colonymind.initiatives.store import InitiativeStore
from colonymind.mind import deadline_view, drives
from colonymind.turns.idempotency import TurnIdempotencyLedger

NOW = datetime(2040, 2, 1, 13, tzinfo=timezone.utc)
URL = "/v1/mind/deadlines"
HEADER = "X-ColonyMind-Session"


def _turn(mind, session="direct", person="owner", *, role="user", scope="person"):
    mind.ledger.record_source(f"turn-{session}-{person}", contact_id=person, session_id=session,
                              messages=[{"role": role, "content": "private history"}], scope=scope)


@pytest.fixture
def mind(tmp_path, monkeypatch):
    monkeypatch.setenv("COLONYMIND_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("COLONYMIND_HOME", str(tmp_path))
    monkeypatch.setenv("COLONYMIND_OWNER_PERSON_ID", "owner")
    system = SimpleNamespace(owner_id="owner", enabled=True, clock=lambda: NOW, body_stale=lambda now: False,
                             faculties={"people": True}, state_dir=tmp_path, store=InitiativeStore(tmp_path),
                             ledger=TurnIdempotencyLedger(tmp_path / "turn-idempotency.db"),
                             commitments=CommitmentStore(tmp_path / "commitments.db"))
    monkeypatch.setattr(router, "_mind", system)
    _turn(system)
    try:
        yield system
    finally:
        system.store.close()


@pytest.fixture
def app():
    table = CredentialTable.from_config({
        "api-key": {"contacts": "all", "owner": ["sms", "companion"]},
        "relay": {"contacts": "all", "owner": ["companion"], "access": ["manage", "read"],
                  "sha256": hashlib.sha256(b"relay-fixture").hexdigest()},
    })
    api = FastAPI()
    api.add_middleware(ApiKeyMiddleware, api_key=KEY, credentials=table)
    api.include_router(router.router)
    return api


async def _get(app, *, key=KEY, sessions=("direct",), **kwargs):
    headers = [("Authorization", f"Bearer {key}"), *((HEADER, s) for s in sessions)]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.request("GET", URL, headers=headers, **kwargs)


def _add(mind, minutes, description="review", **metadata):
    due = (NOW + timedelta(minutes=minutes)).astimezone(timezone(timedelta(hours=-5)))
    return mind.commitments.create("owner", description, due.isoformat(), source_context="hidden evidence",
                                   metadata={"obligor": "assistant", **metadata})


@pytest.mark.asyncio
async def test_owner_window_utc_warnings_titles_and_read_only(mind, app, monkeypatch):
    old = _add(mind, -1, "\n  first\t\u202eline\x00\nhidden details", content="hidden body")
    _add(mind, 0, "x" * 512)
    _add(mind, 10, "Soon", lead_minutes=10)
    _add(mind, 30, "Later", lead_minutes=25)
    mind.commitments.create("owner", "No date")
    thread = get_ident()
    original = mind.commitments.deadline_window

    def off_loop(*args, **kwargs):
        assert get_ident() != thread
        return original(*args, **kwargs)

    monkeypatch.setattr(mind.commitments, "deadline_window", off_loop)
    response = await _get(app)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["as_of"] == "2040-02-01T13:00:00Z" and body["enabled"]
    assert body["next_deadline_at"] == "2040-02-01T13:05:00Z"
    assert not body["more_overdue"] and not body["more_upcoming"]
    first, second = body["overdue"]
    assert first == {"title": "first line", "state": "overdue", "due_at": "2040-02-01T12:59:00Z",
                     "heads_up_at": None, "receipt": "unknown", "receipt_at": None,
                     "work_claim": "unknown", "observed_at": None}
    assert len(second["title"]) == 100 and second["state"] == "overdue"
    assert [r["state"] for r in body["upcoming"]] == ["heads_up", "upcoming"]
    assert body["upcoming"][0]["heads_up_at"] == body["as_of"]
    assert not any(s in response.text for s in ("hidden", old["id"], "No date", "private history"))
    assert mind.commitments.get(old["id"])["status"] == "pending"
    assert not mind.store.intentions()
    with closing(mind.commitments._connect()) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='commitment_work'").fetchone()


@pytest.mark.asyncio
async def test_unknown_guest_mixed_checkpoint_unattributed_and_group_sessions_refused(mind, app):
    _turn(mind, "guest", "visitor")
    _turn(mind, "mixed")
    _turn(mind, "mixed", "visitor")
    _turn(mind, "agent", role="assistant")
    _turn(mind, "summary", scope="session")
    _turn(mind, "room")
    with closing(mind.ledger._connect()) as db, db:
        db.execute("INSERT INTO group_chat_sessions VALUES ('team','room')")
    for session in ("guest", "mixed", "agent", "summary", "room", "unknown", "x" * 513):
        assert (await _get(app, sessions=(session,))).status_code == 403
    assert (await _get(app)).status_code == 200


@pytest.mark.asyncio
async def test_no_selector_or_relay_bypass(mind, app):
    assert (await _get(app, key="bad-key")).status_code == 401
    for args in ({"key": "relay-fixture"}, {"sessions": ()}, {"sessions": ("direct", "direct")},
                 {"params": {"viewer": "owner"}}, {"json": {"session": "guest"}}):
        assert (await _get(app, **args)).status_code == 403
    mind.owner_id = "another-owner"
    assert (await _get(app)).status_code == 403


@pytest.mark.asyncio
async def test_hand_with_owner_history_cannot_read_even_after_retirement(mind, app):
    from colonymind.hands import sessions
    from colonymind.hands.store import HandsStore
    from test_hands_permits import EPOCH, seed
    store = app.state.hands_store = HandsStore(mind.state_dir / "hands.db")
    await store.connect()
    try:
        await seed(store)
        await sessions.register(store, "direct", "h-000000000001", parent_session="owner-session", epoch=EPOCH)
        await sessions.retire(store, "direct")
        response = await _get(app)
        assert response.status_code == 403 and response.json()["detail"]["code"] == "hand_session_refused"
    finally:
        await store.close()


def test_pages_independently_bounded_and_clock_sampled_once(mind):
    for minutes in range(1, 13):
        _add(mind, minutes, f"up-{minutes}")
        _add(mind, -minutes, f"late-{minutes}")
    mind.body_stale = lambda now: True
    mind.clock = iter([NOW]).__next__
    view = deadline_view.snapshot(mind)
    assert not view["enabled"] and view["more_upcoming"] and view["more_overdue"]
    assert [r["title"] for r in view["upcoming"]] == [f"up-{n}" for n in range(1, 11)]
    assert [r["title"] for r in view["overdue"]] == [f"late-{n}" for n in range(12, 2, -1)]


def test_work_claims_are_observations_only(mind):
    expected = {"held": -1, "released": -2, "expired": -3, "future": 1}
    for label, minutes in expected.items():
        item = _add(mind, -4, label)
        worker = CommitmentWork(mind.commitments, clock=lambda: (NOW + timedelta(minutes=minutes)).timestamp())
        params = dict(principal_id="adapter", contact_id="owner", session_id="hidden-session",
                      task_id="hidden-task", turn_id="hidden-turn")
        claimed = worker.operate(item["id"], operation="claim", **params)
        if label == "released":
            worker.operate(item["id"], operation="release", claim_id=claimed["claim_id"], **params)
    rows = deadline_view.snapshot(mind)["overdue"]
    assert "hidden" not in json.dumps(rows)
    assert len(rows) == 4
    for row in rows:
        assert row["receipt"] == "unknown" and row["receipt_at"] is None
        if row["title"] == "future":
            assert row["work_claim"] == "unknown" and row["observed_at"] is None
        else:
            assert row["work_claim"] == row["title"]
            assert row["observed_at"] == f"2040-02-01T12:{60 + expected[row['title']]}:00Z"


@pytest.mark.asyncio
async def test_invalidated_source_cannot_establish_session(mind, app):
    with closing(mind.ledger._connect()) as db, db:
        db.execute("INSERT INTO source_attribution_invalidations VALUES ('turn-direct-owner','other','op')")
    assert (await _get(app)).status_code == 403


@pytest.mark.asyncio
async def test_unavailable_store_is_not_an_empty_schedule(mind, app, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("hidden database details")
    monkeypatch.setattr(mind.commitments, "deadline_window", broken)
    response = await _get(app)
    assert response.status_code == 503 and "hidden" not in response.text


def _issued(mind, item, *, warning=False, former=False, issued=True, at=NOW - timedelta(minutes=2)):
    due = datetime.fromisoformat(item["due_at"])
    if warning:
        candidate = drives.heads_up_candidate(item, drives.heads_up_at(item, due), due, NOW)
    else:
        candidate = drives.commitment_candidate(item, due, NOW, owner_id=mind.owner_id)
    key = drives.former_keys(candidate)[0] if former else candidate.dedup_key
    row, _ = mind.store.create_intention(
        kind=candidate.kind, type=candidate.type, title="hidden initiative", drive="duty", cls="internal",
        decision="act", status="approved", decision_reason="hidden reason", dedup_key=key,
        due_at=due, created_at=NOW - timedelta(minutes=3), source_type="commitment", source_id=item["id"],
        context={"text": "hidden context"})
    if issued:
        status, action = ("sending", "sending") if warning else ("dispatched", "bound")
        mind.store.transition(row.id, status, action=action, at=at, hermes_ref="hidden ref",
                              details={"payload": "hidden report"})
    return row.id


def test_receipts_distinguish_issue_waiting_stale_verified_and_unknown(mind):
    _issued(mind, _add(mind, -5, "claimed"))
    _issued(mind, _add(mind, -5, "queued"), issued=False)
    _issued(mind, _add(mind, -5, "legacy"), former=True)
    _issued(mind, _add(mind, -5, "future"), at=NOW + timedelta(seconds=1))
    expired = _issued(mind, _add(mind, -5, "expired"))
    mind.store.update(expired, expires_at=NOW)
    for label, verified in (("reported", "none"), ("verified", "check")):
        ident = _issued(mind, _add(mind, -5, label))
        mind.store.transition(ident, "done", action="outcome_done", outcome="done", verified=verified,
                              at=NOW, completed_at=NOW, result="hidden conclusion")
    blocked = _issued(mind, _add(mind, -5, "blocked"))
    mind.store.update(blocked, outcome="blocked")
    _issued(mind, _add(mind, 5, "warning", lead_minutes=10), warning=True)
    view = deadline_view.snapshot(mind)
    assert "hidden" not in json.dumps(view)
    assert {r["title"]: (r["receipt"], r["receipt_at"]) for r in view["overdue"] + view["upcoming"]} == {
        "claimed": ("issued", "2040-02-01T12:58:00Z"), "queued": ("waiting", "2040-02-01T12:57:00Z"),
        "legacy": ("issued", "2040-02-01T12:58:00Z"), "future": ("unknown", None),
        "reported": ("unknown", None), "verified": ("settled", view["as_of"]),
        "expired": ("stale", view["as_of"]), "blocked": ("waiting", "2040-02-01T12:58:00Z"),
        "warning": ("issued", "2040-02-01T12:58:00Z")}


def test_changed_schedule_cannot_inherit_an_old_dispatch_or_warning(mind):
    earlier = _add(mind, -5)
    _issued(mind, earlier)
    mind.commitments.update(earlier["id"], due_at=(NOW - timedelta(minutes=4)).isoformat())
    item = _add(mind, 5, lead_minutes=10)
    _issued(mind, item, warning=True)
    mind.clock = lambda: NOW + timedelta(minutes=5)
    view = deadline_view.snapshot(mind)
    assert not view["upcoming"] and view["next_deadline_at"] is None
    assert [r["receipt"] for r in view["overdue"]] == ["unknown", "unknown"]


def test_missing_initiative_store_retains_deadlines_without_inventing_receipts(mind, monkeypatch):
    _issued(mind, _add(mind, -5))
    path = mind.state_dir / "missing.db"
    monkeypatch.setattr(mind.store, "_db_path", path)
    row, = deadline_view.snapshot(mind)["overdue"]
    assert row["receipt"] == "unknown" and row["receipt_at"] is None
    assert not path.exists()


def test_startup_does_not_invent_heartbeat_and_future_pull_is_not_evidence(mind):
    view = deadline_view.snapshot(mind)
    assert view["enabled"] and view["last_pull_at"] is None
    mind.last_pull_at = NOW + timedelta(microseconds=1)
    assert deadline_view.snapshot(mind)["last_pull_at"] is None
    mind.last_pull_at = (NOW - timedelta(seconds=2)).astimezone(timezone(timedelta(hours=-8)))
    mind.enabled = False
    view = deadline_view.snapshot(mind)
    assert view["last_pull_at"] == "2040-02-01T12:59:58Z" and not view["enabled"]


def test_failure_requires_matching_outcome_and_past_terminal_time(mind):
    cases = {
        "native": {"failed_at": NOW, "verified": "hermes_failure"},
        "terminal": {"completed_at": NOW},
        "missing": {},
        "mismatch": {"failed_at": NOW, "outcome": "done"},
        "before": {"failed_at": NOW - timedelta(minutes=4)},
        "future": {"failed_at": NOW + timedelta(seconds=1), "completed_at": NOW},
    }
    for label, fields in cases.items():
        ident = _issued(mind, _add(mind, -5, label))
        mind.store.transition(ident, "failed", action="outcome_failed", at=NOW, failed_reason="hidden diagnostic",
                              **{"outcome": "failed", **fields})
    view = deadline_view.snapshot(mind)
    assert "hidden" not in json.dumps(view)
    assert {item["title"]: (item["receipt"], item["receipt_at"]) for item in view["overdue"]} == {
        name: ("failed", view["as_of"]) if name in {"native", "terminal"} else ("unknown", None)
        for name in cases}


def test_outbox_send_is_visible_without_claiming_work_was_verified(mind):
    from colonymind.mind.outbox import Outbox

    item = _add(mind, -8, kind="deliverable", content="hidden body")
    ident = _issued(mind, item, issued=False)
    outbox = Outbox(mind.store, owner_id=mind.owner_id, clock=mind.clock)
    outbox.sending(ident, target="test:owner")
    sent = outbox.sent(ident, result="sent", hermes_ref="hidden reference")
    assert sent.verified == "none"
    view = deadline_view.snapshot(mind)
    [entry] = view["overdue"]
    assert (entry["receipt"], entry["receipt_at"]) == ("sent", view["as_of"])
    assert "hidden" not in json.dumps(view)
    # Inconsistent timestamps or absent routing evidence cannot attest a handoff.
    mind.store.update(ident, completed_at=NOW - timedelta(seconds=1))
    assert deadline_view.snapshot(mind)["overdue"][0]["receipt"] == "unknown"
    mind.store.update(ident, completed_at=NOW, hermes_ref=None)
    assert deadline_view.snapshot(mind)["overdue"][0]["receipt"] == "unknown"


@pytest.mark.parametrize("assessment, verdict", [
    ("contradicted", None), ("missing", None), ("reported", None), ("confirmed", "wrong"),
])
def test_negative_or_incomplete_check_is_never_settled(mind, assessment, verdict):
    ident = _issued(mind, _add(mind, -5))
    mind.store.transition(ident, "done", action="outcome_done", outcome="done", verified="check",
                          at=NOW, completed_at=NOW, verdict=verdict,
                          result_metadata={"objective": {"assessment": assessment}})
    view = deadline_view.snapshot(mind)
    assert view["overdue"][0]["receipt"] == "unknown"
