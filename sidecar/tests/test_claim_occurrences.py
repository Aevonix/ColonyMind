"""Owner recall can reinforce a claim only once for the captured answer it informed."""
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from colonymind.api.routers.host import _learning_served
from colonymind.memory import learning
from test_learning_lessons import LEARNING
from test_mind_consolidate import OWNER, Fixture
from test_mind_lessons_night import judged, make, night

QUESTION = "Where is my office?"
RIGHT = "Yes, that office location is correct."
WRONG = "That is wrong. I moved to room 17."
ANSWER = "Your office is in room 4."


def report(prompt):
    return {"ops": [], "verdicts": [judged(prompt, text, text, mark) for text, mark in
                                   [(RIGHT, "right"), (WRONG, "wrong")] if text in prompt]}


@pytest.fixture
async def history(tmp_path, monkeypatch):
    monkeypatch.setenv(learning.FLAG, "1")
    fx = make(tmp_path, monkeypatch, report, config=LEARNING)
    try:
        fx.now = datetime.now(UTC)
        claim = await fx.fact("seed", OWNER, "inventory", "My office is room 4.", "room 4",
                              predicate="office_location")
        fx.shift(days=learning.COLD_AFTER_DAYS + 3)
        monkeypatch.setattr(learning, "time", SimpleNamespace(time=lambda: fx.now.timestamp()))
        with closing(fx.ledger._connect()) as conn, conn:
            assert learning.sweep_claims(conn) == 1
            assert learning.cold_ids(conn, "claim", [claim]) == {claim}
        yield fx, claim
    finally:
        fx.store.close()


def serve(fx, claim, turn_id):
    body = SimpleNamespace(context=SimpleNamespace(session_id="orders", turn_id=turn_id,
                                                   metadata={"owner_private_turn": True}))
    _learning_served(fx.ledger, QUESTION, body, [{"history_anchor": {"claim_id": claim}}])


def state(fx, claim):
    with closing(fx.ledger._connect()) as conn:
        tier = conn.execute("SELECT tier,useful FROM learning_items WHERE store='claim' AND item_id=?", (claim,)).fetchone()
        outcomes = [r[0] for r in conn.execute("SELECT result FROM learning_uses WHERE item_id=? ORDER BY at,rowid",
                                               (claim,))]
    return tuple(tier), outcomes


@pytest.mark.parametrize("captured", [True, False])
async def test_delayed_or_absent_capture_cannot_borrow_previous_praise(history, captured):
    fx, claim = history
    fx.turn("previous", OWNER, "orders", QUESTION, ANSWER)
    fx.shift(seconds=1)
    fx.turn("previous-review", OWNER, "orders", RIGHT)
    fx.shift(seconds=1)
    serve(fx, claim, "requested")
    if captured:
        fx.shift(minutes=1)
        fx.turn("requested", OWNER, "orders", QUESTION, ANSWER)
        fx.shift(seconds=1)
        fx.turn("correction", OWNER, "orders", WRONG)
    assert not (await night(fx))["errors"]
    assert state(fx, claim) == (("cold", 0), ["wrong" if captured else None])


@pytest.mark.parametrize("first,late", [("ask", None), (None, "ask"), (None, None), ("ask", "ask")])
async def test_late_retry_after_restart_cannot_reinforce_again(history, first, late):
    fx, claim = history
    serve(fx, claim, first)
    fx.turn("ask", OWNER, "orders", QUESTION, ANSWER)
    fx.shift(seconds=1)
    fx.turn("praise", OWNER, "orders", RIGHT)
    assert not (await night(fx))["errors"]
    assert state(fx, claim) == (("warm", 1), ["useful"])
    reopened = Fixture(fx.state, config=LEARNING, router=fx.router, at=fx.now)
    try:
        serve(reopened, claim, late)
        reopened.turn("later", OWNER, "orders", "Please continue.")
        assert not (await night(reopened))["errors"]
        item, results = state(reopened, claim)
        assert item == ("warm", 1)
        assert results.count("useful") == 1
        assert set(results) <= {"useful", "duplicate"}
    finally:
        reopened.store.close()


async def test_independent_confirmation_revives_a_claim_after_a_miss(history):
    fx, claim = history
    serve(fx, claim, "first")
    fx.turn("first", OWNER, "orders", QUESTION, ANSWER)
    fx.shift(seconds=1)
    fx.turn("error", OWNER, "orders", WRONG)
    fx.shift(seconds=1)
    serve(fx, claim, "retry")
    fx.shift(minutes=1)
    fx.turn("retry", OWNER, "orders", QUESTION, ANSWER)
    fx.shift(seconds=1)
    fx.turn("confirmed", OWNER, "orders", RIGHT)
    assert not (await night(fx))["errors"]
    assert state(fx, claim) == (("warm", 1), ["wrong", "useful"])
