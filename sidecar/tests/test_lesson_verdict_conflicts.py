"""Contradictory reports about one owner message are not verified feedback."""

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from colonymind.memory import learning
from colonymind.mind.lessons import Lessons, served_key
from test_learning_lessons import _claim, log_rows
from test_mind_lessons import admit, embedder  # noqa: F401
from test_mind_lessons_night import OWNER, add, judged, label, make, night, prefetch
from test_mind_skills import skill_dirs, sync, uses

CONFIG = {
    "quiet_hours": "",
    "faculties": {
        "lessons": True,
        "skills": True,
        "learning": True,
        "work_records": True,
        "consolidation": False,
    },
}
QUESTION = "What channel letter and order code should I use for this chat order?"
MIXED = "The channel letter is correct but the order code digits are wrong."
QUOTES = {
    "right": "The channel letter is correct",
    "wrong": "the order code digits are wrong",
}
CORRECTION = "That's still wrong. For the order code, put the digits before the channel letter."


def mixed(prompt, signs):
    return [judged(prompt, MIXED, QUOTES[sign], sign) for sign in signs]


@pytest.mark.asyncio
@pytest.mark.usefixtures("embedder")
@pytest.mark.parametrize("first", ["right", "wrong"])
async def test_conflicting_turn_cannot_promote_reinforce_or_change_work(tmp_path, monkeypatch, first):
    second = "wrong" if first == "right" else "right"

    def answer(prompt):
        return {
            "verdicts": mixed(prompt, [first, second, first, second]),
            "ops": [add([label(prompt, MIXED)], quote=QUOTES["right"], topic="letters")],
        }

    fx = make(tmp_path, monkeypatch, answer, config=CONFIG)
    try:
        prior = admit(fx, lineage=())
        uses(fx, prior.id, wins=2, losses=0)
        assert [prior.id] == await prefetch(fx, QUESTION, "mixed")
        _claim(fx, "claim:code", "C32")
        with closing(fx.ledger._connect()) as db, db:
            learning.record_served(
                db,
                session_id="mixed",
                served=served_key(QUESTION),
                store="claim",
                item_ids=["claim:code"],
            )
        fx.turn(
            "ask",
            OWNER,
            "mixed",
            QUESTION,
            "The channel letter is C and the order code is C32.",
        )
        fx.shift(minutes=1)
        fx.turn("mixed-feedback", OWNER, "mixed", MIXED)
        hand = AsyncMock()
        monkeypatch.setattr("colonymind.hands.runtime.owner_verdict", hand)
        result = await night(fx)
        assert result["errors"] == []
        assert result["counts"]["lesson_verdicts_conflicted"] == 1
        assert result["counts"]["lesson_ops_rejected"] == 1
        hand.assert_not_awaited()
        assert fx.mind.lessons.tally(fx.now)[prior.id] == {
            "applied": 3,
            "uses": 2,
            "wins": 2,
            "losses": 0,
        }
        assert [item.id for item in fx.mind.lessons.all()] == [prior.id]
        assert not skill_dirs(fx)
        with closing(fx.ledger._connect()) as db:
            assert (
                db.execute("SELECT result FROM learning_uses WHERE item_id='claim:code'").fetchone()[0]
                == "unjudged"
            )
            assert not db.execute("SELECT useful FROM learning_items WHERE item_id='claim:code'").fetchone()
        [audit] = [r for r in log_rows(fx, store="lesson", action="rejected") if r["stage"] == "verdict"]
        assert audit["refs"] == ["turn:mixed-feedback"] and MIXED not in str(audit)
    finally:
        fx.store.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("embedder")
@pytest.mark.parametrize("operation", ["retire", "supersede"])
@pytest.mark.parametrize("last_first", [False, True])
async def test_independent_last_correction_removes_promoted_advice(
    tmp_path, monkeypatch, operation, last_first
):
    def answer(prompt):
        verdicts = mixed(prompt, ["right", "wrong"])
        verdicts.append(judged(prompt, CORRECTION, CORRECTION, "wrong"))
        if last_first:
            verdicts.reverse()
        op = add(
            [label(prompt, CORRECTION)],
            op=operation,
            lesson_id=prior.id,
            quote=CORRECTION,
            content="Put the digits before the channel letter.",
        )
        return {"verdicts": verdicts, "ops": [op]}

    fx = make(tmp_path, monkeypatch, answer, config=CONFIG)
    try:
        prior = admit(fx, lineage=())
        uses(fx, prior.id, wins=3, losses=0)
        assert sync(fx)["written"]
        assert await prefetch(fx, QUESTION, "same") == [prior.id]
        fx.turn("request", OWNER, "same", QUESTION, "Use C32.")
        fx.shift(minutes=1)
        assert await prefetch(fx, MIXED, "same") == [prior.id]
        fx.turn("partial", OWNER, "same", MIXED, "The order code should be C23.")
        fx.shift(minutes=1)
        fx.ledger.record_source(
            "last",
            contact_id=OWNER,
            session_id="same",
            derive_claims=False,
            messages=[{"role": "user", "content": CORRECTION}],
            occurred_at=fx.now.isoformat(),
        )
        result = await night(fx)
        assert not result["errors"]
        counts = fx.mind.lessons.tally(fx.now)[prior.id]
        assert counts == {"applied": 5, "uses": 4, "wins": 3, "losses": 1}
        assert not skill_dirs(fx) and not fx.mind.skills.owned()
        assert result["counts"]["skills_removed"] == 1
        assert fx.mind.lessons.get(prior.id).status == ("retired" if operation == "retire" else "superseded")
        if operation == "supersede":
            [replacement] = fx.mind.lessons.served()
            assert replacement.supersedes == prior.id and replacement.evidence == ["turn:last"]
            assert replacement.id not in fx.mind.lessons.tally(fx.now)
        else:
            assert not fx.mind.lessons.served()
    finally:
        fx.store.close()


def test_repeated_reports_count_once_and_only_valid_quotes_can_conflict():
    packet = {"owner": {"t1": {"turn_id": "v1", "after_work": True, "text": MIXED}}}
    yes = {"turn": "t1", "quote": QUOTES["right"], "work_was": "right"}
    fabricated = {"turn": "t1", "quote": "fabricated correction", "work_was": "wrong"}
    counts = []
    judged = Lessons._verdicts([yes, fabricated, yes], packet, SimpleNamespace(count=counts.append))
    assert judged == {"t1": "right"} and "ambiguous_verdicts" not in packet
    assert counts == ["lesson_verdicts_rejected"]
