"""Continue bounded reviews without repeating a successful owner session revision."""
from collections import Counter
from datetime import timedelta
import re

import pytest

from colonymind.memory import curated
from colonymind.mind.lessons import FIRST_LOOK, LESSON_SESSIONS, WATERMARK
from colonymind.mind.lesson_queue import PENDING
from test_mind_consolidate import Fixture, OWNER
from test_mind_lessons_night import LessonRouter, NOON, judged
from test_work_verdicts import VERDICT, setup


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", OWNER)
    monkeypatch.setenv("COLONYMIND_SOURCE_CLAIMS", "off")
    monkeypatch.setenv("COLONYMIND_STATE_DIR", str(tmp_path))
    fx = Fixture(tmp_path, at=NOON, config={"faculties": {"consolidation": False, "lessons": True}},
                 router=LessonRouter())
    yield fx
    fx.store.close()


def add(fx, start, end, *, tied=False):
    for i in range(start, end):
        for j in (0, 1):
            fx.turn(f"record-{i}-{j}", OWNER, f"queue-{i}", f"Question {i} part {j}", f"Reply {i} part {j}",
                    at=fx.now + timedelta(seconds=j))
        if not tied:
            fx.shift(minutes=1)
    fx.shift(minutes=1)


async def review(fx):
    fx.shift(days=1)
    fx.restart()
    before = len(fx.router.prompts)
    result = await fx.mind.consolidate()
    assert len(fx.router.prompts) - before <= 1
    text = fx.router.prompts[-1][1] if len(fx.router.prompts) > before else ""
    ids = [int(n) for n in re.findall(r"^Session queue-(\d+)", text, flags=re.M)]
    assert len(ids) == len(set(ids)) <= LESSON_SESSIONS
    return ids, text, result


@pytest.mark.asyncio
@pytest.mark.parametrize("tied", [False, True])
async def test_six_newest_first_then_six_then_two_across_restarts(owner, tied):
    add(owner, 0, 14, tied=tied)
    results = [await review(owner) for _ in range(4)]
    assert [len(ids) for ids, _, _ in results] == [6, 6, 2, 0]
    assert sorted(n for ids, _, _ in results for n in ids) == list(range(14))
    if not tied:
        assert results[0][0] == [13, 12, 11, 10, 9, 8]
    assert not owner.mind.mind_state.get(PENDING)


@pytest.mark.asyncio
async def test_hot_and_new_work_interleave_with_the_old_queue(owner):
    add(owner, 0, 12)
    ids, _, _ = await review(owner)
    seen = Counter(ids)
    for day in range(3):
        add(owner, 12 + 4 * day, 16 + 4 * day)
        owner.turn(f"revision-{day}", OWNER, "queue-0", f"Cancel request version {day}", f"Cancelled {day}")
        ids, text, _ = await review(owner)
        assert ids[0] == 0 and f"Cancel request version {day}" in text
        assert any(i < 12 + 4 * day and i != 0 for i in ids)
        assert any(i >= 12 + 4 * day for i in ids)
        seen.update(ids)
    for _ in range(4):
        ids, _, _ = await review(owner)
        seen.update(ids)
    assert seen.pop(0) == 3 and seen == Counter(range(1, 24))
    assert not owner.mind.mind_state.get(PENDING)


@pytest.mark.asyncio
async def test_forgetting_reviewed_and_queued_sessions_cannot_reopen_old_work(owner):
    add(owner, 0, 10)
    assert (await review(owner))[0] == [9, 8, 7, 6, 5, 4]
    saved = owner.mind.mind_state.get(PENDING)["text"]
    assert all(term not in saved for term in ("Question", "Reply", "queue-", "record-"))
    curated.forget_sources(owner.ledger, OWNER, source_ids=["record-9-1", "record-3-1", "record-0-0"])
    owner.turn("single", OWNER, "only", "A single message", "Received")
    for i in range(2):
        owner.turn(f"other-{i}", "other", "other", f"Private request {i}", f"Private reply {i}")
    ids, text, _ = await review(owner)
    assert sorted(ids) == [1, 2] and "Private" not in text and "A single message" not in text
    assert (await review(owner))[0] == []


@pytest.mark.asyncio
async def test_failed_or_denied_review_does_not_spend_the_queue(owner):
    add(owner, 0, 9)
    await review(owner)
    saved = [owner.mind.mind_state.get(key) for key in (WATERMARK, PENDING)]
    owner.mind.consolidation.tokens_allowed = lambda: False
    assert (await owner.mind.consolidate())["exhausted"]
    assert [owner.mind.mind_state.get(key) for key in (WATERMARK, PENDING)] == saved
    assert len(owner.router.prompts) == 1
    add(owner, 9, 11)
    original = owner.router.answers["mind_lessons"]

    def unavailable(*args):
        raise TimeoutError

    owner.router.answers["mind_lessons"] = unavailable
    assert (await review(owner))[2]["errors"]
    assert [owner.mind.mind_state.get(key) for key in (WATERMARK, PENDING)] == saved
    owner.router.answers["mind_lessons"] = original
    assert sorted((await review(owner))[0]) == [0, 1, 2, 9, 10]


@pytest.mark.asyncio
async def test_deferred_work_verdict_reaches_the_same_durable_projection_once(tmp_path, monkeypatch):
    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", OWNER)
    monkeypatch.setenv("COLONYMIND_STATE_DIR", str(tmp_path))

    def verdict(prompt):
        return {"ops": [], "verdicts": [judged(prompt, VERDICT, VERDICT)] if VERDICT in prompt else []}

    fx = Fixture(tmp_path, at=NOON, config={"faculties": {
        "consolidation": False, "lessons": True, "work_records": True}}, router=LessonRouter(verdict))
    try:
        worker = setup(fx)
        add(fx, 0, 6)
        assert VERDICT not in (await review(fx))[1]
        assert worker.store.get_root("root", contact_id=OWNER)["overlay"] is None
        assert VERDICT in (await review(fx))[1]
        assert worker.store.get_root("root", contact_id=OWNER)["overlay"] == "corrected"
        assert not (await review(fx))[1]
    finally:
        fx.store.close()


@pytest.mark.asyncio
async def test_queue_limit_is_reported(owner):
    waiting = LESSON_SESSIONS * FIRST_LOOK.days
    add(owner, 0, LESSON_SESSIONS + waiting + 2)
    _, _, result = await review(owner)
    assert result["counts"]["lesson_sessions_deferred"] == waiting
    assert result["counts"]["lesson_sessions_overflow"] == 2


@pytest.mark.asyncio
async def test_new_owner_input_while_reading_supersedes_a_deferred_packet(owner):
    from test_pages import tonight

    add(owner, 0, 7)
    await review(owner)
    saved = [owner.mind.mind_state.get(key) for key in (WATERMARK, PENDING)]

    async def interrupted(night, **packet):
        assert "Session queue-0" in packet["user"]
        owner.turn("deny", OWNER, "queue-0", "Cancel that request now.", "Cancelled")
        return {"verdicts": [], "ops": []}

    def stale(*args):
        pytest.fail("stale handoff")

    record = tonight()
    await owner.mind.lessons._review_night(record, owner.now, call=interrupted, on_verdicts=stale)
    assert record.counts["lesson_packets_superseded"] == 1
    assert [owner.mind.mind_state.get(key) for key in (WATERMARK, PENDING)] == saved
    ids, text, _ = await review(owner)
    assert ids == [0] and "Cancel that request now." in text
    assert not (await review(owner))[0]
