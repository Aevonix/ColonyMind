"""The nightly owner window observes withdrawals without inventing adjacent replies."""
import pytest

from colonymind.memory import curated
from colonymind.mind.lessons import WATERMARK
from test_mind_consolidate import Fixture, OWNER
from test_pages import tonight


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", OWNER)
    fx = Fixture(tmp_path, config={"faculties": {"lessons": True, "consolidation": False}})
    for index in range(1, 5):
        fx.turn(f"turn-{index}", OWNER, "desk", f"Check item {index}", f"Report for item {index}")
        fx.shift(minutes=1)
    yield fx
    fx.store.close()


@pytest.mark.parametrize("removed,remaining", [(1, [2, 3, 4]), (2, [3, 4]), (3, []), (4, [])])
def test_a_withdrawal_cannot_join_two_unrelated_turns(owner, removed, remaining):
    key = f"turn-{removed}"
    curated.forget_sources(owner.ledger, OWNER, source_ids=[key])
    owner.restart()
    assert curated.is_forgotten(owner.ledger, key)
    packet = owner.mind.lessons._packet(owner.now)
    rows = list(packet["owner"].values())
    assert [row["turn_id"] for row in rows] == [f"turn-{i}" for i in remaining]
    assert f"item {removed}" not in packet["text"]
    if rows:
        assert not rows[0]["after_work"] and rows[0]["work_identity"] is None
        assert rows[-1]["reply_turn_id"] == f"turn-{remaining[-2]}"


@pytest.mark.asyncio
async def test_withdrawal_while_answering_defers_all_verdicts_for_a_fresh_packet(owner):
    async def interrupted(night, **packet):
        assert "item 2" in packet["user"]
        curated.forget_sources(owner.ledger, OWNER, source_ids=["turn-2"])
        return {"ops": [], "verdicts": []}

    def stale(*args):
        pytest.fail("stale verdict handoff")

    first = tonight()
    await owner.mind.lessons._review_night(first, owner.now, call=interrupted, on_verdicts=stale)
    assert first.counts["lesson_packets_withdrawn"] == 1
    assert owner.mind.mind_state.get(WATERMARK) is None
    owner.restart()
    owner.shift(days=1)

    async def resumed(night, **packet):
        assert "item 2" not in packet["user"] and "item 4" in packet["user"]
        return {"ops": [], "verdicts": []}

    await owner.mind.lessons._review_night(tonight(), owner.now, call=resumed)
    assert owner.mind.mind_state.get(WATERMARK)
    assert not owner.mind.lessons._packet(owner.now)["owner"]


@pytest.mark.asyncio
async def test_withdrawal_during_novelty_call_blocks_admission_score_and_handoff(tmp_path, monkeypatch):
    import json

    from colonymind.memory.learning import LABEL_TASK
    from colonymind.mind.lessons import LESSON_TASK
    from test_learning_lessons import LEARNING, VERDICT_2, teach
    from test_mind_lessons_night import add, make, training_day

    fx = make(tmp_path, monkeypatch, config=LEARNING)
    lessons = fx.mind.lessons
    lessons._vectors_changed = lambda: None
    teach_rule = teach([add([])["content"], "Use the channel letter and the order digits for any code."])
    stages = []

    async def ambiguous(text, others):
        return [0.85 for _ in others]

    async def call(night, *, task, user, **kwargs):
        stages.append(task)
        if task == LESSON_TASK:
            return teach_rule(user)
        assert task == LABEL_TASK
        curated.forget_sources(fx.ledger, OWNER, source_ids=["day-02-verdict"])
        return {"pairs": [{"id": row["id"], "same": True} for row in json.loads(user)["pairs"]]}

    def stale(*args):
        pytest.fail("used a withdrawn verdict")

    try:
        training_day(fx)
        await lessons._review_night(tonight(), fx.now, call=call)
        assert len(lessons.all()) == 1
        saved = fx.mind.mind_state.get(WATERMARK)
        training_day(fx, 2, verdict=VERDICT_2)
        lessons.scorer = ambiguous
        monkeypatch.setattr("colonymind.hands.runtime.admit_hand_plan", stale)
        monkeypatch.setattr(lessons, "_score", stale)
        second = tonight()
        await lessons._review_night(second, fx.now, call=call, on_verdicts=stale)
        assert stages == [LESSON_TASK, LESSON_TASK, LABEL_TASK]
        assert second.counts["lesson_packets_withdrawn"] == 1
        assert fx.mind.mind_state.get(WATERMARK) == saved
    finally:
        fx.store.close()
