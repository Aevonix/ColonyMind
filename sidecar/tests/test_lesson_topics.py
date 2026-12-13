"""A missing topic cannot turn unrelated verified lessons into revisions of one another."""

from types import SimpleNamespace

import pytest

from colonymind.plasticity.learners.behaviour import Driver
from test_mind_lessons import embedder  # noqa: F401
from test_mind_lessons_night import OWNER, judged, make, night


CASES = (
    ("scheduling", "Use the local time zone in calendar invitations."),
    ("weather", "State the wind speed in knots for sailing forecasts."),
    ("inventory", "Count each package once in a delivery manifest."),
)


@pytest.mark.parametrize("learning", [False, True])
async def test_unrelated_owner_lessons_without_topics_survive_one_night(tmp_path, monkeypatch, learning):
    def answer(prompt):
        verdicts, ops = [], []
        for task, advice in CASES:
            verdict = judged(prompt, advice, advice)
            verdicts.append(verdict)
            ops.append({"op": "add", "kind": "strategy", "title": "Correction",
                        "when_to_use": task, "content": advice, "quote": advice, "cites": [verdict["turn"]]})
        return {"verdicts": verdicts, "ops": ops}

    config = {"quiet_hours": "", "faculties": {"lessons": True, "consolidation": False, "learning": learning}}
    fx = make(tmp_path, monkeypatch, answer, config=config)
    try:
        for task, advice in CASES:
            fx.turn(task + "-request", OWNER, task, f"Please prepare my {task} report.", "Here is the report.")
            fx.shift(minutes=1)
            fx.turn(task + "-verdict", OWNER, task, "Your report was incorrect. " + advice, "Understood.")
            fx.shift(minutes=1)
        result = await night(fx)
        assert result["counts"]["lessons_admitted"] == len(CASES)
        lessons = fx.mind.lessons
        assert len(lessons.all(include_closed=True)) == len(CASES)
        assert len(lessons.all()) == len(CASES)
        assert {item.content for item in lessons.all()} == {text for _, text in CASES}
        assert not result["counts"].get("lessons_superseded")
    finally:
        fx.store.close()


@pytest.fixture
def lessons(tmp_path, monkeypatch):
    fx = make(tmp_path, monkeypatch)
    try:
        yield fx.mind.lessons
    finally:
        fx.store.close()


def owner(lessons, topic, task, advice, *, target=None):
    packet = {"events": {}, "owner": {"t1": {"text": advice}}, "lessons": {}}
    op = {"op": "add", "kind": "strategy", "topic": topic, "title": "Correction",
          "when_to_use": task, "content": advice, "quote": advice, "cites": ["t1"]}
    if target:
        packet["lessons"][target.id] = target
        op.update(op="supersede", lesson_id=target.id)
    plan, error = lessons._validate(op, packet, {"t1": "wrong"})
    assert not error
    return lessons.admit(plan["fields"], verified="owner", origin="night", status="active", evidence=[], lineage=[],
                         supersedes=plan["target"].id if plan["target"] else None)


@pytest.mark.parametrize("topic", [None, "", "  ", "???", "topic", "N/A", "general", {}, ["bad"], 3])
def test_unnamed_lesson_replay_and_targeted_correction(lessons, topic):
    first = owner(lessons, topic, *CASES[0])
    again = owner(lessons, topic, *CASES[0])
    other = owner(lessons, topic, *CASES[1])
    assert first.id == again.id and other.supersedes is None and other.signature != first.signature
    assert first.content not in first.signature
    updated = owner(lessons, "new words", CASES[0][0], "Add both local time and UTC.", target=first)
    assert updated.supersedes == first.id and updated.signature == first.signature
    assert {row.id for row in lessons.all()} == {updated.id, other.id}


@pytest.mark.parametrize("first_topic,second_topic", [("Order Codes", "Order Colors"),
                                                       ("日程", "天気"), ("Lab 東京", "Lab 北京")])
def test_named_topic_update_and_consistent_lookup(lessons, first_topic, second_topic):
    first = owner(lessons, first_topic, *CASES[0])
    other = owner(lessons, second_topic, *CASES[1])
    updated = owner(lessons, "  " + first_topic.upper(), CASES[0][0], "Add both local time and UTC.")
    assert updated.supersedes == first.id and other.supersedes is None
    assert {row.id for row in lessons.all()} == {updated.id, other.id}
    if first_topic == "Order Codes":
        assert updated.signature == "topic:order-codes"
    unit = SimpleNamespace(lessons=lessons, declaration={"lesson": {"source": "owner", "topic": first_topic}})
    assert Driver._lesson(unit).id == updated.id


def test_relay_classes_use_sealed_names_or_titles_separately(lessons):
    def relay(title, content, topic=None):
        fields = {"kind": "strategy", "title": title, "when_to_use": "During booking",
                  "topic": topic, "content": content}
        lesson, created = lessons.relay(fields, said_at=lessons.clock().isoformat(),
                                        note="Discussed by phone.", recorded_by="operator")
        assert created
        return lesson

    first = relay("日程", CASES[0][1])
    second = relay("天気", CASES[1][1])
    change = relay("Bookings", "Add both local time and UTC.", "日程")
    direct = owner(lessons, "日程", *CASES[0])
    assert change.supersedes == first.id and second.supersedes is None and direct.supersedes is None
    assert {r.id for r in lessons.all()} == {change.id, second.id, direct.id}


@pytest.mark.parametrize("topic", ["general", "???", ["bad"]])
def test_malformed_relay_topics_cannot_merge_unrelated_instructions(lessons, topic):
    for task, advice in CASES:
        fields = {"kind": "strategy", "title": "Correction", "topic": topic, "when_to_use": task, "content": advice}
        lesson, created = lessons.relay(fields, said_at=lessons.clock().isoformat(),
                                        note="Discussed by phone.", recorded_by="operator")
        assert created and lesson.supersedes is None
    assert len(lessons.all()) == len(CASES)
