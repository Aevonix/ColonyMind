"""Outcome ordering with the real lesson ledger, initiative store and a local embedder."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from colonymind.mind import lesson_outcomes
from lesson_support import vectors_settled
from test_mind_lessons import admit, candidate, fields, task
from test_mind_lessons import embedder, fx, pinned_clock  # noqa: F401  (pytest fixtures)
from test_mind_loop import strict_verification  # noqa: F401  (pytest fixtures)


QUESTION = "Which identifier should the purchase from chat carry?"
CHECK = {"kind": "reply_recorded"}


async def competing(fx):
    fx.config["faculties"]["learning"] = True
    lessons = fx.restart().lessons
    first = admit(fx, fields=fields(signature="topic:orders"), lineage=())
    fx.shift(seconds=1)
    second = admit(fx, fields=fields(signature="topic:purchases", content="Include the channel code."), lineage=())
    await vectors_settled(lessons)
    return first, second


async def chosen(fx):
    return (await fx.mind.lessons.turn_lesson(QUESTION, session_id="local", record=False))[1]


async def test_repeated_success_survives_restart_and_yields_to_new_evidence(strict_verification, fx, embedder):
    first, second = await competing(fx)
    assert await chosen(fx) == [second.id]
    # Duplicating a lesson id on one task or reporting a result without a
    # verifier cannot stand in for an independent second success.
    task(fx, 1, lesson_ids=[first.id] * 2, outcome="done", verified="owner", verdict="useful")
    task(fx, 2, lesson_ids=[first.id], outcome="done", verified="none", check=CHECK, passed=True)
    assert fx.mind.lessons.tally()[first.id] == {"wins": 1, "losses": 0, "uses": 1, "applied": 2}
    assert await chosen(fx) == [second.id]
    checked = task(fx, 3, lesson_ids=[first.id], outcome="done", verified="check", check=CHECK, passed=True)
    if strict_verification:
        assert fx.mind.lessons.use_result(checked) is None
        assert fx.mind.lessons.tally()[first.id] == {"wins": 1, "losses": 0, "uses": 1, "applied": 3}
        assert await chosen(fx) == [second.id]
        checked = fx.mind.outcomes.rate(checked.id, "useful")
        assert fx.mind.lessons.use_result(checked) == "win"
    fx.restart()
    with patch.object(fx.store, "lesson_rows", wraps=fx.store.lesson_rows) as read:
        assert await chosen(fx) == [first.id]
        assert read.call_count == 1 and read.call_args.kwargs["limit"] == lesson_outcomes.RECENT_ROWS
    _, ids = await fx.mind._lessons_for(candidate(1, topic="purchase references"))
    assert ids == [first.id, second.id]
    # The corrected verdict is on the same row as the earlier pass.
    updated = fx.mind.outcomes.rate(checked.id, "wrong")
    assert fx.mind.lessons.use_result(updated) == "loss"
    assert await chosen(fx) == [second.id]
    assert len(embedder.queries) == (6 if strict_verification else 5)


async def test_newer_instructions_close_the_old_version_and_do_not_inherit_its_wins(fx, embedder):
    first, second = await competing(fx)
    for n in range(3):
        task(fx, n, lesson_ids=[first.id], outcome="done", verified="owner", verdict="useful")
    assert await chosen(fx) == [first.id]
    fx.shift(seconds=1)
    revised = admit(fx, fields=fields(signature=first.signature, content="Verify the customer code first."), lineage=())
    await vectors_settled(fx.mind.lessons)
    assert revised.supersedes == first.id
    assert fx.mind.lessons.get(first.id).status == "superseded"
    assert revised.id not in fx.mind.lessons.tally()
    assert await chosen(fx) == [revised.id]
    fx.mind.lessons.retire(revised.id, reason="procedure removed")
    assert await chosen(fx) == [second.id]


async def test_filled_class_skips_inference_and_usage_lookup(fx, embedder):
    await competing(fx)
    own = admit(fx, fields=fields(), lineage=())
    trial = admit(fx, fields=fields(kind="pitfall", content="Check the original reference first."),
                  status="candidate", verified="none", origin="reflector", lineage=())
    await vectors_settled(fx.mind.lessons)
    with patch.object(fx.store, "lesson_rows", side_effect=AssertionError) as read:
        lines, ids = await fx.mind._lessons_for(candidate(1))
        assert ids == [own.id, trial.id]
        assert "unverified candidate" in lines[1] and "from verified results" not in lines[1]
        read.assert_not_called()
    assert embedder.queries == []


async def test_learning_off_and_unavailable_history_preserve_semantic_order(fx, embedder):
    first, second = await competing(fx)
    for n in range(2):
        task(fx, n, lesson_ids=[first.id], outcome="done", verified="owner", verdict="useful")
    with patch.object(fx.store, "lesson_rows", side_effect=RuntimeError) as read:
        fx.mind.lessons.learning = False
        assert await chosen(fx) == [second.id]
        read.assert_not_called()
        fx.mind.lessons.learning = True
        assert await chosen(fx) == [second.id]
        read.assert_called_once()


def test_clear_semantic_gaps_do_not_read_history():
    ranked = [(0.95, object()), (0.90, object()), (0.82, object())]
    assert lesson_outcomes.rerank(ranked, pytest.fail, pytest.fail, pytest.fail, slots=2) == ranked
    ranked[2] = (0.89, object())
    # Lower ranks cannot affect an uncontested single slot on a turn.
    assert lesson_outcomes.rerank(ranked, pytest.fail, pytest.fail, pytest.fail, slots=1) == ranked


def test_preadmission_results_cannot_boost_a_recreated_procedure(fx):
    first, second = (SimpleNamespace(id=name, admitted_at=fx.now) for name in ("a", "b"))
    ranked = [(0.95, first), (0.945, second)]
    records = [SimpleNamespace(created_at=fx.now) for _ in range(3)]

    def ordered():
        return lesson_outcomes.rerank(ranked, lambda: records, lambda row: ["b"], lambda row: "win", slots=1)

    assert ordered() == ranked[::-1]
    fx.shift(seconds=1)
    second.admitted_at = fx.now
    assert ordered() == ranked


@pytest.mark.parametrize("check", [True, [True], {"passed": "true"}, None])
def test_external_verification_requires_an_actual_boolean(fx, check):
    lessons = fx.mind.lessons
    row = SimpleNamespace(verified="check", success_check=CHECK, outcome="done", result_metadata={"check": check})
    assert lessons.verified_source(row) == "none"
    assert lessons.use_result(row) is None


def test_rejected_hand_provenance_and_unverified_notes_never_score(fx):
    lessons = fx.mind.lessons
    row = SimpleNamespace(verified="check", success_check=CHECK, outcome="done",
                          result_metadata={"origin": "hand", "check": {"passed": True}})
    assert lessons.use_result(row) is None
    unknown = SimpleNamespace(type="lesson_use", result_metadata={"use": {"result": "win"}})
    assert lessons._row_result(unknown) is None
