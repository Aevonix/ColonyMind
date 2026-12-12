"""Exercise the durable review chain through the real worker boundary."""
import pytest

from colonymind.mind import goal_continuity as continuity
from test_mind_drives_loop import fx, idle  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_mind_research_plan import TOPIC, adopt, finish


async def close(fx, gap="Was the deed notarized?"):
    goal, first = await adopt(fx)
    finish(fx, first, "finding: transfer dated 1913.\nevidence: local register 9")
    fx.shift(minutes=2)
    await idle(fx)
    second, = fx.mind.dispatch()
    fx.mind.bound(second["id"], "kanban:s2")
    fx.mind.outcomes.record(second["id"], status="done", hermes_ref="kanban:s2",
                            summary=f"finding: dates agree\nevidence: town book 3\ngap: {gap}")
    await idle(fx)
    assert fx.store.get(goal.id).outcome == "done"
    return goal, first


async def test_revisit_after_restart_and_stop_on_old_correction(fx, monkeypatch):
    monkeypatch.setenv("COLONYMIND_GOAL_CONTINUITY", "1")
    root, first = await close(fx)
    fx.restart()
    fx.shift(days=6)
    await idle(fx)
    assert not fx.mind.goals.open()
    fx.shift(days=2)
    monkeypatch.setenv("COLONYMIND_RESEARCH_REPLICATION", "1")
    tick, = await idle(fx)
    assert not tick["model_calls"]
    new, = fx.mind.goals.open()
    assert new.dedup_key == f"goal:review:{root.id}"
    assert "notarized" in new.context["description"]
    assert new.context["tasks"] == 3
    progress = fx.mind.goals.render(new)["progress"]
    assert progress["round"] == 2 and progress["root"] == root.id
    fx.shift(minutes=1)
    await idle(fx)
    step, = fx.mind.dispatch()
    assert "notarized" in step["body"] and "town book" not in step["body"]
    fx.mind.outcomes.rate(first, "wrong")
    assert not fx.mind.dispatch()
    await idle(fx)
    assert not fx.mind.goals.open()


@pytest.mark.parametrize("stop", ["disabled", "corrected", "horizon", "muted"])
async def test_no_unwanted_successor(fx, monkeypatch, stop):
    monkeypatch.setenv("COLONYMIND_GOAL_CONTINUITY", "0" if stop == "disabled" else "1")
    goal, first = await close(fx)
    if stop == "corrected":
        fx.mind.outcomes.rate(first, "wrong")
    if stop == "muted":
        fx.mind.mind_state.set(f"interest_quiet:{continuity.slug(TOPIC)}", level=1.0)
    fx.shift(days=57 if stop == "horizon" else 8)
    await idle(fx)
    assert not fx.store.get_by_dedup_key(f"goal:review:{goal.id}")



async def complete_review(fx, gap, number):
    goal, = fx.mind.goals.open()
    for step in range(2):
        fx.shift(minutes=2)
        await idle(fx)
        work, = fx.mind.dispatch()
        ref = f"kanban:review-{number}-{step}"
        fx.mind.bound(work["id"], ref)
        summary = f"finding: signature {number} entry {step}\nevidence: registry {number} page {step}"
        if step:
            summary += f"\ngap: {gap}"
        fx.mind.outcomes.record(work["id"], status="done", hermes_ref=ref, summary=summary)
    await idle(fx)
    assert fx.store.get(goal.id).outcome == "done"
    return goal


@pytest.mark.parametrize("repeat", [True, False])
async def test_duplicate_issue_or_exhausted_review_limit(fx, monkeypatch, repeat):
    monkeypatch.setenv("COLONYMIND_GOAL_CONTINUITY", "1")
    root, _ = await close(fx)
    for i in range(1, 2 if repeat else 4):
        fx.restart()
        fx.shift(days=8)
        await idle(fx)
        goal = await complete_review(fx, "was the deed notarized!" if repeat else f"Who witnessed page {i}?", i)
        assert goal.context[continuity.FIELD]["root"] == root.id
        assert len(goal.context[continuity.FIELD]["links"]) == i
    fx.shift(days=8)
    await idle(fx)
    assert not fx.mind.goals.open()
    assert not fx.store.get_by_dedup_key(f"goal:review:{goal.id}")



async def test_conflicting_reports_raise_one_fresh_question_without_priming_the_answer(fx, monkeypatch):
    from test_mind_research_replication import POLICY, QUESTION, SECOND, first_two, replicate

    monkeypatch.setenv("COLONYMIND_GOAL_CONTINUITY", "1")
    goal, claim = await first_two(fx, monkeypatch)
    verifier = await replicate(fx, goal)
    fx.mind.outcomes.record(verifier, status="done", result={**SECOND, "finding": "1913-05-18"})
    await idle(fx)
    monkeypatch.setenv(POLICY, "1")
    fx.shift(days=8)
    await idle(fx)
    review, = fx.mind.goals.open()
    assert review.context[continuity.FIELD]["question"] == QUESTION
    assert review.context[continuity.FIELD]["links"][-1]["step"] == claim.id
    fx.shift(minutes=2)
    await idle(fx)
    step, = fx.mind.dispatch()
    assert QUESTION in step["body"] and "1913-05" not in step["body"]
