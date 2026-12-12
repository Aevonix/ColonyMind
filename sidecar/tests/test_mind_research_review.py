"""Structural review across actual research dispatch, restarts and owner corrections."""
from types import SimpleNamespace

import pytest

from colonymind.mind import opinions, research_plan, research_review
from test_mind_drives_loop import fx, idle  # noqa: F401
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_mind_research_plan import adopt, finish


SOURCE = "Deed A, page 47"
CLAIM = "The transfer was in May 1913."
GAP = "Check the signature date in the registry."
FIRST = f"finding: {CLAIM}\nevidence: {SOURCE}\ngap: {GAP}"


async def begin_second(fx):
    goal, first = await adopt(fx)
    settled = finish(fx, first, FIRST)
    assert settled.result_metadata["research_review"] == {"assessment": "source_supplied", "gap": True}
    fx.restart()
    fx.shift(days=1)
    tick, = await idle(fx)
    assert tick["model_calls"] == 0
    queue, = fx.mind.dispatch()
    quoted = queue["body"].split("quoted context")[-1]
    assert all(text in quoted for text in (CLAIM, SOURCE, GAP))
    assert "contradictions" in queue["body"] and "Conclude the overall" in queue["body"]
    fx.mind.bound(queue["id"], "kanban:s2")
    return goal.id, first, queue["id"]


async def test_research_closes_with_durable_review_and_structured_recall(fx):
    goal, first, second = await begin_second(fx)
    report = {"finding": "Registry signature dated May 17.", "evidence": ["Index 14, leaf 8"], "gap": "none"}
    row = fx.mind.outcomes.record(second, status="done", hermes_ref="kanban:s2", result=report)
    assert row.verified == "check" and fx.mind.lessons.use_result(row) is None
    fx.restart()
    tick, = await idle(fx)
    assert tick["goals"]["closed"][0]["outcome"] == "done"
    closed = fx.store.get(goal)
    assert closed.outcome == "done" and fx.mind.lessons.use_result(closed) is None
    review = closed.result_metadata["research_review"]
    assert review == {"planned": 2, "accepted": [first, second], "cited": [first, second], "gaps": [first]}
    assert second in closed.result and "Research progress 2/2" in closed.result
    assert report["finding"] not in closed.result
    fx.restart()
    assert fx.mind.goals.render(fx.store.get(goal))["research_review"] == review
    hits = fx.ledger.search_sources("registry signature dated", contact_id=OWNER, session_id="new-session")
    assert any(report["finding"] in hit["content"] and "Index 14" in hit["content"] for hit in hits)
    assert not fx.mind.dispatch() and len(fx.router.calls) == 1
    fx.mind.outcomes.rate(first, "wrong")
    current = fx.mind.goals.render(fx.store.get(goal))
    assert current["research_review"]["accepted"] == [] and current["steps_done"] == 0
    assert current["research_review"]["stopped"] == "corrected finding"


@pytest.mark.parametrize(("finding", "evidence", "assessment"), [
    (CLAIM.upper(), SOURCE.lower(), "repeated"),
    (CLAIM, "", "repeated"),
    (CLAIM, "Independent register, page 2", "source_supplied"),
    ("The transfer date conflicts with the index.", SOURCE, "source_supplied"),
    ("The registrar signed the transfer.", "", "report_only"),
])
async def test_duplicate_requires_new_support_and_changed_claim_can_use_same_source(fx, finding, evidence, assessment):
    goal, first, second = await begin_second(fx)
    summary = f"finding: {finding}" + (f"\nevidence: {evidence}" if evidence else "")
    row = fx.mind.outcomes.record(second, status="done", hermes_ref="kanban:s2", summary=summary)
    assert row.result_metadata["research_review"]["assessment"] == assessment
    fx.restart()
    await idle(fx)
    closed = fx.store.get(goal)
    if assessment == "repeated":
        assert row.outcome == "failed" and closed.outcome == "expired"
        assert closed.result_metadata["research_review"]["accepted"] == [first]
        assert "repeated finding" in closed.result
        assert not row.result_metadata["breaker"]["counted"]
    else:
        assert row.outcome == closed.outcome == "done"
    assert not fx.mind.dispatch() and len(fx.router.calls) == 1


@pytest.mark.parametrize("reason", ["unsupported", "prerequisite_lost"])
async def test_unsupported_result_is_audited_but_not_recalled_or_replayed(fx, reason):
    goal, first, second = await begin_second(fx)
    if reason == "prerequisite_lost":
        fx.mind.outcomes.rate(first, "wrong")   # correction after dispatch
    evidence = "none" if reason == "unsupported" else "Registry, p21"
    summary = f"finding: unverified ledger claim 53864\nevidence: {evidence}"
    row = fx.mind.outcomes.record(second, status="done", hermes_ref="kanban:s2", summary=summary)
    assert row.result_metadata["research_review"]["assessment"] == reason
    assert row.result == summary and row.outcome == "failed"
    await idle(fx)
    assert fx.store.get(goal).outcome == "expired"
    assert not fx.mind.dispatch() and len(fx.router.calls) == 1
    hits = fx.ledger.search_sources("53864", contact_id=OWNER, session_id="later")
    assert not any("53864" in hit["content"] for hit in hits)


def test_keep_oldest_source_and_gap_through_a_long_plan():
    steps = [SimpleNamespace(status="done", outcome="done", verified="check", verdict=None,
                             result_metadata={}, result=f"{FIRST} {index}", id=f"ref-{index}",
                             context={"plan_step": index}) for index in range(10)]
    text = research_review.handoff(steps)
    assert "ref-0" in text and "ref-9" in text and text.count("Source reported") == 6
    assert "Gap:" in text and len(text) < 3100
    steps[0].verdict = "wrong"
    assert research_review.handoff(steps) == ""
    assert research_plan.progress([{}] * 11, steps) is None


@pytest.mark.parametrize("summary", ["finding: okay\nevidence: <source>", "finding: unknown",
                                     '{"finding":null,"evidence":["link"]}', "finding: \ngap: no source"])
def test_does_not_fill_a_missing_field_from_the_next_line(summary):
    assert research_plan.report(summary, None) == ""


def test_distinct_long_reports_are_compared_before_handoff_truncation():
    long = "facts " * 90
    earlier = SimpleNamespace(status="done", outcome="done", verified="check", verdict=None,
                              result_metadata={}, result=f"finding: {long}May")
    report = research_review.read(f"finding: {long}June", None)
    assert report.assess([earlier]) == "report_only"


async def test_research_can_only_overturn_a_failed_approach_with_owner_verification(fx):
    _, first = await adopt(fx)
    row = finish(fx, first, FIRST)
    assert row.result_metadata["check"]["passed"]
    assert not opinions._succeeded(row, True)
    positive = fx.mind.outcomes.rate(first, "useful")
    assert opinions._succeeded(positive, True)
    for verdict in ("wrong", "not_useful", "dismissed"):
        corrected = fx.mind.outcomes.rate(first, verdict)
        assert not opinions._succeeded(corrected, True)


def test_repeating_the_claim_as_its_own_source_does_not_count_as_support():
    assert not research_review.read("", {"finding": CLAIM, "evidence": CLAIM.lower()}).usable


REQUIRE_EVIDENCE = "COLONYMIND_RESEARCH_REQUIRE_EVIDENCE"


async def test_evidence_policy_is_bound_at_adoption_and_survives_restarts(fx, monkeypatch):
    monkeypatch.setenv(REQUIRE_EVIDENCE, "1")
    goal, first = await adopt(fx)
    assert all(step["research_evidence_version"] == 1 for step in goal.context["plan"])
    monkeypatch.delenv(REQUIRE_EVIDENCE)
    fx.restart()
    assert finish(fx, first, FIRST).outcome == "done"
    fx.shift(minutes=1)
    await idle(fx)
    second, = fx.mind.dispatch()
    assert "separate evidence line" in second["body"]
    assert fx.store.get(second["id"]).context["research_evidence_version"] == 1
    fx.mind.bound(second["id"], "kanban:s2")
    fx.restart()
    row = fx.mind.outcomes.record(second["id"], status="done", hermes_ref="kanban:s2",
                                  result={"finding": "Unsupported registry claim 8523."})
    assert row.outcome == "failed" and not row.result_metadata["check"]["passed"]
    assert row.result_metadata["research_review"]["assessment"] == "unsupported"
    assert not row.result_metadata["breaker"]["counted"]
    await idle(fx)
    closed = fx.store.get(goal.id)
    assert closed.outcome == "expired" and "missing support" in closed.result
    assert closed.result_metadata["research_review"]["accepted"] == [first]
    assert not fx.mind.dispatch()


async def test_existing_plan_keeps_its_contract_when_evidence_becomes_required(fx, monkeypatch):
    monkeypatch.delenv(REQUIRE_EVIDENCE, raising=False)
    goal, first = await adopt(fx)
    monkeypatch.setenv(REQUIRE_EVIDENCE, "1")
    fx.restart()
    row = finish(fx, first)
    assert row.outcome == "done" and research_review.accepted(row)
    fx.shift(minutes=1)
    await idle(fx)
    second, = fx.mind.dispatch()
    fx.mind.bound(second["id"], "kanban:s2")
    fx.mind.outcomes.record(second["id"], status="done", hermes_ref="kanban:s2",
                            summary="finding: Volume 4 agrees with the deed.")
    await idle(fx)
    assert fx.store.get(goal.id).outcome == "done"


@pytest.mark.parametrize(("evidence", "gap", "valid"), [
    (None, "", False),
    ([], "none", False),
    (["none", "N/A", "<source>"], "", False),
    ("---", "none", False),
    (f"**{CLAIM.upper()}**", "", False),
    (f"__{CLAIM.lower()}__", "", False),
    ([CLAIM, CLAIM], "", False),
    (SOURCE, "No evidence.", False),
    ([CLAIM, SOURCE], "none", True),
    (SOURCE, GAP, True),
])
def test_support_is_rechecked_from_persisted_steps(evidence, gap, valid):
    result = {"finding": CLAIM, "gap": gap}
    if evidence is not None:
        result["source"] = evidence
    row = SimpleNamespace(status="done", outcome="done", verified="check", verdict=None, result="",
                          result_metadata={"result": result, "research_review": {"assessment": "source_supplied"}},
                          context={"plan_step": 0, "research_evidence_version": 1}, id="step-1")
    assert bool(research_review.accepted(row)) is valid
    assert bool(research_review.handoff([row])) is valid
    assert research_plan.satisfied([{}], [row]) is valid


def test_structured_source_supersedes_inline_evidence():
    report = research_review.read(FIRST, {"source": None}, context={"research_evidence_version": 1})
    assert report.unsupported and not report.usable


async def test_explicit_absence_of_support_blocks_dependent_step(fx, monkeypatch):
    monkeypatch.setenv(REQUIRE_EVIDENCE, "1")
    goal, first = await adopt(fx)
    row = finish(fx, first, f"finding: {CLAIM}\nevidence: {SOURCE}\ngap: no evidence")
    assert row.outcome == "failed"
    assert row.result_metadata["research_review"] == {"assessment": "unsupported", "gap": True}
    await idle(fx)
    assert fx.store.get(goal.id).outcome == "expired" and not fx.mind.dispatch()
