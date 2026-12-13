"""Use the ordinary dispatch, result and re-opened store for citation checks."""
import json

import pytest

from colonymind.initiatives.store import InitiativeStore
from colonymind.mind import research_plan
from test_mind_drives_loop import DeliberationRouter, fx, idle  # noqa: F401
from test_mind_loop import OWNER, pinned_clock  # noqa: F401
from test_mind_research_plan import PROPOSAL, TOPIC
from test_mind_research_replication import POLICY, PRIMARY, QUESTION, SECOND

CATALOG = "Catalog 45 | Shelf 7"
INDEX = "Index 14 | Leaf 8"
FRESH = "Survey, 1913 | Vol. 3, page 79"
COLLECT = {"finding": "Registry index points to the deed", "evidence": [CATALOG, INDEX]}
CHECK = "finding: 1913-05-17\nevidence: Index 14 | leaf 9\ngap: none"
SINGLE = {"summary": "finding: Index located\nevidence: Catalog 45 | Shelf 7"}


@pytest.mark.parametrize(("collection", "claim", "verifier", "expected"), [
    ({"result": COLLECT}, PRIMARY, {"summary": CHECK}, "same_source"),
    ({"summary": json.dumps(COLLECT)}, PRIMARY, {"summary": CHECK}, "same_source"),
    ({"result": dict(COLLECT, evidence=["Index 14", "Catalog 45"])}, PRIMARY, {"summary": CHECK}, "same_source"),
    ({"summary": f"finding: Index located\nevidence: {INDEX}\nevidence: {CATALOG}"},
     PRIMARY, {"summary": CHECK}, "same_source"),
    ({"summary": "finding: Index located\nevidence: https://index.example/path, folio 7"},
     PRIMARY, {"result": dict(SECOND, evidence="https://www.index.example/file#2 | p9")}, "same_source"),
    (SINGLE, json.dumps(dict(SECOND, evidence=["Ledger 47", INDEX])), {"summary": CHECK}, "same_source"),
    (SINGLE, PRIMARY, {"result": dict(SECOND, evidence=[CATALOG, "Journal 37 | unknown"])}, "same_source"),
    (SINGLE, PRIMARY, {"result": dict(SECOND, evidence=[CATALOG, FRESH])}, "corroborated"),
    (SINGLE, PRIMARY, {"summary": f"finding: 1913-05-17\nevidence: {FRESH}\nevidence: {CATALOG}"},
     "corroborated"),
    (SINGLE, json.dumps(dict(SECOND, evidence=[INDEX, FRESH])), {"result": dict(SECOND, evidence="Book 59 | B2")},
     "corroborated"),
    ({"summary": json.dumps(COLLECT), "result": {"source": FRESH}}, PRIMARY, {"summary": CHECK}, "corroborated"),
    (SINGLE, PRIMARY, {"summary": CHECK, "result": {"source": CATALOG}}, "same_source"),
    (SINGLE, PRIMARY, {"summary": CHECK, "result": {"source": None}}, "unsupported"),
    (SINGLE, PRIMARY, {"summary": f"finding: 1913-05-18\nevidence: {FRESH}\n"
                                  f"finding: 1913-05-17\nevidence: {CATALOG}"}, "same_source"),
    (SINGLE, PRIMARY, {"summary": f"{CHECK}\nevidence: none"}, "unsupported"),
    (SINGLE, PRIMARY, {"summary": CHECK}, "corroborated"),
    ({"result": dict(COLLECT, evidence=[CATALOG, "Ledger 80", "Clerk 35", "Chart 12", INDEX])},
     PRIMARY, {"summary": CHECK}, "same_source"),
    ({"summary": f"finding: Index located\nsource: {INDEX}\nevidence: {CATALOG}"},
     PRIMARY, {"summary": CHECK}, "same_source"),
    ({"summary": f"finding: Index located\nevidence: {CATALOG}\nsource: {INDEX}"},
     PRIMARY, {"summary": CHECK}, "same_source"),
    (SINGLE, json.dumps(dict(SECOND, evidence=[FRESH, "Book 14", "Clerk 35", "Chart 12", INDEX])),
     {"summary": CHECK}, "same_source"),
    (SINGLE, PRIMARY, {"summary": f"finding: 1913-05-17\nsource: {FRESH}\nevidence: {CATALOG}"},
     "corroborated"),
    (SINGLE, PRIMARY, {"summary": f"finding: 1913-05-17\nevidence: {FRESH}\nsource: none"},
     "unsupported"),
])
async def test_only_independently_located_sources_count(fx, monkeypatch, collection, claim, verifier, expected):
    monkeypatch.setenv(POLICY, "1")
    proposal = {**PROPOSAL, "goal": {"description": QUESTION, "tasks": 2}}
    fx.router = fx.mind.router = DeliberationRouter({TOPIC: proposal})
    fx.mind.add_interest(TOPIC)
    tick, = await idle(fx)
    goal = fx.store.get(tick["formed"][0]["id"])
    for index, report in enumerate((collection, {"summary": claim}, verifier)):
        fx.shift(minutes=2)
        tick, = await idle(fx)
        assert not tick["model_calls"]
        task, = fx.mind.dispatch()
        if index == 2:
            assert "1913-05-17" not in task["body"] and "Index 14" not in task["body"]
        ref = f"kanban:source-{index}"
        fx.mind.bound(task["id"], ref)
        row = fx.mind.outcomes.record(task["id"], status="done", hermes_ref=ref, **report)
        fx.store.close()
        fx.store = InitiativeStore(state_dir=fx.state)
        fx.restart()
    assert row.result_metadata["research_review"]["assessment"] == expected
    passed = expected == "corroborated"
    fx.mind.faculties["outreach"] = True
    fx.mind._tend_goals(fx.mind.clock())
    closed = fx.store.get(goal.id)
    assert closed.outcome == ("done" if passed else "expired")
    assert bool(fx.mind._pending_findings(fx.mind.clock())) == passed
    assert bool(research_plan.conclusion(goal.context["plan"], fx.store.goal_steps(goal.id))) == passed
    hits = fx.ledger.search_sources("two reports agreed", contact_id=OWNER, session_id="elsewhere")
    assert bool(hits) == passed
    if passed:
        fx.mind.outcomes.rate(row.id, "wrong")
        assert not fx.mind._pending_findings(fx.mind.clock())
        assert fx.mind.goals.render(closed)["research_review"]["replication"] == "invalidated"
