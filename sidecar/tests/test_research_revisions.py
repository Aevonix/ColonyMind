"""A replacement answer needs its own evidence, including on replay."""
from types import SimpleNamespace

import pytest

from colonymind.mind import research_replication, research_review
from test_mind_drives_loop import fx, idle  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_mind_research_replication import first_two, replicate
from test_research_corrections import reopen

SOURCE = "Index 14 | leaf 8"
ANSWER = "1913-05-17"
POLICY = {research_review.EVIDENCE_VERSION: 1, research_replication.ROLE: research_replication.PRIMARY}


@pytest.mark.parametrize("inline,extra,expected", [
    ("1913-05-18", {}, "unsupported"),
    ("1913-05-18", {"source": "Register 29 | entry 8"}, "corroborated"),
    ("**1913-05-17**", {}, "corroborated"),
    ("1913-05-17.", {}, "corroborated"),
    (None, {}, "corroborated"),
])
async def test_revised_checker_does_not_borrow_evidence(fx, monkeypatch, inline, extra, expected):
    goal, _ = await first_two(fx, monkeypatch)
    verifier = await replicate(fx, goal)
    summary = (f"finding: {inline}\n" if inline else "") + f"evidence: {SOURCE}\ngap: none"
    row = fx.mind.outcomes.record(verifier, status="done", summary=summary, result={"finding": ANSWER, **extra})
    assert row.result_metadata["research_review"]["assessment"] == expected
    reopen(fx)
    fx.mind.faculties["outreach"] = True
    fx.mind._tend_goals(fx.mind.clock())
    assert bool(fx.mind._pending_findings(fx.mind.clock())) == (expected == "corroborated")


def test_old_primary_summary_cannot_hide_revised_units():
    claim = SimpleNamespace(
        status="done", outcome="done", verified="check", verdict=None, context=POLICY,
        result=f"finding: 1 mW\nevidence: {SOURCE}\ngap: none",
        result_metadata={"worker_summary": f"finding: 1 MW\nevidence: {SOURCE}", "result": {"finding": "1 mW"}},
    )
    assert research_review.accepted(claim) is None
    claim.result_metadata["result"]["source"] = "Device 23 | calibrated reading"
    assert research_review.accepted(claim).evidence == "Device 23 | calibrated reading"
