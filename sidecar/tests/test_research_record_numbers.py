"""Numbered non-web records keep their identity across worker reports."""
from types import SimpleNamespace

import pytest

from colonymind.mind import research_replication as replication, research_review
from test_mind_drives_loop import fx, idle  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_mind_research_replication import SECOND, first_two, replicate
from test_research_corrections import reopen


@pytest.mark.parametrize(("left", "right", "expected"), [
    ("Deed #4701", "Deed #4702", "corroborated"),
    ("Deed #4701", "Deed 4701", "same_source"),
    ("Deed#4701", "Deed #4701", "same_source"),
    ("Deed #4701", "Mortgage #4701", "corroborated"),
    ("paper.pdf#2", "paper.pdf#3", "same_source"),
    ("manual.txt#1", "manual.txt#2", "same_source"),
    ("field manual.txt#1", "field manual.txt#2", "same_source"),
    ("paper.pdf#2", "manual.txt#1", "corroborated"),
    ("files/register#4701", "files/register#4702", "same_source"),
    ("Registry 13#4701", "Registry 13#4702", "same_source"),
    ("https://registry.example/deed#4701", "https://www.registry.example/mortgage#4702", "same_source"),
])
def test_record_numbers_are_not_url_fragments(left, right, expected):
    task = SimpleNamespace(context={replication.ROLE: replication.PRIMARY}, hermes_ref="kanban:one")
    claim = research_review.Report("1913-05-17", f"{left} | first stamp")
    check = research_review.Report("1913-05-17", f"{right} | receipt date")
    assert replication.compare([task], claim, check, "kanban:two") == expected


@pytest.mark.parametrize("number,independent", [(45, False), (46, True)])
async def test_reformatted_catalogue_number_after_reopen(fx, monkeypatch, number, independent):
    goal, _ = await first_two(fx, monkeypatch)  # The collection already used Bookshelf 45.
    reopen(fx)
    verifier = await replicate(fx, goal)
    result = dict(SECOND, evidence=f"Bookshelf #{number} | leaf 9")
    row = fx.mind.outcomes.record(verifier, status="done", result=result)
    assert row.result_metadata["research_review"]["assessment"] == (
        "corroborated" if independent else "same_source"
    )
    fx.mind.faculties["outreach"] = True
    fx.mind._tend_goals(fx.mind.clock())
    assert (fx.store.get(goal.id).outcome == "done") == independent
    assert bool(fx.mind._pending_findings(fx.mind.clock())) == independent
