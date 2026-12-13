"""A reviewer may quote complete outcomes while withholding both drafts."""
import pytest

from colonymind.mind import project_execution as execution
from colonymind.secrets.vault import Vault
from test_mind_loop import pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, PLAN, fx, submit  # noqa: F401
from test_project_sequence import BASIS, SECOND, card, review, sequence_on  # noqa: F401

CONCERN = ('result: Reconciliation needs a rule\nstatus: concern\n'
           'claim 1: "Compare totals after excluding duplicate entries."\n'
           'claim 2: "Each invoice contributes exactly once."\n'
           'reason: Neither check identifies what counts as a duplicate.\n'
           'next: Confirm the matching rule before reconciliation.\n' + BASIS)


@pytest.mark.parametrize("quoted_basis", [True, False])
async def test_quoted_concern_keeps_original_and_withholds_drafts(fx, monkeypatch, quoted_basis):
    plan, _, _, task = await review(fx)
    report = CONCERN
    if quoted_basis:
        report = report.replace(BASIS, 'basis S1: "invoice registration"\nbasis S2: "invoice totals"')
    parse = execution.sequence.lines
    reads = []

    def track(text):
        if text == report:
            reads.append(text)
        return parse(text)

    monkeypatch.setattr(execution.sequence, "lines", track)
    row = submit(fx, task, report, receipt="C")
    meta = row.result_metadata[execution.TYPE]
    assert meta["assessment"] == "supported" and meta["judgment"] == "concern" and reads == [report]
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")
    assert fx.mind.ideas.open(meta["artifact_ref"])["report"] == report
    packet = card(fx, plan)
    assert "Confirm the matching rule" in packet and ARTIFACT not in packet and SECOND not in packet
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    fx.commitments.update(fx.a["id"], status="cancelled")
    assert card(fx, plan) == PLAN.splitlines()[0]


@pytest.mark.parametrize("report", [
    CONCERN.replace("concern", "consistent"),
    CONCERN.replace("exactly once", "twice"),
    CONCERN.replace("Compare totals after excluding duplicate entries.", "Compare totals"),
    CONCERN.replace("Each invoice contributes exactly once.", "Load a duplicate invoice and compare the balance."),
    CONCERN.replace("invoice registration", '"invoice totals"'),
    CONCERN.replace("invoice registration", '"invoice"'),
    CONCERN + "\nstatus: consistent",
    CONCERN + "\nrepair: part 2",
])
async def test_quoted_outcomes_cannot_approve_repair_or_bypass_attribution(fx, monkeypatch, report):
    monkeypatch.setenv("COLONYMIND_PROJECT_REPAIR", "1")
    _, _, _, task = await review(fx)
    assert "repair: part 2" in task["body"]
    last = submit(fx, task, report, receipt="C")
    assert last.status == "failed" and "artifact_ref" not in last.result_metadata[execution.TYPE]
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()


async def test_quoted_concern_after_withdrawal_is_stale(fx):
    _, _, _, task = await review(fx)
    fx.mind.bound(task["id"], "C")
    fx.commitments.update(fx.b["id"], status="cancelled")
    row = fx.mind.outcomes.record(task["id"], status="done", summary=CONCERN, hermes_ref="C")
    assert row.result_metadata[execution.TYPE] == {"assessment": "stale"}
