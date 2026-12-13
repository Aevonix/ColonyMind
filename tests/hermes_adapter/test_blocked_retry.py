"""Input requests after a retry retain the current run's reason and the board's failure history."""

from types import SimpleNamespace

import pytest


def replace(row, **fields):
    return SimpleNamespace(**{**vars(row), **fields})


@pytest.fixture
def retry():
    """A failed launch followed by a clean worker asking for input on its next claim."""
    error = "profile unavailable"
    task = SimpleNamespace(id="work", status="blocked", block_kind="needs_input",
                           consecutive_failures=0, last_failure_error=error, max_retries=1,
                           result=None, completed_at=None)
    first = SimpleNamespace(id=1, outcome="spawn_failed", error=error, ended_at=200)
    last = SimpleNamespace(id=2, status="blocked", outcome="blocked", profile="default",
                           started_at=201, ended_at=202, error=None, summary="The container weight is missing.")
    runs = [first, last]
    kb = SimpleNamespace(list_runs=lambda conn, ref: runs if ref == task.id else [],
                         latest_summary=lambda conn, ref: None)
    return kb, None, task, last


def test_input_request_does_not_inherit_the_previous_run_error(retry):
    from colonymind_hermes.body import Body

    kb, conn, task, run = retry
    previous, latest = kb.list_runs(conn, task.id)
    assert latest == run and previous.error == task.last_failure_error == "profile unavailable"
    payload = Body._outcome(kb, conn, task, run, "shipment")
    assert payload["status"] == payload["outcome"] == "blocked" and payload["final"] is True
    assert payload["run"]["id"] == run.id and payload["block_kind"] == "needs_input"
    assert payload["error"] is payload["verified"] is None
    assert payload["summary"] == run.summary == "The container weight is missing."
    assert kb.list_runs(conn, task.id) == [previous, latest]
    assert task.last_failure_error == previous.error == "profile unavailable"


@pytest.mark.parametrize("kind", [None, "capability"])
def test_other_blocks_keep_existing_error_handling(retry, kind):
    from colonymind_hermes.body import Body

    kb, conn, task, run = retry
    report = Body._outcome(kb, conn, replace(task, block_kind=kind), run, "shipment")
    assert report["block_kind"] == kind and report["error"] == task.last_failure_error


def test_only_an_identified_earlier_failure_can_be_disregarded(retry):
    from colonymind_hermes.body import Body

    kb, conn, task, run = retry
    failure = Body._outcome(kb, conn, task, replace(run, error="current failure"), "shipment")
    assert failure["error"] == "current failure" and failure["verified"] == "hermes_failure"
    other = replace(task, last_failure_error="unattributed")
    assert Body._outcome(kb, conn, other, run, "shipment")["error"] == "unattributed"
    for incomplete in (replace(run, summary=""), replace(run, ended_at=None), replace(run, id=run.id + 1)):
        assert Body._outcome(kb, conn, task, incomplete, "shipment")["error"] == task.last_failure_error
    exhausted = Body._outcome(kb, conn, replace(task, consecutive_failures=1),
                              replace(run, status="gave_up", outcome="gave_up"), "shipment")
    assert exhausted["outcome"] == "failed" and exhausted["final"] and exhausted["error"] == task.last_failure_error
