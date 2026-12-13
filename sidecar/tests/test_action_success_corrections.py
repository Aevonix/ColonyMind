"""A verified completion can receive an explicit adverse verdict after dispatch."""
import pytest

from colonymind.initiatives.store import InitiativeStore
from colonymind.mind.outcomes import Outcomes
from colonymind.plasticity import builds
from colonymind.plasticity.learners.action_success import gate_week, note
from test_plasticity_action_success import HOUR, NOW, planted, runtime, task


@pytest.mark.parametrize("verdict", ["wrong", "not_useful", "useful"])
@pytest.mark.parametrize("observed", [False, True])
def test_correction_rechecks_an_admitted_completion_without_rewriting_history(tmp_path, verdict, observed):
    now = [NOW + 7 * 24 * HOUR if gate_week(NOW) else NOW]
    store = InitiativeStore(state_dir=tmp_path)
    service = runtime(tmp_path, now)
    try:
        outcomes = Outcomes(store, clock=lambda: now[0])
        row = task(store, now[0])
        note(service, "success", row, now[0])
        now[0] += HOUR
        settled = outcomes.record(row.id, status="done", summary="finding: five entries")
        assert settled.verified == "check" and settled.outcome == "done"
        driver = service.loaded["success"].driver
        driver.period()
        assert driver.build().rows == 1
        if observed:
            driver.poll(service)
        now[0] += HOUR
        outcomes.rate(row.id, verdict)
        assert store.get(row.id).outcome == "done"
        service.close()
        service = runtime(tmp_path, now)
        driver = service.loaded["success"].driver
        driver.poll(service)
        trained = builds.training_rows(driver.objective, driver.store.current_manifests(), driver.source)
        assert [item.label for item in trained] == ([1] if verdict == "useful" else [])
        assert driver.build().rows == len(trained)
        record, = service.loaded["success"].comparator.records()
        if observed or verdict == "useful":
            assert record["outcome"]["observed"] == 1
        else:
            assert record["outcome"] is None
    finally:
        service.close()
        store.close()


def test_shuffling_identical_targets_cannot_win_specificity(tmp_path):
    store = InitiativeStore(state_dir=tmp_path)
    try:
        planted(store)
        outcomes = Outcomes(store, clock=lambda: NOW)
        for row in store.intentions(status=["done"], kind=["task"], limit=900):
            outcomes.rate(row.id, "wrong")
    finally:
        store.close()
    service = runtime(tmp_path, [NOW])
    try:
        driver = service.loaded["success"].driver
        assert [row["label"] for row in driver.rows.examples()] == [0] * 252
        result, = service.run()
        assert result["result"] != "promoted"
        assert "specificity" in driver.last_report.failed
        assert service.pin("success", "owner").closure.mode == "base"
    finally:
        service.close()
