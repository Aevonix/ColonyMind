"""A shuffle of one repeated target has exactly the same loss on every row."""
from datetime import datetime, timedelta, timezone

from colonymind.initiatives.store import InitiativeStore
from colonymind.turns import TurnIdempotencyLedger
import test_plasticity_contact_reply_timing as contacts
import test_plasticity_reply_timing as timing
import test_plasticity_salience_live as salience

GATE = datetime(2026, 9, 24, tzinfo=timezone.utc)
H = timedelta(hours=1)


def no_gain(runtime, name):
    driver = runtime.loaded[name].driver
    examples = list(driver.rows.examples())
    assert len({row["label"] for row in examples}) == 1
    result, = runtime.run()
    assert result["result"] == "dropped"
    assert runtime.pin(name, "owner").closure.mode == "base"
    assert "specificity" in driver.last_report.failed


def test_constant_useful_ratings(tmp_path):
    store = InitiativeStore(state_dir=tmp_path)
    service = salience.runtime(tmp_path, [GATE + 90 * H])
    try:
        for i in range(-34, 30):
            salience.intention(store, service, f"item-{i}", GATE + 3 * i * H,
                               verdict="useful", salience=.8)
        no_gain(service, salience.NAME)
    finally:
        service.close()
        store.close()


def test_no_owner_replies(tmp_path):
    ledger = TurnIdempotencyLedger(tmp_path / "turn-idempotency.db")
    timing.turn(ledger, "initial", GATE - 73 * H)
    service = timing.runtime(tmp_path, [GATE + 33 * H])
    try:
        no_gain(service, "timing")
    finally:
        service.close()


def test_no_contact_replies(tmp_path):
    contacts.contacts(tmp_path)
    log = contacts.comms(tmp_path)
    for i in range(-32, 30):
        contacts.talk(log, "cid-sam", "out", GATE + 3 * i * H)
    service = contacts.service(tmp_path, clock=lambda: GATE + 120 * H)
    try:
        no_gain(service, "contacts")
    finally:
        service.close()


def test_seed_comparison_pairs_examples_before_averaging():
    import numpy as np
    from colonymind.plasticity.gates import mean_gain_lower, paired_control_gains

    # Repeated non-binary fractions need not have exactly that same floating-point mean.
    same = np.array([.1, .2, .3, .41])
    tied = paired_control_gains(np.tile(same, (8, 1)), same)
    np.testing.assert_array_equal(tied, np.zeros_like(same))
    assert mean_gain_lower(tied) == 0

    losses = np.array([[1., 0., .75], [.5, .25, .75]])
    delta = paired_control_gains(losses, np.array([.25, .25, .75]))
    np.testing.assert_array_equal(delta, [.5, -.125, 0.])
    assert mean_gain_lower(delta) < 0  # A positive average alone does not qualify.
    assert mean_gain_lower(paired_control_gains(losses, np.zeros(3))) > 0


def test_mismatched_controls_cannot_broadcast_across_examples():
    import numpy as np
    import pytest
    from colonymind.plasticity.gates import paired_control_gains

    for controls in (np.empty((0, 3)), np.empty((4, 1)), np.empty(3), np.empty((4, 1, 3))):
        with pytest.raises(ValueError, match="per seed and example"):
            paired_control_gains(controls, np.ones(3))
