"""A fresh attempt to replace the same incumbent after a blocked confirmation."""
import copy

import pytest

from colonymind.mind import trial_score as score
from test_mind_drives_loop import fx  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_planning_methods import KEYS, authorize, finish, pilot, submit, synthetic  # noqa: F401


@pytest.mark.parametrize("outcome", ["ready", "corrected", "reserved", "unsettled", "interrupted", "failed"])
async def test_unapplied_win_can_only_earn_a_fresh_recheck(pilot, outcome):
    authorize(pilot)
    ctl = pilot.mind.trials
    pilot.shift(hours=25)
    original = synthetic(pilot.now, incumbent=KEYS, selected=["dependencies"], seed="cab7")
    ctl._end(dict(ctl._read(), active=original), pilot.now)
    pilot.shift(hours=25)
    pilot.restart()
    ctl = pilot.router.confirmation = pilot.mind.trials
    for _ in range(28):
        await ctl._step()
    report = ctl.status()["last"]
    assert report["decision"] == "advance_in_trials"
    assert report["recheck"] == original["seed"]
    assert ctl.methods.review()["phase"] == "canary"
    assert ctl.methods.incumbent() == KEYS
    assert ctl.status()["expected"] == 29

    first = await submit(pilot, "bridge repairs")
    finish(pilot, first)
    assert ctl.methods.review()["checked"] == 1
    pilot.shift(hours=16)
    finish(pilot, await submit(pilot, "book grants"), "finding: twelve\nevidence: grants digest 8")
    assert ctl.methods.review()["phase"] == "active"
    pilot.shift(hours=25)
    pilot.restart()
    ctl = pilot.router.confirmation = pilot.mind.trials
    assert ctl.status()["expected"] == 28 and ctl.methods.incumbent() == KEYS
    if outcome == "corrected":
        pilot.mind.outcomes.rate(first["id"], "wrong")
        assert ctl.methods.review()["phase"] == "retired"
    elif outcome == "reserved":
        assert ctl.methods.reserve()
    elif outcome == "unsettled":
        await submit(pilot, "print registers")
    elif outcome == "interrupted":
        await ctl._step()
        state = ctl._read()
        state["active"]["pending"] = True
        ctl._write(state)
        pilot.restart()
        ctl = pilot.mind.trials
        await ctl._step()
        assert ctl.status()["interruption"]["reason"] == "interrupted_or_expired"
    if outcome not in {"ready", "failed"}:
        assert ctl.status()["expected"] == 29
        assert ctl.methods.incumbent() != original["selected"]
        return

    data = ctl._read()
    assert data["blocked_pilot"] == ctl.methods.review()["pilot"]
    for pilot_id in (None, "unrelated"):
        run = score.campaign("abc8", pilot.now, methods=True, incumbent=KEYS)
        ctl._confirm(run, dict(data, blocked_pilot=pilot_id))
        assert not run.get("recheck")
    for key, value in (("seed", report["seed"]), ("model", "other"), ("selection", ["tools"]),
                       ("recheck", "another"), ("decision", "regression"), ("palette", "new")):
        changed = copy.deepcopy(data)
        changed["history"][-1][key] = value
        run = score.campaign(report["seed"] if key == "seed" else "abc8", pilot.now,
                             methods=True, incumbent=KEYS)
        ctl._confirm(run, changed)
        assert not run.get("recheck")

    if outcome == "failed":
        original_call = pilot.router.complete

        async def miss_critical(messages, context):
            reply = await original_call(messages, context)
            active = ctl._read()["active"]
            _, arm, case = score.slot(active, len(active["rows"]))
            if arm == "challenger" and case.family == "evidence":
                reply.content = "{}"
            return reply

        pilot.router.complete = miss_critical

    await ctl._step()
    attempt = ctl._read()["active"]
    assert attempt["recheck"] == original["seed"]
    assert attempt["seed"] not in {report["seed"], original["seed"]}
    assert attempt["model"] == original["model"] and attempt["selected"] == original["selected"]
    assert ctl.methods.incumbent() == KEYS
    for _ in range(27):
        await ctl._step()
    if outcome == "failed":
        assert ctl.status()["last"]["decision"] == "critical_miss"
        assert ctl.methods.incumbent() == KEYS and ctl.methods.review()["phase"] == "active"
    else:
        assert ctl.methods.incumbent() == original["selected"]
        assert ctl.methods.review()["phase"] == "canary"
        assert ctl.methods.review()["rows"] == []
    assert "blocked_pilot" not in ctl._read()
    assert ctl.status()["expected"] == 29
    assert len(pilot.store.intentions(types=["capability_trial"])) == 56
