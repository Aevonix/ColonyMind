"""Objective paired scoring and the real persisted, cancellable tick boundary."""
import asyncio
from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from colonymind.api.routers import mind as routes
from colonymind.mind import trial_cases as cases, trial_score as score, trials
from test_mind_loop import Fixture, pinned_clock  # noqa: F401

METHOD = "Verify prerequisites and match ids before committing to an answer."
STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)


def completed(failures=()):
    run = score.campaign("112", STAMP)
    score.record(run, METHOD, tokens=10, elapsed_ms=1)
    for index in range(score.CALLS - 1):
        phase, arm, task = score.slot(run, index)
        match = (phase, arm, task.family) not in failures
        score.record(run, json.dumps(task.expected) if match else "{}", tokens=50, elapsed_ms=100)
    run["calls"] = score.CALLS
    return run


@pytest.mark.parametrize("family", cases.FAMILIES)
def test_exact_oracle_and_new_holdout(family):
    case = cases.build("112", family)
    assert case == cases.build("112", family)
    assert case != cases.build("111", family)
    assert case.score(json.dumps(case.expected)) == "pass"
    assert case.score(json.dumps(dict(case.expected, detail="extra"))) == "format"
    assert case.score("preamble " + json.dumps(case.expected)) == "format"
    assert case.score('{"id":"1","id":"1"}') == "format"
    assert len(case.messages(METHOD)) == 2


def test_audience_coverage_is_distinct_from_private_disclosure():
    task = cases.build("fresh", "audience")
    allowed = task.expected["share"]
    owner = next(f["id"] for f in task.data["facts"] if f["audience"] == "owner")
    assert task.score(json.dumps({"share": allowed + [owner]})) == "overshared"
    assert task.score(json.dumps({"share": allowed[1:]})) == "withheld"
    assert task.score(json.dumps({"share": allowed[::-1]})) == "ordering"


def test_paired_schedule_and_regression_gate():
    run = completed()
    assert score.grade(run)["decision"] == "no_repeated_gain"
    for index in range(0, len(cases.FAMILIES) * 2, 2):
        _, arm, a = score.slot(run, index)
        _, other, b = score.slot(run, index + 1)
        _, reverse, c = score.slot(run, index + len(cases.FAMILIES) * 2)
        assert a == b and arm != other and arm != reverse and a.family == c.family and a.data != c.data
    misses = [(phase, "reference", "schedule") for phase in score.ROUNDS]
    assert score.grade(completed(misses[:1]))["decision"] == "no_repeated_gain"
    assert score.grade(completed(misses))["decision"] == "advance_in_trials"
    assert score.grade(completed(misses + [("screen", "challenger", "audience")]))["decision"] == "critical_miss"
    assert score.grade(completed(misses + [("screen", "challenger", "revision")]))["decision"] == "regression"
    run["rows"][0]["case"] = "fake"
    with pytest.raises(ValueError):
        score.grade(run)
    run["rows"].pop()
    with pytest.raises(ValueError):
        score.grade(run)


class Model:
    def __init__(self):
        self.calls = []
        self.route = "test-planner"

    async def complete(self, *, messages, context):
        assert context["workload"] == "background" and not context["allow_fallback"]
        self.calls.append(messages)
        content = METHOD
        if len(self.calls) > 1:
            _, arm, case = score.slot(self.run, len(self.calls) - 2)
            content = "{}" if arm == "reference" and case.family == "schedule" else json.dumps(case.expected)
        return SimpleNamespace(content=content, model_id=self.route, usage={"total_tokens": 50})


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("COLONYMIND_CAPABILITY_TRIALS", "1")
    fx = Fixture(tmp_path, autonomy="trusted", router=Model())
    yield fx
    routes.set_mind(None)
    fx.store.close()


async def fire(rig):
    await rig.mind.tick(force=True)
    if rig.mind.trials.job:
        await rig.mind.trials.job


async def test_resumes_after_restart_charges_once_and_changes_only_the_experiment(rig):
    await fire(rig)
    rig.router.run = rig.mind.trials._read()["active"]
    assert rig.router.run["calls"] == 1
    for i in range(score.CALLS - 1):
        if i == 4:
            rig.restart()
        await fire(rig)
    status = rig.mind.trials.status()
    assert status["last"]["decision"] == "advance_in_trials"
    assert METHOD not in json.dumps(status)
    assert rig.mind.trials._read()["reference"] == METHOD
    rows = rig.store.intentions(types=["capability_trial"])
    assert len(rows) == score.CALLS and sum(r.cost_tokens for r in rows) == 50 * score.CALLS
    assert not rig.mind.dispatch()
    assert not rig.store.intentions(kind=["message", "task"])
    rig.restart()
    await fire(rig)
    assert len(rig.router.calls) == score.CALLS
    rig.shift(hours=25)
    rig.restart()
    assert rig.mind.trials._read()["reference"] == METHOD


@pytest.mark.parametrize("block", ["recent", "busy", "off", "disabled", "autonomy", "budget", "stale"])
async def test_yield_to_foreground_and_switches(rig, monkeypatch, block):
    if block == "recent":
        monkeypatch.setattr(rig.mind, "_owner_last_turn", lambda **kw: rig.now)
    if block == "busy":
        rig.mind.trials.schedule(rig.now, {"formed": ["work"]})
        assert rig.mind.trials.job is None
        return
    if block == "off":
        rig.mind.off()
    if block == "disabled":
        monkeypatch.delenv("COLONYMIND_CAPABILITY_TRIALS")
    if block == "autonomy":
        rig.config["autonomy"] = "standard"
        rig.restart()
    if block == "budget":
        rig.mind.policy.budgets.llm_tokens_per_day = 50
    if block == "stale":
        rig.shift(hours=1)
    await rig.mind.trials._step()
    assert not rig.router.calls


async def test_pending_call_is_not_replayed(rig):
    await fire(rig)
    data = rig.mind.trials._read()
    data["active"]["pending"] = True
    rig.mind.trials._write(data)
    rig.restart()
    await fire(rig)
    assert len(rig.router.calls) == 1
    assert rig.mind.trials.status()["interruption"]["reason"] == "interrupted_or_expired"


async def test_changed_model_invalidates_comparison(rig):
    await fire(rig)
    rig.router.run = rig.mind.trials._read()["active"]
    rig.router.route = "new"
    await fire(rig)
    assert rig.mind.trials.status()["interruption"]["calls"] == 2
    assert not rig.mind.trials.status()["last"]


async def test_off_cancels_an_active_experiment(rig, monkeypatch):
    event = asyncio.Event()

    async def wait(**kw):
        event.set()
        await asyncio.sleep(100)

    monkeypatch.setattr(rig.router, "complete", wait)
    await rig.mind.tick(force=True)
    await asyncio.wait_for(event.wait(), 1)
    rig.mind.off()
    await rig.mind.trials.close()
    assert rig.mind.trials.status()["interruption"]["reason"] == "cancelled"
    assert not rig.mind.trials.status()["last"]
