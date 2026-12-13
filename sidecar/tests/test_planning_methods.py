"""Opt-in strategy search, actual deliberation wiring, checks and reversal."""
from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from colonymind.mind import deliberate, planning_methods, strategy, trial_cases, trial_score as score
from colonymind.mind.drives import research_candidate
from test_mind_drives_loop import DeliberationRouter, fx, idle, research  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401

KEYS = ["sources", "scope", "verify"]
MODEL = {"model_id": "planner", "model_revision": "1", "config_revision": "4",
         "function_role": "planning", "binding": "first"}


def synthetic(now, *, miss=None, incumbent=None, selected=KEYS, seed="123", weak="schedule"):
    run = score.campaign(seed, now, methods=True, incumbent=incumbent)
    score.record(run, json.dumps(selected), tokens=1, elapsed_ms=1)
    for index in range(score.calls(run) - 1):
        phase, arm, task = score.slot(run, index)
        wrong = ((arm == "reference" and task.family == weak)
                 or (arm == "challenger" and task.family == miss))
        score.record(run, "{}" if wrong else json.dumps(task.expected), tokens=10, elapsed_ms=1)
    run.update(calls=score.calls(run), model=strategy.signature(SimpleNamespace(**MODEL)))
    return run


def test_pairing_tool_choice_and_method_binding():
    now = datetime.now(timezone.utc)
    run = synthetic(now, incumbent=["scope"])
    assert run["reference"] == strategy.render(["scope"])
    assert len(run["rows"]) == 28
    assert score.grade(run)["decision"] == "confirm_in_trials"
    assert score.grade(synthetic(now, miss="tools"))["decision"] == "critical_miss"
    assert score.grade(synthetic(now, miss="revision"))["decision"] == "regression"
    run["selected"] = ["tools"]
    with pytest.raises(ValueError):
        score.grade(run)
    run["palette"] = "new"
    assert not score.supported(run)
    choices = set()
    for seed in range(40):
        task = trial_cases.build(seed, "tools")
        ident = task.expected["tool"]
        choices.add(ident)
        rows = task.data["tools"]
        eligible = [row for row in rows if row[1:5] ==
                    [task.data["account"], task.data["kind"], "original", "read"]]
        if ident is None:
            assert not eligible
        else:
            assert ident == sorted(eligible, key=lambda row: (row[5], row[0]))[0][0]
    assert None in choices and len(choices) > 1


@pytest.mark.parametrize("value", [None, "instructions", ["verify", "verify"], ["scope"],
                                   ["tools", "dependencies", "sources", "scope"], [], ["secret"], [1], [["tools"]]])
def test_only_new_compilable_programs(value):
    run = score.campaign("a", datetime.now(timezone.utc), methods=True, incumbent=["scope"])
    with pytest.raises(ValueError):
        score.record(run, json.dumps(value), tokens=50, elapsed_ms=3)
    assert "challenger" not in run


class Planner(DeliberationRouter):
    def __init__(self, *, change=False, malformed=False):
        super().__init__()
        self.system = []
        self.change = change
        self.malformed = malformed
        self.run = None

    async def complete(self, messages, context):
        assert context["workload"] == "background" and not context["allow_fallback"]
        if "response_schema" in context:
            self.system.append(messages[0]["content"])
            response = await super().complete(messages, context=context)
            vars(response).update(MODEL)
            if self.change:
                response.config_revision = "5"
            if self.malformed:
                response.content = "{}"
            return response
        if getattr(self, "confirmation", None):
            run = self.confirmation._read()["active"]
            _, arm, case = score.slot(run, len(run["rows"]))
            assert messages == score.request(run)
            text = "{}" if arm == "reference" and case.family == "schedule" else json.dumps(case.expected)
        elif not self.run:
            text = json.dumps(KEYS)
        else:
            _, arm, case = score.slot(self.run, self.run["calls"] - 1)
            text = "{}" if arm == "reference" and case.family == "schedule" else json.dumps(case.expected)
            self.run["calls"] += 1
        return SimpleNamespace(content=text, usage={"total_tokens": 50}, **MODEL)


@pytest.fixture
def pilot(fx, monkeypatch):
    monkeypatch.setenv("COLONYMIND_CAPABILITY_TRIALS", "1")
    monkeypatch.setenv("COLONYMIND_PLANNING_METHODS", "1")
    monkeypatch.setenv("COLONYMIND_RESEARCH_ROLE", "planning")
    fx.config["autonomy"] = "trusted"
    fx.router = Planner()
    fx.restart()
    return fx


def authorize(fx, miss=None):
    run = synthetic(fx.now, miss=miss)
    state = {"active": run}
    fx.mind.trials._end(state, fx.now)
    if not miss:
        repeat = synthetic(fx.now, seed="456")
        repeat.update(recheck=run["seed"], calls=28)
        state["active"] = repeat
        fx.mind.trials._end(state, fx.now)
    return fx.mind.trials.methods


async def submit(fx, topic):
    fx.mind.add_interest(topic)
    await idle(fx)
    row, = fx.mind.dispatch()
    fx.mind.bound(row["id"], "kanban:" + row["id"])
    return row


def finish(fx, row, summary="finding: 1903\nevidence: founding charter section 2"):
    return fx.mind.outcomes.record(row["id"], status="done", hermes_ref="kanban:" + row["id"], summary=summary)


async def test_campaign_then_real_corrections_undo_adoption(pilot):
    fx = pilot
    ctl = fx.mind.trials
    assert ctl.status()["expected"] == 29
    await ctl._step()
    fx.router.run = ctl._read()["active"]
    for _ in range(28):
        await ctl._step()
    assert ctl.status()["last"]["decision"] == "confirm_in_trials"
    assert ctl.status()["expected"] == 28 and not ctl.methods.reserve()
    assert len(fx.store.intentions(types=["capability_trial"])) == 29
    original = ctl.status()["last"]["seed"]
    fx.shift(hours=25)
    fx.restart()
    ctl = fx.mind.trials
    fx.router.confirmation = ctl
    for _ in range(28):
        await ctl._step()
    assert ctl.status()["last"]["recheck"] == original
    assert ctl.status()["last"]["decision"] == "advance_in_trials"
    assert ctl.status()["planning_method"]["phase"] == "canary"
    assert len(fx.store.intentions(types=["capability_trial"])) == 57
    assert not fx.mind.dispatch()
    fx.restart()
    first = await submit(fx, "local history")
    assert strategy.render(KEYS) in fx.router.system[-1]
    assert strategy.render(KEYS) not in first["body"]
    assert "evidence:" in first["body"]
    ctl = fx.mind.trials.methods
    assert not ctl.reserve()
    assert finish(fx, first).verified == "check"
    assert ctl.review()["checked"] == 1
    fx.shift(hours=16)
    second = await submit(fx, "maps of the coast")
    assert strategy.render(KEYS) in fx.router.system[-1]
    finish(fx, second, "finding: February\nevidence: map 291")
    assert ctl.review()["phase"] == "active"
    assert ctl.incumbent() == KEYS
    assert first["id"] not in json.dumps(ctl.status())
    fx.restart()
    fx.mind.outcomes.rate(first["id"], "wrong")
    # Negative feedback may postpone the next task. Exercise the planner
    # directly to check the system message without bypassing the ranker.
    candidate = research_candidate(topic="paper", why="test", sources=[], salience=1, now=fx.now)
    concern, _ = fx.mind.concerns.bump(drive="curiosity", kind="interest", summary=candidate.title,
                                    salience=1, dedup_key=candidate.dedup_key, detail=candidate.as_detail())
    await fx.mind.deliberation.form(concern, candidate)
    assert fx.router.system[-1] == deliberate.SYSTEM
    assert fx.mind.trials.methods.status()["phase"] == "retired"
    assert fx.mind.trials.methods.incumbent() == []


@pytest.mark.parametrize("change,malformed,reason", [(True, False, "binding_changed"),
                                                    (False, True, "invalid_response")])
async def test_response_drift_falls_back_and_reverts(pilot, change, malformed, reason):
    ctl = authorize(pilot)
    pilot.router.change = change
    pilot.router.malformed = malformed
    row = await submit(pilot, "town charter")
    assert ctl.status()["reason"] == reason
    assert "from sources you can cite" in row["body"]
    assert not ctl.reserve()


async def test_unsupported_finding_is_not_a_success(pilot):
    ctl = authorize(pilot)
    row = await submit(pilot, "garden architecture")
    finish(pilot, row, "finding: 1603")
    assert ctl.review()["reason"] == "missing_evidence"


async def test_goal_tracks_existing_receipts_and_step_corrections(pilot):
    ctl = authorize(pilot)
    topic = "local history"
    pilot.router.proposals[topic] = dict(research(topic), steps=["Read charter", "Compare deed"])
    pilot.mind.add_interest(topic)
    await idle(pilot)
    pilot.shift(minutes=1)
    await idle(pilot)
    first, = pilot.mind.dispatch()
    pilot.mind.bound(first["id"], "kanban:" + first["id"])
    assert ctl.review()["rows"] == [first["parent_goal_id"]]
    finish(pilot, first)
    pilot.shift(minutes=2)
    await idle(pilot)
    second, = pilot.mind.dispatch()
    assert ctl.review()["checked"] == 0
    pilot.mind.bound(second["id"], "kanban:" + second["id"])
    finish(pilot, second, "finding: A match.\nevidence: deed 122")
    await idle(pilot)
    assert ctl.review()["checked"] == 1
    pilot.mind.outcomes.rate(first["id"], "wrong")
    assert ctl.review()["reason"] == "corrected_step"


def test_disabled_expired_or_interrupted(pilot, monkeypatch):
    ctl = authorize(pilot, miss="tools")
    assert not ctl.reserve()
    ctl = authorize(pilot)
    monkeypatch.delenv("COLONYMIND_PLANNING_METHODS")
    assert not ctl.reserve()
    monkeypatch.setenv("COLONYMIND_PLANNING_METHODS", "1")
    assert ctl.reserve() and not ctl.reserve()
    pilot.restart()
    pilot.shift(minutes=6)
    assert not pilot.mind.trials.methods.reserve()
    assert ctl.status()["reason"] == "interrupted"


def test_expiry_returns_to_baseline(pilot):
    ctl = authorize(pilot)
    pilot.shift(days=15)
    assert ctl.incumbent() == []
    assert ctl.status()["reason"] == "lease_expired"


async def test_busy_planner_defers_without_charging(pilot, monkeypatch):
    from colonymind.mind import inference_window

    async def busy():
        return False

    monkeypatch.setattr(inference_window, "available", busy)
    await pilot.mind.trials._step()
    assert not pilot.mind.trials._read()
    assert not pilot.store.intentions(types=["capability_trial"])


def test_retest_regression_restores_baseline_without_advancing_against_weak_incumbent(pilot):
    ctl = authorize(pilot)
    assert ctl.incumbent() == KEYS
    run = synthetic(pilot.now, incumbent=KEYS, selected=["tools"], seed="abc", weak="evidence")
    assert score.grade(run)["decision"] == "confirm_in_trials"
    ctl.consider(run, score.grade(run))
    assert ctl.status()["reason"] == "retest_failed"
    assert not ctl.reserve()
    replay = synthetic(pilot.now, seed="def")
    ctl.consider(replay, score.grade(replay))
    assert not ctl.reserve()
    fresh = synthetic(pilot.now, selected=["tools"], seed="999")
    ctl.consider(fresh, score.grade(fresh))
    assert not ctl.reserve()
    fresh.update(calls=28, recheck="abc1")
    ctl.consider(fresh, score.grade(fresh))
    assert ctl.incumbent() == ["tools"]


def test_legacy_method_does_not_enter_production_and_palette_changes_retire(pilot, monkeypatch):
    ctl = pilot.mind.trials.methods
    ctl.consider({"version": 1}, {"decision": "advance_in_trials"})
    assert not ctl.reserve()
    authorize(pilot)
    monkeypatch.setattr(strategy, "PALETTE", "altered")
    assert not ctl.reserve()
    assert ctl.status()["reason"] == "method_changed"


def test_fresh_confirmation_can_disqualify_a_winner(pilot):
    original = synthetic(pilot.now)
    ctl = pilot.mind.trials
    data = {"active": original}
    ctl._end(data, pilot.now)
    saved = data["history"][-1]
    assert not ctl.methods.reserve()
    for run in (score.campaign("123", pilot.now, methods=True),
                score.campaign("456", pilot.now, methods=True, incumbent=["scope"]),
                score.campaign("456", pilot.now)):
        assert not score.confirm(run, saved)
    repeat = score.campaign("456", pilot.now, methods=True)
    assert score.confirm(repeat, saved)
    assert repeat["model"] == original["model"] and repeat["selected"] == original["selected"]
    assert score.calls(repeat) == 28
    for i in range(28):
        _, arm, task = score.slot(repeat, i)
        fail = (arm == "reference" and task.family == "schedule") or (
            arm == "challenger" and task.family == "audience")
        score.record(repeat, "{}" if fail else json.dumps(task.expected), tokens=10, elapsed_ms=1)
        repeat["calls"] += 1
    data["active"] = repeat
    ctl._end(data, pilot.now)
    assert data["history"][-1]["decision"] == "critical_miss"
    assert not ctl.methods.reserve()
    assert not score.confirm(score.campaign("789", pilot.now, methods=True), data["history"][-1])
