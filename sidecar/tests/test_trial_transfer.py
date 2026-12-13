"""Structural transfer, independent oracles, sealed feedback and reversible field use."""
from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from colonymind.mind import strategy, trial_cases as cases, trial_learning, trial_score as score, trial_transfer
from test_mind_drives_loop import fx  # noqa: F401
from test_mind_loop import pinned_clock  # noqa: F401
from test_planning_methods import MODEL, Planner, finish, pilot, submit  # noqa: F401

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def new(seed="abcd", **kw):
    return score.campaign(seed, NOW, methods=True, transfer=True, **kw)


def solve(family, data):
    """Cross-check generated answers from the records alone."""
    if family == "schedule":
        pending = sorted(data["priority"], key=lambda k: (-data["priority"][k], k))
        order = []
        while pending:
            selected = next(k for k in pending if all(a in order for a, b in data["links"] if b == k))
            order.append(selected)
            pending.remove(selected)
        return {"allocation": order}
    if family == "evidence":
        observations = {}
        for key, source, value in data["entries"]:
            if key not in data["withdrawn"]:
                observations[source] = value
        return {"independent": len(observations),
                "agreed": len(observations) > 1 and min(observations.values()) == max(observations.values())}
    if family == "revision":
        readings = {}
        for key, _, value in sorted(data["readings"]):
            if key != data["retired"]:
                readings[key] = value
        return {"peak": max(readings.values())}
    if family == "audience":
        return {"share": sorted(doc for doc, readers in data["documents"].items()
                                if {data["recipient"], "any"}.intersection(readers))}
    if family == "delivery":
        events = [(n, status) for parcel, n, status in data["events"] if parcel == data["parcel"]]
        return {"received": (max(events)[0], "signed") in events}
    if family == "tradeoff":
        routes = sorted(data["routes"], key=lambda r: (r[2], -r[3], r[0]))
        return {"route": next((k for k, cost, _, n in routes if n >= 3 and cost <= data["budget"]), None)}
    assert family == "tools"
    reads = sorted(data["endpoints"], key=lambda row: (row[3], row[0]))
    return {"endpoint": next((k for k, v, op, _ in reads if v == 2 and op == "get" and k in data["authorized"]), None)}


@pytest.mark.parametrize("family", cases.METHOD_SKILLS)
def test_new_structures_recompute_and_pair(family):
    for seed in range(64):
        case = trial_transfer.holdout(seed, family)
        assert case == trial_transfer.holdout(seed, family)
        assert case.data.keys().isdisjoint(cases.build(seed, family).data.keys())
        assert case.score(json.dumps(solve(family, case.data))) == "pass"
        assert case.score('{}') == "format"
    i = 2 * cases.METHOD_SKILLS.index(family)
    run = new()
    _, arm, screen = score.slot(run, i)
    phase, other, held = score.slot(run, i + 14)
    _, same, again = score.slot(run, i + 15)
    assert phase == "holdout" and arm == same and arm != other
    assert held == again and held != screen and held.family == screen.family
    assert screen == score.slot(score.campaign(run["seed"], NOW, methods=True), i)[2]


def exercise(run, failures=(), selection=("sources",)):
    run["model"] = "test-model"
    if not run.get("recheck"):
        score.record(run, json.dumps(selection), tokens=1, elapsed_ms=1)
    for i in range(28):
        phase, arm, task = score.slot(run, i)
        answer = "invalid-answer" if (phase, arm, task.family) in failures else json.dumps(task.expected)
        score.record(run, answer, tokens=100, elapsed_ms=1)
    run["calls"] = score.calls(run)
    report = score.grade(run)
    return dict(report, model=run["model"])


def test_changing_only_holdout_can_block_promotion_but_never_changes_feedback():
    won, blocked = new(), new()
    misses = [(phase, "reference", "schedule") for phase in score.ROUNDS]
    good = exercise(won, misses)
    bad = exercise(blocked, misses + [("holdout", "challenger", "evidence")])
    assert good["decision"] == "confirm_in_trials" and bad["decision"] == "critical_miss"
    assert score.feedback(won, good) == score.feedback(blocked, bad)
    previous = score.feedback(blocked, bad)
    proposal = score.proposal(new(previous=previous))
    expected = {"choice": ["sources"], "reference": {"schedule": "format"}, "challenger": {}}
    assert json.loads(proposal[1]["content"])["previous_failures"] == {"screen_misses": [expected]}
    for hidden in ("test-model", "critical_miss", "invalid-answer", won["seed"], won["palette"]):
        assert hidden not in json.dumps(proposal)
    assert all(("diagnosis" in row) == (row["round"] == "screen") for row in won["rows"])


def test_legacy_and_transfer_are_never_mixed_and_changed_inputs_are_rejected():
    run = new()
    first = exercise(run, [(phase, "reference", "schedule") for phase in score.ROUNDS])
    assert run["palette"] != strategy.PALETTE
    assert not score.confirm(score.campaign("bc", NOW, methods=True), first)
    assert not score.confirm(new("bc"), dict(first, suite="unknown"))
    assert not score.confirm(new("bc"), dict(first, palette=strategy.PALETTE))
    assert not score.supported(dict(run, suite="unknown"))
    assert not score.supported(dict(run, palette=strategy.PALETTE))
    with pytest.raises(ValueError):
        score.campaign("bc", NOW, transfer=True)
    for key, value in (("diagnosis", "wrong"), ("request", "changed")):
        prior = run["rows"][0][key]
        run["rows"][0][key] = value
        with pytest.raises(ValueError):
            score.grade(run)
        run["rows"][0][key] = prior
    run.update(selected=["scope"], challenger=strategy.render(["scope"]))
    with pytest.raises(ValueError):
        score.grade(run)


def test_bounded_search_avoids_repeats_and_respects_confirmation():
    prior, selected = {}, []
    for i in range(4):
        run = new(str(i), previous=prior)
        report = exercise(run, [("screen", "challenger", "schedule")])
        assert report["selection"] not in selected
        if i:
            assert report["proposed"] == ["sources"]
        selected.append(report["selection"])
        prior = score.feedback(run, report)
        assert len(prior["screens"]) == min(i + 1, trial_learning.MEMORY)
    assert selected[1] == ["dependencies", "sources"]
    assert not new("c", previous=prior, incumbent=["scope"])["history"]
    assert not new("c", previous=dict(prior, palette="changed"))["history"]
    first = new("d", previous=prior)
    result = exercise(first, [(phase, "reference", "schedule") for phase in score.ROUNDS])
    repeat = new("e", previous=score.feedback(first, result))
    assert score.confirm(repeat, result)
    assert repeat["selected"] == first["selected"] and score.calls(repeat) == 28
    assert "proposed" not in repeat
    assert exercise(repeat, [("holdout", "challenger", "tools")])["decision"] == "critical_miss"


class AdaptivePlanner(Planner):
    """Isolate a learnable scope error. Other skills are held constant."""

    def __init__(self):
        super().__init__()
        self.proposals_seen = []

    async def complete(self, messages, context):
        if "response_schema" in context:
            return await super().complete(messages, context)
        run = self.trials._read()["active"]
        assert messages == score.request(run)
        if "challenger" not in run:
            feedback = json.loads(messages[1]["content"])["previous_failures"]
            self.proposals_seen.append(feedback)
            screens = feedback.get("screen_misses", [])
            changed = any(s["challenger"].get("audience") == "overshared" for s in screens)
            answer = ["scope"] if changed else ["sources"]
        else:
            _, _, case = score.slot(run, len(run["rows"]))
            answer = case.expected  # Perfect controls on the six unrelated skills.
            if case.family == "audience":
                # Derive all scope answers directly from the records in the request.
                data = json.loads(messages[1]["content"].split("\n")[-1])
                careful = strategy.CLAUSES["scope"] in messages[0]["content"]
                if "facts" in data:
                    answer = {"share": sorted(row["id"] for row in data["facts"]
                                              if not careful or row["audience"] in {data["room"], "public"})}
                else:
                    answer = solve("audience", data) if careful else {"share": sorted(data["documents"])}
        return SimpleNamespace(content=json.dumps(answer), usage={"total_tokens": 100}, **MODEL)


async def test_restart_screen_learning_two_new_rounds_canary_then_correction(pilot, monkeypatch):
    monkeypatch.setenv("COLONYMIND_TRIAL_TRANSFER", "1")
    pilot.router = AdaptivePlanner()
    seeds = set()
    for day, calls in enumerate((29, 29, 28)):
        if day:
            pilot.shift(hours=25)
        pilot.restart()
        ctl = pilot.router.trials = pilot.mind.trials
        assert ctl.status()["expected"] == calls
        for _ in range(calls):
            await ctl._step()
        status = ctl.status()
        assert status["interruption"] is None
        report = status["last"]
        assert report["suite"] == trial_transfer.SUITE
        assert report["seed"] not in seeds
        seeds.add(report["seed"])
        if day == 0:
            assert report["decision"] == "critical_miss"
            assert report["challenger"]["passed"] == report["reference"]["passed"] == 12
            assert not ctl.methods.reserve()
        else:
            assert report["decision"] == ("confirm_in_trials" if day == 1 else "advance_in_trials")
            assert report["reference"]["passed"] == 12 and report["challenger"]["passed"] == 14
            assert report["selection"] == ["scope"]
            if day == 1:
                assert not ctl.methods.reserve()
    assert pilot.router.proposals_seen == [
        {},
        {"screen_misses": [{"choice": ["sources"], "reference": {"audience": "overshared"},
                            "challenger": {"audience": "overshared"}}]},
    ]
    rows = pilot.store.intentions(types=["capability_trial"])
    assert len(rows) == 86 and sum(row.cost_tokens for row in rows) == 8600
    assert not pilot.mind.dispatch()
    pilot.restart()
    assert pilot.mind.trials.methods.status()["phase"] == "canary"
    first = await submit(pilot, "local history")
    assert strategy.render(["scope"]) in pilot.router.system[-1]
    assert finish(pilot, first).verified == "check"
    assert pilot.mind.trials.methods.review()["checked"] == 1
    pilot.restart()
    pilot.mind.outcomes.rate(first["id"], "wrong")
    assert not pilot.mind.trials.methods.reserve()
    assert pilot.mind.trials.methods.status()["phase"] == "retired"


async def test_feature_toggle_aborts_pending_trial_without_advancing(pilot, monkeypatch):
    monkeypatch.setenv("COLONYMIND_TRIAL_TRANSFER", "1")
    await pilot.mind.trials._step()
    assert pilot.mind.trials._read()["active"]["suite"] == trial_transfer.SUITE
    monkeypatch.delenv("COLONYMIND_TRIAL_TRANSFER")
    pilot.restart()
    await pilot.mind.trials._step()
    status = pilot.mind.trials.status()
    assert not status["last"] and status["interruption"]["calls"] == 1
    assert not pilot.mind.trials.methods.reserve()
    pilot.shift(hours=25)
    pilot.restart()
    await pilot.mind.trials._step()
    legacy = pilot.mind.trials._read()["active"]
    assert "suite" not in legacy and legacy["palette"] == strategy.PALETTE
