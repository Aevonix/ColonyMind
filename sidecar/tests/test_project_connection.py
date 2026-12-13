"""A small connection check for project records prior to joint synthesis."""
import json
from types import SimpleNamespace

import pytest

from colonymind.mind import project_connection as connection
from test_grounded_ideas import env  # noqa: F401
from test_grounded_ideas_commitments import commitments  # noqa: F401
from test_idea_discovery import advance, inputs, restart
from test_mind_loop import OWNER, Fixture, pinned_clock  # noqa: F401
from test_project_ideas import enabled, pair  # noqa: F401


@pytest.fixture(autouse=True)
def activate(enabled, monkeypatch):
    monkeypatch.setenv("COLONYMIND_PROJECT_CONNECTION", "1")


def intercept(env, monkeypatch, result):
    observations = []
    send = env.model.complete

    async def complete(messages, **kwargs):
        if kwargs["context"]["task"] != connection.TASK:
            return await send(messages, **kwargs)
        observations.append((messages, kwargs))
        return SimpleNamespace(content=json.dumps({"relation": result}),
                               usage={"total_tokens": 87}, cost_usd=0, model_id="observer")

    monkeypatch.setattr(env.model, "complete", complete)
    return observations


@pytest.mark.parametrize("kind", ["dependency", "joint_decision", "separate", "partial", "unexpected"])
async def test_relation_precedes_full_planning_only(env, commitments, monkeypatch, kind):
    a, b = pair(env, commitments)
    calls = intercept(env, monkeypatch, kind)
    await advance(env, 3 * 1440)
    assert len(calls) == 1
    messages, options = calls[0]
    assert options["context"] == connection.context()
    assert options["context"]["allow_fallback"] is False
    assert sorted(json.loads(messages[1]["content"])) == sorted([a["description"], b["description"]])
    report = env.ideas.meta()["last_discovery"]
    assert report["cost_tokens"] >= 87
    connected = kind in ("dependency", "joint_decision")
    assert bool(env.ideas.catalog()) is connected
    assert report["model_calls"] == 1 + int(connected)
    assert env.model.calls == int(connected)
    assert bool(report["failure"]) is (kind == "unexpected")
    assert not env.queue.calls
    if connected:
        assert set(inputs(env)) == {a["id"], b["id"]}
    elif kind != "unexpected":
        restart(env)
        env.model.rewrite = lambda offers: offers
        await advance(env, 3 * 1440)
        assert inputs(env) == [a["id"]]
        assert env.model.calls == 1 and len(calls) == 1


async def test_stale_work_is_not_released(env, commitments, monkeypatch):
    a, _ = pair(env, commitments)
    send = env.model.complete

    async def complete(messages, **kwargs):
        if kwargs["context"]["task"] == connection.TASK:
            commitments.update(a["id"], status="cancelled")
            return SimpleNamespace(content='{"relation":"dependency"}', usage={"total_tokens": 34}, cost_usd=0)
        return await send(messages, **kwargs)

    monkeypatch.setattr(env.model, "complete", complete)
    await advance(env, 3 * 1440)
    assert not env.ideas.catalog() and not env.queue.calls


@pytest.mark.parametrize("value", ["null", "{}", '{"relation":true}', '{"relation":"dependency","extra":"ok"}'])
def test_only_one_known_relation(value):
    with pytest.raises(ValueError):
        connection.connected(value)
