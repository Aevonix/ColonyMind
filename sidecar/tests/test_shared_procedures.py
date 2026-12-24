"""Reusable methods and host-authored briefs never expand recall."""
import json
import time
from types import SimpleNamespace

import pytest

from colonymind.api.routers import host
from colonymind.mind import transfer
from test_group_turns import CREW, assembled, world  # noqa: F401


@pytest.fixture
def mind(monkeypatch):
    lesson = SimpleNamespace(status="active", verified="check", kind="strategy", tier="warm",
                             title="Inference for PrivateCodename", when_to_use="Check the cache",
                             content="Keep the prefix stable with token MY_PRIVATE_KEY on host internal.",
                             evidence=["private receipt"], relayed=None)
    obj = SimpleNamespace(enabled=True, lessons=SimpleNamespace(enabled=True, served=lambda: [lesson]))
    monkeypatch.setattr(host, "_mind", lambda: obj)
    monkeypatch.setenv("COLONYMIND_GROUP_PROCEDURES", "1")
    return obj


@pytest.mark.parametrize("change", [
    {"status": "candidate"}, {"status": "retired"}, {"verified": "none"}, {"tier": "cold"},
    {"kind": "pitfall"}, {"evidence": []}, {"relayed": {"source": "operator"}},
    {"content": "Use this private code."}, {"title": "Secret", "when_to_use": "On call"},
])
def test_unverified_or_unrelated(mind, change):
    vars(mind.lessons.served()[0]).update(change)
    assert transfer.procedure(transfer.terms("Why is prefix caching slow?"), mind.lessons) == ""


async def test_room_sees_only_fixed_technique(world, mind, monkeypatch):
    query = "How can we improve prefix caching?"
    group = await assembled(world.app, metadata=CREW, message=query)
    advice = group["colonymind-procedures"]
    assert advice.endswith(transfer.METHODS[1].instruction)
    assert all(term not in advice for term in ("PrivateCodename", "MY_PRIVATE_KEY", "internal", "receipt"))
    assert "colonymind-lessons" not in group
    assert "colonymind-procedures" not in await assembled(world.app, metadata=CREW, message="New project?")
    mind.lessons.served()[0].status = "retired"
    assert "colonymind-procedures" not in await assembled(world.app, metadata=CREW, message=query)
    mind.lessons.served()[0].status = "active"
    monkeypatch.delenv("COLONYMIND_GROUP_PROCEDURES")
    assert "colonymind-procedures" not in await assembled(world.app, metadata=CREW, message=query)


def test_project_brief_expiry_room_and_removal(tmp_path, monkeypatch, mind):
    monkeypatch.setenv("COLONYMIND_STATE_DIR", str(tmp_path))
    p = tmp_path / transfer.BRIEFS
    row = dict(rooms=["signal:crew", "matrix:project"], topic="ferry", text="Sail at six.",
               expires="2099-12-01T12:00:00+00:00")
    def ask(room="signal:crew", q="When is the ferry?"):
        return transfer.section(mind, room, q)
    p.write_text(json.dumps([row]))
    assert "Sail at six." in ask() and "Sail at six." in ask("matrix:project")
    assert not any(ask(room) for room in ("", "signal:crew2", "matrix:crew", "signal:", "crew"))
    assert not ask(q="When is the train?")
    mind.enabled = False
    assert not ask()
    mind.enabled = True
    for changed in (dict(expires="2020-01-01T00:00:00Z"), dict(expires="2999-01-01"),
                    dict(rooms=["*"]), dict(rooms="signal:crew"), dict(text=""), dict(text="A" * 401)):
        p.write_text(json.dumps([{**row, **changed}]))
        assert not ask()
    p.write_text("broken json")
    assert not ask()
    p.unlink()
    assert not ask()


def test_project_brief_stops_at_the_host_clock_boundary(tmp_path, monkeypatch, mind):
    monkeypatch.setenv("COLONYMIND_STATE_DIR", str(tmp_path))
    row = dict(rooms=["signal:crew"], topic="ferry", text="Sail at six.",
               expires="2030-01-01T00:00:00+00:00")
    (tmp_path / transfer.BRIEFS).write_text(json.dumps([row]))
    monkeypatch.setattr(time, "time", lambda: 1893455999.0)
    assert "Sail at six." in transfer.section(mind, "signal:crew", "ferry")
    monkeypatch.setattr(time, "time", lambda: 1893456000.0)
    assert not transfer.section(mind, "signal:crew", "ferry")
