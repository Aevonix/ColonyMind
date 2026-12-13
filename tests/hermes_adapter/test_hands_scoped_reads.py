"""Check targeted journal reads against durable, complete replay semantics."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def hands(monkeypatch):
    name = "hands_scoped_read_test"
    package = ModuleType(name)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "plugins/colonymind-hands")]
    monkeypatch.setitem(sys.modules, name, package)
    try:
        yield SimpleNamespace(
            **{
                m: importlib.import_module(f"{name}.{m}")
                for m in ("spool", "degraded", "effects", "budgets", "dispatch")
            }
        )
    finally:
        for key in list(sys.modules):
            if key.startswith(name + "."):
                sys.modules.pop(key)


PLAN = "/v1/hands/plan"
EVENTS = "/v1/hands/h-a/events"


def suffix(key):
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def accept(ident):
    return {
        "plans": [
            {
                "admit": "start",
                "lease_token": "lease",
                "task_id": "task-" + ident,
                "hand_id": ident,
                "name": "count",
                "kind": "deep",
            }
        ]
    }


def test_order_is_by_request_not_ack_and_returned_rows_are_detached(hands, tmp_path):
    spool = hands.spool.Spool(tmp_path)
    for key in ("first", "second", "pending"):
        spool.append(PLAN, {"tasks": [{"goal": key}]}, key)
    spool.append(PLAN + "/other", {}, "other")
    spool.acknowledge("second", accept("h-b"))
    spool.acknowledge("first", accept("h-a"))
    expected = [("first", accept("h-a")), ("second", accept("h-b")), ("pending", None)]
    rows, responses = spool.records_for(PLAN), spool.responses_for(PLAN)
    assert [row["key"] for row in rows] == [key for key, _ in expected]
    assert responses == expected
    rows[0]["body"]["tasks"][0]["goal"] = "changed"
    responses[0][1]["plans"].clear()
    assert spool.records_for(PLAN)[0]["body"]["tasks"][0]["goal"] == "first"
    assert spool.responses_for(PLAN) == expected
    assert [row["key"] for row in spool.pending()] == ["pending", "other"]


def test_adoption_reads_one_locked_snapshot_and_handles_legacy_spools(hands, tmp_path, monkeypatch):
    spool = hands.spool.Spool(tmp_path)
    for i in range(12):
        spool.append(PLAN, {}, str(i))
        spool.acknowledge(str(i), accept(f"h-{i}"))
    spool.append(EVENTS, {"irrelevant": [1, 2]}, "event")
    code = suffix("7")
    path = f"/v1/hands/h-{code}/dispatched"
    body = {"nested": [["t-" + code, "local-" + code]], "hand": "h-" + code}
    remap = hands.degraded.remap_request
    legacy = SimpleNamespace(records=spool.records, response=spool.response)
    expected = remap(legacy, path, body, "delivery")
    loaded, load = [], spool._load

    def count(fd):
        loaded.append(1)
        load(fd)

    monkeypatch.setattr(spool, "_load", count)
    monkeypatch.setattr(spool, "records", lambda: pytest.fail("copied unrelated journal rows"))
    assert (
        remap(spool, path, body, "delivery")
        == expected
        == ("/v1/hands/h-7/dispatched", {"nested": [["task-h-7", "lease"]], "hand": "h-7"}, "delivery")
    )
    assert len(loaded) == 1
    assert body["hand"] == "h-" + code


def test_late_refusal_concurrent_writer_and_replacement_are_visible(hands, tmp_path):
    spool = hands.spool.Spool(tmp_path / "current")
    writer = hands.spool.Spool(spool.directory)
    writer.append(PLAN, {}, "plan")
    local = "h-" + suffix("plan")
    body = {"items": [{"hand": local}]}
    remap = hands.degraded.remap_request
    assert remap(spool, EVENTS, body, "event")[1] == body
    writer.acknowledge("plan", {"plans": [{"admit": "refused"}]})
    with pytest.raises(hands.degraded.AdoptionRefused):
        remap(spool, EVENTS, body, "event")
    replacement = hands.spool.Spool(tmp_path / "replacement")
    replacement.append(PLAN, {}, "plan")
    replacement.acknowledge("plan", accept("h-recovered"))
    replacement.path.replace(spool.path)
    assert remap(spool, EVENTS, body, "event")[1]["items"] == [{"hand": "h-recovered"}]


def test_effect_journal_sees_new_intent_and_outcome_without_unrelated_copies(hands, tmp_path, monkeypatch):
    spool, writer = hands.spool.Spool(tmp_path), hands.spool.Spool(tmp_path)
    effects = hands.effects.EffectJournal(spool, {})
    effect = {"key": "eff:h-a:1", "done_at": None}
    writer.append(EVENTS + "/other", {"effects": [effect]}, "unrelated")
    monkeypatch.setattr(spool, "records", lambda: pytest.fail("copied unrelated journal rows"))
    assert not effects.open_effects("h-a")
    writer.append(EVENTS, {"effects": [effect]}, "intent")
    assert effects.open_effects("h-a") == [effect]
    writer.append(EVENTS, {"effects": [dict(effect, done_at="done")]}, "outcome")
    assert not effects.open_effects("h-a")
    spool.path.write_bytes(b'{"incomplete":')
    assert not effects.open_effects("h-a")
    assert spool.path.read_bytes() == b""


@pytest.mark.parametrize("method", ["records_for", "responses_for"])
def test_corruption_on_an_unrelated_path_still_refuses_operation(hands, tmp_path, method):
    spool = hands.spool.Spool(tmp_path)
    spool.append(PLAN, {}, "request")
    with spool.path.open("ab") as stream:
        stream.write(b'{"type":"ack","key":"unknown"}\n')
    with pytest.raises(OSError):
        getattr(spool, method)(EVENTS)
    assert not spool.writable


def test_recovery_keeps_exact_hand_boundaries_local_aliases_and_unresolved_work(hands, tmp_path):
    runtime = hands.dispatch.Runtime.__new__(hands.dispatch.Runtime)
    spool = runtime.spool = hands.spool.Spool(tmp_path)
    runtime.epoch = {"owner_pid": 1, "owner_started_at": 2}
    runtime.effects = hands.effects.EffectJournal(spool, runtime.epoch)
    runtime.sessions = None
    runtime.registry = hands.budgets.HandRegistry()
    runtime.dispatch_answers = {}
    for key, ident in (("local", "h-old"), ("regular", "h-a"), ("other", "h-aa"), ("unused", "h-new")):
        spool.append(
            PLAN,
            {"tasks": [{"goal": "count"}], "parent_session": "parent"},
            key,
            metadata={"standing": "owner"},
        )
        spool.acknowledge(key, accept(ident))
    local = "h-" + suffix("local")
    spool.append("/v1/hands/h-old/stop", {}, "remote-row")
    spool.append(f"/v1/hands/{local}/hold", {}, "local-hold")
    spool.append("/v1/hands/h-a/result", {"status": "done", "intent_version": 1}, "result")
    spool.append("/v1/hands/h-aa/stop", {}, "other-stop")
    spool.append(EVENTS, {"effects": [{"key": "eff:h-a:1"}]}, "open")
    runtime._restore()
    reg = runtime.registry
    assert reg.get("h-old") is reg.get(local)
    assert reg.get(local).blocked and reg.get(local).activity == "awaiting_approval"
    assert reg.get(local).plan["standing"] == "owner"
    assert reg.get("h-a").status == "unknown_effect"
    assert reg.get("h-aa").status == "stopped"
    assert reg.get("h-new") is None
    assert set(runtime.dispatch_answers) == {"local", "regular", "other"}
