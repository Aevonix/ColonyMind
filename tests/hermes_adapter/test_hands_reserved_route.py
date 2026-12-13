"""A physical endpoint is selected once, inside the controller's transaction."""

import importlib
import sys
from types import SimpleNamespace

import pytest

from hands_fake_hermes import load_hands


@pytest.fixture
def route():
    plugin = load_hands()
    dispatch = importlib.import_module(plugin.__name__ + ".dispatch")
    contract = {"version": "v2", "family": "blue", "modalities": ["text"],
                "tool_calls": {"qualified": True}, "max_output_tokens": 128, "context_tokens": 1000}
    runtime = SimpleNamespace(config={"contracts": {"replica": contract}}, native=SimpleNamespace())
    plan = {"hand_id": "test-hand", "role": "verify", "effort": 0, "admit": "start", "lease_token": "test-lease", "brief": "check"}
    row = {"contract": {"provider": "replica", "version": "v2"},
           "decisions": {
               "admission": {"provider": "replica", "version": "v2", "family": "blue", "lease_token": "test-lease"},
               "routing": {"candidates": {"replica": {"version": "v2", "family": "blue", "audio_tool": None}},
                           "effort": 0, "excluded_families": ["red"], "needs": [], "requires_tools": True,
                           "growth_tokens": 20}}}
    fallback = {"provider": "host-replica", "contract_provider": "replica", "contract": dict(contract),
                "model": "secondary", "request_overrides": {"max_tokens": 128}}
    primary = {"provider": "producer", "model": "primary", "fallback_providers": [fallback]}
    plugin.register_route_resolver(lambda role, effort: primary)
    return dispatch, runtime, plan, row, primary


def test_queued_promotion_uses_latest_lease_and_no_unreserved_chain(route):
    dispatch, runtime, plan, row, primary = route
    plan["contract"] = {"provider": "producer", "version": "v1"}
    dispatch._bind_reservation(plan, row)
    result = dispatch.Runtime._route(runtime, plan, {})
    assert result["provider"] == "host-replica"
    assert result["model"] == "secondary" and result["request_overrides"]["max_tokens"] == 128
    assert result["fallback_providers"] == []
    assert plan["contract"] == row["contract"] == plan["routes"][0]["contract"]
    assert len(primary["fallback_providers"]) == 1


@pytest.mark.parametrize("problem", ["ambiguous", "missing", "resolver_drift", "config_drift", "growth"])
def test_changed_credential_or_contract_is_refused(route, problem):
    dispatch, runtime, plan, row, primary = route
    dispatch._bind_reservation(plan, row)
    if problem == "ambiguous":
        primary["fallback_providers"] *= 2
    elif problem == "missing":
        primary["fallback_providers"].clear()
    elif problem == "resolver_drift":
        primary["fallback_providers"][0]["contract"]["version"] = "new"
    elif problem == "config_drift":
        runtime.config["contracts"]["replica"]["family"] = "red"
    else:
        plan["routing"]["growth_tokens"] = 1000
    with pytest.raises(ValueError):
        dispatch.Runtime._route(runtime, plan, {})


@pytest.mark.parametrize("problem", ["lease", "exclusion", "effort", "provider"])
def test_refuse_conflicting_reservation_metadata(route, problem):
    dispatch, _, plan, row, _ = route
    if problem == "lease":
        row["decisions"]["admission"]["lease_token"] = "older"
    elif problem == "exclusion":
        row["decisions"]["routing"]["excluded_families"].append("blue")
    elif problem == "effort":
        plan["effort"] = 2
    else:
        row["decisions"]["admission"]["provider"] = "different"
    with pytest.raises(ValueError):
        dispatch._bind_reservation(plan, row)


def test_fallback_through_audio_tool_requires_available_and_permitted_tool(route):
    dispatch, runtime, plan, row, _ = route
    runtime.config["modality_tools"] = {"audio": {"tool": "listen", "kinds": ["ops", "research"]}}
    row["decisions"]["routing"]["needs"] = ["audio"]
    row["decisions"]["routing"]["candidates"]["replica"]["audio_tool"] = "listen"
    dispatch._bind_reservation(plan, row)
    hand = SimpleNamespace(plan=plan, kind="ops", blocked=False, activity=None, status="reserved")
    runtime.registry = SimpleNamespace(get=lambda _: hand)
    runtime.native.tool_entry = lambda tool: None
    with pytest.raises(ValueError):
        dispatch.Runtime._route(runtime, plan, {})
    runtime.native.tool_entry = lambda tool: object()
    assert dispatch.Runtime._route(runtime, plan, {})["provider"] == "host-replica"
    hand.kind = "research"
    with pytest.raises(ValueError):
        dispatch.Runtime._route(runtime, plan, {})


def test_media_audio_is_limited_to_the_live_reserved_tool(route, monkeypatch):
    dispatch, runtime, plan, row, _ = route
    package = dispatch.__package__
    allow = importlib.import_module(package + ".allow")
    state = importlib.import_module(package + ".budgets").HandState
    runtime.config["modality_tools"] = {"audio": {"tool": "listen", "kinds": ["media"]}}
    row["decisions"]["routing"]["needs"] = ["audio"]
    row["decisions"]["routing"]["candidates"]["replica"]["audio_tool"] = "listen"
    dispatch._bind_reservation(plan, row)
    hand = state(hand_id=plan["hand_id"], kind="media", plan=plan)
    runtime.registry = SimpleNamespace(get=lambda _: hand, for_session=lambda *a, **kw: hand)
    # Host plugin tools are profile-scoped and absent from the global built-in map.
    registry = SimpleNamespace(_tools={}, get_entry=lambda name: object() if name == "listen" else None)
    monkeypatch.setitem(sys.modules, "tools.registry", SimpleNamespace(registry=registry))
    runtime.native = object.__new__(dispatch.NativeHermes)
    assert dispatch.Runtime._route(runtime, plan, {})["provider"] == "host-replica"
    assert allow.pre_tool_call(runtime, "listen", session_id="child") is None
    assert allow.check_tool(hand, "listen", {})  # no implicit grant
    assert allow.check_tool(hand, "terminal", {}, config=runtime.config)
    assert allow.check_tool(hand, "write_file", {}, config=runtime.config)
    plan["definition_policy"] = {"tools": ["read_file"]}
    assert allow.check_tool(hand, "listen", {}, config=runtime.config)
    del plan["definition_policy"]
    runtime.config["modality_tools"]["audio"]["kinds"].clear()
    assert allow.check_tool(hand, "listen", {}, config=runtime.config)


@pytest.mark.parametrize("problem", ["unselected", "other_task", "blocked", "other_tool"])
def test_media_tool_requires_a_matching_audio_reservation(route, problem):
    dispatch, runtime, plan, row, _ = route
    tool = "send_message" if problem == "blocked" else "listen"
    runtime.config["modality_tools"] = {"audio": {"tool": tool, "kinds": ["media"]}}
    routing = row["decisions"]["routing"]
    routing["needs"] = [] if problem == "other_task" else ["audio"]
    routing["candidates"]["replica"]["audio_tool"] = tool
    dispatch._bind_reservation(plan, row)
    runtime.native.tool_entry = lambda name: object()
    hand = SimpleNamespace(plan=plan, kind="media", blocked=False, activity=None, status="reserved")
    runtime.registry = SimpleNamespace(get=lambda _: hand)
    if problem == "other_tool":
        runtime.config["modality_tools"]["audio"]["tool"] = "other"
    elif problem == "unselected":
        hand.plan = dict(plan, contract={"provider": "different"})
    with pytest.raises(ValueError):
        dispatch.Runtime._route(runtime, plan, {})
