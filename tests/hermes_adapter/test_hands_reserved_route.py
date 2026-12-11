"""A physical endpoint is selected once, inside the controller's transaction."""

import importlib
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
