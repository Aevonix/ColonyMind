"""Two endpoints can share a family budget without sharing a physical queue."""

from datetime import timedelta

import httpx
import pytest

from colonymind.config import load_config

from colonymind.hands import health, wire
from test_hands_controller import c, contract, finish, plan, running


SCRAPE = """
# HELP tensorfold:requests_running active sequences
tensorfold:requests_running 2
tensorfold:requests_waiting 0
tensorfold:num_requests_running 2
tensorfold:num_requests_waiting 0
tensorfold:kv_cache_usage_ratio{pool="0"} 0.99
tensorfold:kv_cache_usage_perc{stream="0"} 0.99
"""


def test_tensorfold_mirrors_are_not_summed_or_treated_as_pool_pressure():
    expected = {"running": 2.0, "waiting": 0.0, "kv": None}
    assert health.parse_metrics(SCRAPE) == expected
    assert health.parse_metrics("tensorfold:num_requests_running 2\ntensorfold:num_requests_waiting 0") == expected
    assert health.parse_metrics("tensorfold:requests_running 2") is None
    assert health.parse_metrics(SCRAPE + "vllm:num_requests_waiting 0") is None
    for value in ("NaN", "inf", "-1", "unknown"):
        assert health.parse_metrics(SCRAPE.replace("running 2", "running " + value)) is None


def test_sglang_loads_prometheus_uses_pool_fraction():
    metrics = ('sglang_num_running_reqs{dp_rank="None"} 2\n'
               'sglang_num_waiting_reqs{dp_rank="None"} 1\n'
               'sglang_token_usage{dp_rank="None"} 0.6\n')
    assert health.parse_metrics(metrics) == {"running": 2, "waiting": 1, "kv": 0.6}
    assert health.parse_metrics(metrics.replace("0.6", "1.01")) is None
    assert health.parse_metrics(metrics.replace("token_usage", "utilization")) is None


def test_vllm_labelled_engines_keep_busiest_pool():
    metrics = "\n".join(
        f'vllm:{key}{{engine="{idx}"}} {value} 123'
        for key, values in (("num_requests_running", [2, 3]), ("num_requests_waiting", [0, 1]),
                            ("kv_cache_usage_perc", [0.1, 0.7]))
        for idx, value in enumerate(values))
    assert health.parse_metrics(metrics) == {"running": 5.0, "waiting": 1.0, "kv": 0.7}


def replicas(c):
    c.config["contracts"]["provider-b"] = contract()
    c.config["routes"]["deep"] = ["provider-a", "provider-b"]
    c.health.config["metrics_urls"] = {p: "http://" + p + "/metrics" for p in c.config["routes"]["deep"]}
    c.health.last_poll = c.clock()
    for name in c.health.config["metrics_urls"]:
        c.health.record(name, running=0, waiting=0, kv=None)


async def test_http_poll_isolated_failure_and_stale_owner_cap(c, monkeypatch):
    replicas(c)
    calls = []

    async def get(client, url):
        calls.append(url)
        code = 404 if "provider-a" in url else 200
        return httpx.Response(code, text=SCRAPE, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    c.health.last_poll = None
    p = await plan(c)
    assert p["contract"]["provider"] == "provider-b"
    assert "provider-a" not in c.health.readings
    assert c.health.readings["provider-b"][0]["kv"] is None
    await c.health.refresh()
    assert len(calls) == 2
    c.test_time[0] += timedelta(seconds=c.health.config["poll_seconds"] + 1)
    assert c.health.capacity("family-a", "provider-b", "own", 0, 0, 0).reason == "metrics_unreadable"
    assert c.health.capacity("family-a", "provider-b", "owner", 1, 0, 0).reason == "metrics_unreadable"


async def test_two_held_leases_balance_before_next_scrape_and_obey_shared_cap(c):
    replicas(c)
    c.config["max_running"] = 4
    c.health.config["family_caps"]["family-a"] = 2
    a, b = await plan(c, "one"), await plan(c, "two")
    assert [p["contract"]["provider"] for p in (a, b)] == ["provider-a", "provider-b"]
    assert (await plan(c, "three"))["reason"] == "family_capacity"
    assert await plan(c, "two") == b
    row = await c.get_hand(b["hand_id"])
    assert row["contract"] == b["contract"]
    assert row["decisions"]["admission"]["endpoint"] == "provider-b"
    wire.PlanResponse.model_validate({"plans": [b]})
    assert wire.HandResponse.model_validate(row).root.decisions["routing"] == row["decisions"]["routing"]


async def test_unreadable_provider_does_not_borrow_healthy_family_meter(c):
    replicas(c)
    c.health.invalidate("provider-a")
    c.health.record("provider-b", running=1, waiting=1, kv=None)
    assert (await plan(c, origin="own"))["reason"] == "metrics_unreadable"


async def test_sweeper_reselects_endpoint_and_rechecks_running_limit(c):
    replicas(c)
    c.health.config["running_limits"]["provider-a"] = 2
    c.health.record("provider-a", running=2, waiting=0, kv=None)
    c.health.record("provider-b", running=0, waiting=2, kv=None)
    queued = await plan(c)
    assert queued["admit"] == "queued" and queued["reason"] == "engine_busy"
    c.health.record("provider-b", running=1, waiting=0, kv=None)
    assert (await c.sweep())["reserved"] == [queued["hand_id"]]
    row = await c.get_hand(queued["hand_id"])
    assert row["contract"]["provider"] == "provider-b"
    assert row["decisions"]["admission"]["blocked"] == {"provider-a": "engine_busy"}
    assert await plan(c) == queued


async def test_queued_contract_cannot_change_version_while_waiting(c):
    c.health.record("family-a", running=6, waiting=0, kv=0.1)
    queued = await plan(c)
    c.config["contracts"]["provider-a"]["version"] = "new-version"
    c.health.record("family-a", running=0, waiting=0, kv=0.1)
    assert not (await c.sweep())["reserved"]
    assert (await c.get_hand(queued["hand_id"]))["outcome"] == "contract"


async def test_other_family_fallback_checks_its_own_daily_budget(c):
    c.config["contracts"]["provider-b"] = contract("family-b")
    c.config["routes"]["deep"].append("provider-b")
    c.health.config["running_limits"]["family-b"] = 3
    c.config["budgets"]["day"]["tokens_per_family"]["family-b"] = 0
    c.health.record("family-a", running=0, waiting=1, kv=None)
    c.health.record("family-b", running=0, waiting=0, kv=None)
    assert (await plan(c, "own", origin="own"))["reason"] == "daily_budget"
    p = await plan(c)
    assert p["contract"]["provider"] == "provider-b"
    assert (await c.one("SELECT family FROM reservations WHERE hand_id=?", (p["hand_id"],)))["family"] == "family-b"


async def test_zero_effort_selects_zero_role_and_filters_unsupported_effort(c):
    c.config["matrix"]["deep"] = {0: "short", 2: "deep"}
    c.config["contracts"]["low"] = dict(contract(), effort={"0": {}})
    c.config["routes"]["short"] = ["provider-a", "low"]
    p = await plan(c, effort=0)
    assert (p["role"], p["effort"], p["contract"]["provider"]) == ("short", 0, "low")
    row = await c.get_hand(p["hand_id"])
    assert row["decisions"]["dropped"] == {"provider-a": "effort"}
    assert row["decisions"]["routing"]["effort"] == 0


async def test_audio_tool_requires_explicit_kind_and_tool_qualification(c):
    assert (await plan(c, "native", kind="media", needs=["audio"]))["reason"] == "contract"
    c.config["modality_tools"] = {"audio": {"kinds": ["media"], "tool": "listen"}}
    p = await plan(c, "tool", kind="media", needs=["audio"])
    assert p["admit"] == "start"
    row = await c.get_hand(p["hand_id"])
    assert row["decisions"]["routing"]["candidates"]["provider-a"]["audio_tool"] == "listen"
    assert (await plan(c, "no-tool", kind="research", needs=["audio"]))["reason"] == "contract"
    c.config["contracts"]["provider-a"]["tool_calls"]["qualified"] = False
    assert (await plan(c, "unqualified", kind="media", needs=["audio"]))["reason"] == "contract"


async def test_verifier_excludes_all_recorded_producer_families(c):
    p = await running(c)
    await finish(c, p, status="failed")
    c.config["contracts"]["other"] = contract("family-b")
    c.config["routes"]["verify"].append("other")
    c.health.config["running_limits"]["family-b"] = 4
    c.health.record("family-b", running=0, waiting=0, kv=0.1)
    verifier = await plan(c, "review", kind="verify", **{"continue": p["hand_id"]})
    assert verifier["contract"]["provider"] == "other"
    row = await c.get_hand(verifier["hand_id"])
    assert row["decisions"]["routing"]["excluded_families"] == ["family-a"]


@pytest.mark.parametrize("field,value", [
    ("health", "{metrics_urls: {worker: invalid}}"),
    ("health", "{running_limits: {family: -1}}"),
    ("modality_tools", "{audio: {tool: listen, kinds: media}}"),
    ("modality_tools", "{audio: {tool: listen, kinds: [bogus]}}"),
])
def test_invalid_settings_rejected_when_loaded(tmp_path, field, value):
    from colonymind.config import ConfigError
    (tmp_path / "colonymind.yaml").write_text(f"hands:\n  {field}: {value}\n")
    with pytest.raises(ConfigError, match="hands\\."):
        load_config(tmp_path, environ={}, required=True)
