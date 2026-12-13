"""Admission stays within the selected family and uses evidence only for ties."""

import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from colonymind.hands.health import EngineHealth
from colonymind.hands.metrics import parse_metrics
from colonymind.hands.service_rate import DecodeTotals, DecodeWindow
from test_hands_controller import c, contract, plan
from test_hands_endpoints import replicas


TF = """tensorfold:requests_running 0
tensorfold:requests_waiting 0
tensorfold:generation_tokens_total {tokens}
tensorfold:request_decode_seconds_sum {seconds}
tensorfold:request_decode_seconds_count {count}
tensorfold:request_decode_time_seconds_sum {seconds}
tensorfold:request_decode_time_seconds_count {count}
"""


def test_optional_counters_preserve_the_gauge_api_and_ignore_mirrors():
    data = TF.format(tokens=600, seconds=30, count=5)
    assert parse_metrics(data) == {"running": 0, "waiting": 0, "kv": None}
    assert parse_metrics(data, with_decode=True)["decode"] == DecodeTotals(600, 5, 30)
    labelled = """vllm:num_requests_running 1
vllm:num_requests_waiting 0
vllm:kv_cache_usage_perc 0.2
vllm:generation_tokens_total{engine="0"} 1000
vllm:request_decode_time_seconds_count{engine="0"} 6
vllm:request_decode_time_seconds_sum{engine="0"} 20
process_start_time_seconds 1234
"""
    assert parse_metrics(labelled, with_decode=True)["decode"] == DecodeTotals(1000, 6, 20, 1234)
    multiple = labelled + 'vllm:generation_tokens_total{engine="1"} 1\n'
    assert parse_metrics(multiple, with_decode=True)["decode"] is None
    mismatch = labelled.replace('engine="0"', 'engine="1"', 1)
    assert parse_metrics(mismatch, with_decode=True)["decode"] is None


@pytest.mark.parametrize("bad", ["NaN", "-1", "inf", "unknown", "0.5"])
def test_bad_optional_counter_never_blocks_an_otherwise_healthy_endpoint(bad):
    reading = parse_metrics(TF.format(tokens=bad, seconds=10, count=5), with_decode=True)
    assert reading["running"] == 0 and reading.get("decode") is None


def test_decode_window_expires_idle_samples_and_detects_clock_or_counter_reset():
    window = DecodeWindow()
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    def observe(elapsed, *fields):
        return window.update(now + timedelta(seconds=elapsed), DecodeTotals(*fields))

    assert observe(0, 10_000, 20, 100, 1) is None  # Lifetime counters alone give no evidence.
    assert observe(5, 10_003, 23, 100, 1) is None
    assert observe(10, 10_100, 24, 101, 1) is None
    assert observe(15, 10_205, 25, 102, 1) == 100
    assert observe(400, 10_205, 25, 102, 1) is None
    assert observe(405, 10_609, 29, 110, 1) == 50
    assert observe(410, 11_013, 33, 118, 2) is None  # A new process can have larger counters.
    assert observe(415, 5, 1, 0.1, 2) is None
    assert observe(420, 409, 5, 8.1, 2) == 50
    assert observe(400, 813, 9, 16.1, 2) is None


def observe(c, provider, seconds, running=0, waiting=0):
    for totals in (DecodeTotals(0, 0, 0), DecodeTotals(404, 4, seconds)):
        c.health.record(provider, running=running, waiting=waiting, kv=None, decode=totals)


async def test_reliable_rate_breaks_tie_but_held_lease_beats_rate(c):
    replicas(c)
    observe(c, "provider-a", 8)
    observe(c, "provider-b", 4)
    p = await plan(c, "one")
    assert p["contract"]["provider"] == "provider-b"
    assert (await plan(c, "two"))["contract"]["provider"] == "provider-a"
    assert await plan(c, "one") == p


@pytest.mark.parametrize("case", ["incomplete", "near", "error", "queue", "family", "stale"])
async def test_evidence_cannot_override_queue_family_or_freshness(c, case):
    replicas(c)
    c.health.config["max_waiting"] = 1
    if case != "incomplete":
        observe(c, "provider-a", 8)
    observe(c, "provider-b", 7.9 if case == "near" else 4, waiting=int(case == "queue"))
    if case == "error":
        c.health.invalidate("provider-b")
        c.health.record("provider-b", running=0, waiting=0, kv=None, decode=DecodeTotals(808, 8, 8))
    if case == "family":
        c.config["contracts"]["provider-b"] = contract("other")
        c.health.config["running_limits"]["other"] = 4
    if case == "stale":
        c.test_time[0] += timedelta(seconds=6)
        c.health.last_poll = c.clock()
        c.health.record("provider-a", running=2, waiting=0, kv=None)
    assert (await plan(c))["contract"]["provider"] == "provider-a"


async def test_parallel_poll_reuses_one_client_and_clears_it_on_close(c, monkeypatch):
    replicas(c)
    c.health.last_poll = None
    clients = []

    async def get(client, url):
        clients.append(client)
        await asyncio.sleep(0)
        second_poll = len(clients) > 2
        data = TF.format(tokens=404 if second_poll else 0, count=4 if second_poll else 0,
                         seconds=(8 if "provider-a" in url else 4) if second_poll else 0)
        return httpx.Response(200, text=data, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    for _ in range(2):
        c.test_time[0] += timedelta(seconds=c.health.config["poll_seconds"])
        await asyncio.gather(*(c.health.refresh() for _ in range(16)))
    assert (await plan(c))["contract"]["provider"] == "provider-b"
    assert len(clients) == 4 and len(set(clients)) == 1
    await c.health.close()
    assert clients[0].is_closed


async def test_no_client_without_meters(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: pytest.fail("offline"))
    reader = EngineHealth({})
    await reader.refresh()
    await reader.close()


async def test_pending_callers_do_not_repeat_a_slow_poll(c, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def get(client, url):
        calls.append(url)
        started.set()
        await release.wait()
        data = "tensorfold:requests_running 0\ntensorfold:requests_waiting 0"
        return httpx.Response(200, text=data, request=httpx.Request("GET", url))

    c.health.config["metrics_urls"] = {"family-a": "http://example.invalid/metrics"}
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    first = asyncio.create_task(c.health.refresh())
    await started.wait()
    pending = asyncio.create_task(c.health.refresh())
    await asyncio.sleep(0)
    interval = timedelta(seconds=c.health.config["poll_seconds"])
    c.test_time[0] += interval
    release.set()
    await asyncio.gather(first, pending)
    assert len(calls) == 1
    assert not c.health._windows
    c.test_time[0] -= interval * 2
    assert c.health.admit("family-a", "own", 0) == "metrics_unreadable"
    await c.health.refresh()
    assert len(calls) == 2
