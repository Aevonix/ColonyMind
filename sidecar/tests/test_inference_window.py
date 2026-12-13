"""Admission keeps the original qualified chain, foreground and stale fallback."""
from types import SimpleNamespace

import httpx
import pytest

from colonymind.hands.admission import choose_route
from colonymind.hands.health import EngineHealth
from colonymind.hands.metrics import parse_metrics
from colonymind.mind import inference_window


def select(primary=3, spare=0, priority="auto", *, held=0, qualified=True, stale=False, fill=0, other_fill=0):
    settings = dict(poll_seconds=5, running_limits={"chat": 5, "batch": 10}, family_caps={},
                    default_family_cap=8, unreadable_owner_cap=1, max_waiting=0, max_kv_fraction=.9)
    health = EngineHealth(settings)
    contracts = {key: {"version": "v1", "family": key} for key in ("chat", "batch")}
    c = SimpleNamespace(health=health, config=dict(health=settings, contracts=contracts))
    health.record("chat", running=primary, waiting=0, kv=0, prefill_left=fill)
    if not stale:
        health.record("batch", running=spare, waiting=0, kv=0, prefill_left=other_fill)
    choices = contracts if qualified else {"chat": contracts["chat"]}
    item = dict(priority=priority, decisions=dict(routing=dict(candidates=choices)))
    row = dict(family="chat", contract={}, activity="reserved", state="held")
    route, _ = choose_route(c, item, [row] * held)
    return route["provider"] if route else None


def test_non_owner_overflow(monkeypatch):
    setting = "COLONYMIND_BACKGROUND_OVERFLOW"
    monkeypatch.delenv(setting, raising=False)
    assert select() == "chat"
    monkeypatch.setenv(setting, "chat>batch")
    for priority in ("auto", "own", "upkeep"):
        assert select(priority=priority, spare=3) == "batch"
    assert select(priority="owner") == select(priority="unknown") == "chat"
    assert select(primary=2) == select(stale=True) == select(qualified=False) == "chat"
    assert select(primary=2, held=1) == "batch"
    assert select(spare=4) == "chat"
    assert select(primary=5, qualified=False) is None
    assert select(primary=5) == "batch"
    monkeypatch.setenv(setting, "chat>unknown")
    assert select() == "chat"


@pytest.mark.parametrize("running,waiting,expected", [(0, 0, True), (1, 0, False), (0, 1, False),
                                                      ("NaN", 0, False), ("error", 0, False)])
async def test_trial_waits_for_its_own_endpoint(monkeypatch, running, waiting, expected):
    monkeypatch.delenv("COLONYMIND_TRIAL_METRICS_URL", raising=False)
    assert await inference_window.available()
    async def get(_, url):
        assert url == "http://local/metrics"
        if running == "error":
            raise httpx.ConnectTimeout("slow")
        text = f"tensorfold:requests_running {running}\ntensorfold:requests_waiting {waiting}\n"
        return httpx.Response(200, request=httpx.Request("GET", url), text=text)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setenv("COLONYMIND_TRIAL_METRICS_URL", "http://local/metrics")
    assert await inference_window.available() is expected


def test_long_prompt_without_other_running_requests(monkeypatch):
    monkeypatch.setenv("COLONYMIND_BACKGROUND_OVERFLOW", "chat>batch")
    assert select(primary=1, fill=8191) == "chat"
    assert select(primary=1, fill=8192) == "batch"
    assert select(primary=1, fill=92000, spare=1, other_fill=24000) == "chat"
    assert select(primary=1, fill=92000, priority="owner") == "chat"
    assert select(primary=1, fill=92000, qualified=False) == "chat"


def test_optional_prefill_counter():
    base = "tensorfold:requests_running 1\ntensorfold:requests_waiting 0\n"
    metric = "tensorfold:filling_prompt_tokens_left "
    text = base + metric + "84000\n"
    assert parse_metrics(text) == parse_metrics(base)
    reading = parse_metrics(text, with_decode=True)
    assert reading["prefill_left"] == 84000
    for broken in ("NaN", "inf", "-1", "0.5", "bad", "12\n" + metric + "12"):
        assert "prefill_left" not in parse_metrics(base + metric + broken, with_decode=True)
    assert "prefill_left" not in parse_metrics(text.replace("running 1", "running 0"), with_decode=True)
