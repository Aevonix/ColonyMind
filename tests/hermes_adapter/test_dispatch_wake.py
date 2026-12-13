"""Offline checks for the optional early dispatch path, without a gateway or network."""
import importlib.util
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest


@pytest.fixture
def wake(monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    source = Path(__file__).resolve().parents[2] / "plugins/hermes-plugin/dispatch_wake.py"
    spec = importlib.util.spec_from_file_location("dispatch_wake", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_binding_requires_the_original_worker_and_positive_ack(wake):
    key = "mind:request"
    worker = dict(id="native", status="ready", created_by="colonymind", idempotency_key=key)
    receipt = dict(id="request", kind="task", status="dispatched", hermes_kind="kanban", hermes_ref="native")

    def confirmed(reply, **overrides):
        return wake.confirmed_binding(reply, "request", SimpleNamespace(**{**worker, **overrides}), key)

    ack = httpx.Response(200, json=receipt)
    assert confirmed(ack) and confirmed(ack, status="todo")
    assert not confirmed(ack, status="running")
    assert not confirmed(ack, created_by="other")
    assert not confirmed(ack, idempotency_key="mind:other")
    assert not confirmed(httpx.Response(404, json=receipt))
    assert not confirmed(httpx.Response(200, content=b"{"))
    assert not confirmed(httpx.Response(200, json=[]))
    for change in ({"id": "other"}, {"kind": "message"}, {"status": "cancelled"},
                   {"hermes_kind": "other"}, {"hermes_ref": "another"}):
        assert not confirmed(httpx.Response(200, json={**receipt, **change}))


@pytest.fixture
def host(monkeypatch):
    """Stand in for the stock gateway's lock, configuration and one-board dispatcher."""
    runner = SimpleNamespace(_running=True, _owns_kanban_dispatcher_lock=Mock(return_value=True))
    state = SimpleNamespace(
        owner=Mock(return_value=runner), runner=runner,
        kb=SimpleNamespace(get_current_board=Mock(return_value="main")),
        config={"kanban": {"dispatch_in_gateway": True}},
        allowed=Mock(return_value=True),
        caps=Mock(return_value={"max_spawn": 0, "max_in_progress": 4, "max_in_progress_per_profile": 1}),
        boards=Mock(return_value=["main"]), tick=Mock(return_value=SimpleNamespace(skipped_locked=False)),
    )

    def dispatcher(kb, settings):
        state.applied = settings
        return SimpleNamespace(_board_slugs=state.boards, tick_once_for_board=state.tick)

    def install(name, **attrs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    install("gateway")
    install("gateway.run", _gateway_runner_ref=state.owner)
    install("gateway.kanban_watchers_common", _kanban_dispatch_allowed=state.allowed)
    install("gateway.kanban_watchers_dispatcher", _KanbanDispatcher=dispatcher, _live_caps=state.caps,
            _resolve_dispatcher_settings=lambda config, kb: SimpleNamespace(**config))
    install("hermes_cli")
    install("hermes_cli.config", load_config=lambda: state.config)
    return state


@pytest.mark.parametrize("denied", ["no_runner", "stopping", "lock_lost", "worker"])
def test_only_current_dispatcher_can_advance(wake, host, monkeypatch, denied):
    assert wake.owns_dispatcher()
    if denied == "no_runner":
        host.owner.return_value = None
    elif denied == "stopping":
        host.runner._running = False
    elif denied == "lock_lost":
        host.runner._owns_kanban_dispatcher_lock.return_value = False
    else:
        monkeypatch.setenv("HERMES_KANBAN_TASK", "child")
    assert not wake.owns_dispatcher()
    assert not wake.advance_board(host.kb, "main")
    host.tick.assert_not_called()


@pytest.mark.parametrize("reason", ["paused", "disabled", "switched", "archived", "untrusted", "handoff"])
def test_early_tick_respects_board_and_gateway_controls(wake, host, reason):
    if reason == "paused":
        host.allowed.return_value = False
    elif reason == "disabled":
        host.config["kanban"]["dispatch_in_gateway"] = False
    elif reason == "switched":
        host.kb.get_current_board.return_value = "other"
    elif reason == "archived":
        host.boards.return_value = []
    elif reason == "untrusted":
        host.caps.side_effect = ValueError("configuration changed during read")
    else:
        def release():
            host.runner._owns_kanban_dispatcher_lock.return_value = False
            return ["main"]
        host.boards.side_effect = release
    assert not wake.advance_board(host.kb, "main")
    host.tick.assert_not_called()


def test_early_tick_uses_trusted_caps_and_never_spins_on_a_busy_board(wake, host):
    assert wake.advance_board(host.kb, "main")
    host.tick.assert_called_once_with("main")
    for key, value in host.caps.return_value.items():
        assert getattr(host.applied, key) == value
    host.tick.reset_mock()
    host.tick.return_value = SimpleNamespace(skipped_locked=True)
    assert not wake.advance_board(host.kb, "main")
    host.tick.assert_called_once_with("main")


def listener(wake, monkeypatch, handler, allowed=lambda: True):
    """Exercise the real cursor protocol with a fake transport and no sleeps."""
    client = httpx.Client
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(wake.httpx, "Client", lambda **kwargs: client(transport=transport, **kwargs))
    service = SimpleNamespace(url="https://sidecar.invalid", api_key="synthetic")
    stop, notify = threading.Event(), Mock()
    return wake.DispatchWake(service, stop, notify, allowed=allowed), stop, notify


def test_cursor_survives_errors_and_repeated_tokens_do_not_trigger_pulls(wake, monkeypatch):
    first, next_token = "a" * 32, "b" * 32
    replies = [first, "malformed", 503, first, 503, next_token]
    observed = []

    def handle(request):
        assert request.url.path == "/v1/mind/dispatch-wait"
        assert request.headers["Authorization"] == "Bearer synthetic"
        assert "X-ColonyMind-Session" not in request.headers
        observed.append(request.url.params["since"])
        result = replies.pop(0)
        return httpx.Response(result) if isinstance(result, int) else httpx.Response(200, json={"cursor": result})

    subscription, stop, notify = listener(wake, monkeypatch, handle)
    delays = []

    def wait(seconds):
        delays.append(seconds)
        if not replies:
            stop.set()
        return stop.is_set()

    monkeypatch.setattr(stop, "wait", wait)
    subscription.listen()
    assert observed == ["", first, first, first, first, first]
    assert notify.call_count == subscription.changes == 2
    assert delays == [0.2, 1, 2, 0.2, 1, 0.2]


@pytest.mark.parametrize("lost", ["shutdown", "ownership"])
def test_inflight_reply_cannot_wake_a_stopped_or_retired_body(wake, monkeypatch, lost):
    allowed = Mock(return_value=True)

    def handle(request):
        if lost == "shutdown":
            stop.set()
        else:
            allowed.return_value = False
        return httpx.Response(200, json={"cursor": "c" * 32})

    subscription, stop, notify = listener(wake, monkeypatch, handle, allowed)
    monkeypatch.setattr(stop, "wait", lambda seconds: stop.set())
    subscription.listen()
    notify.assert_not_called()


def test_inactive_listener_never_polls(wake, monkeypatch):
    handle = Mock(side_effect=AssertionError("inactive listener polled"))
    subscription, stop, notify = listener(wake, monkeypatch, handle, allowed=lambda: False)
    monkeypatch.setattr(stop, "wait", lambda seconds: stop.set())
    subscription.listen()
    assert not subscription.connected
    handle.assert_not_called()
    notify.assert_not_called()


def test_transport_failure_backoff_is_bounded_and_interruptible(wake, monkeypatch):
    handle = Mock(side_effect=httpx.ConnectError("offline"))
    subscription, stop, notify = listener(wake, monkeypatch, handle)
    delays = []

    def wait(seconds):
        delays.append(seconds)
        if len(delays) == 9:
            stop.set()
        return stop.is_set()

    monkeypatch.setattr(stop, "wait", wait)
    subscription.listen()
    assert delays == [1, 2, 4, 8, 16, 32, 60, 60, 60]
    assert handle.call_count == len(delays) and not subscription.connected
    notify.assert_not_called()
