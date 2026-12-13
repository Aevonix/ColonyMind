"""Only newly ready work changes the service cursor. A notification never consumes work."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from colonymind.api.credentials import CredentialTable
from colonymind.api.middleware import ApiKeyMiddleware
from colonymind.api.routers import mind as router
from colonymind.initiatives.readiness import Readiness
from colonymind.initiatives.store import InitiativeStore, SettleGuard, TransitionRefused
from onekey import KEY


@pytest.fixture
def store(tmp_path):
    instance = InitiativeStore(tmp_path)
    yield instance
    instance.close()


def add(store, key, kind="task", status="approved"):
    return store.create_intention(kind=kind, type="example", title="not part of the event", drive="duty",
                                  cls="internal", decision="act", status=status, decision_reason="private",
                                  dedup_key=key)[0]


async def test_idle_timeout_and_restart_never_look_like_work():
    signal = Readiness()
    first = await signal.wait("")
    assert await signal.wait(first, timeout=0.01) == first
    assert not signal._waiters
    task = asyncio.create_task(signal.wait(first))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not signal._waiters
    # A restarted service gives the adapter a single reason to reconcile.
    assert await Readiness().wait(first, timeout=0.01) != first


async def test_post_commit_change_survives_subscription_race_and_burst(store):
    signal = store.readiness
    first = await signal.wait("")
    for kind in ("goal", "note"):
        add(store, kind, kind=kind)
    pending = add(store, "pending", status="asked")
    assert await signal.wait(first, timeout=0.01) == first
    observers = [asyncio.create_task(signal.wait(first)) for _ in range(4)]
    await asyncio.sleep(0)
    store.transition(pending.id, "approved", action="queued", guard=SettleGuard(expect=("asked",)))
    with pytest.raises(TransitionRefused):
        store.transition(pending.id, "approved", action="queued", guard=SettleGuard(expect=("asked",)))
    seen = await asyncio.wait_for(asyncio.gather(*observers), 1)
    assert len(set(seen)) == 1 and first != seen[0]
    assert store.get(pending.id).status == "approved"
    store.transition(pending.id, "approved", action="queued")
    store.update(pending.id, description="new text")
    assert signal.changes == 1
    add(store, "notice", kind="message")
    add(store, "notice", kind="message")
    add(store, "worker")
    assert signal.changes == 3
    token = await asyncio.wait_for(signal.wait(seen[0]), 1)
    assert token != seen[0] and await signal.wait(token, timeout=0.01) == token
    task = asyncio.create_task(signal.wait(token))
    await asyncio.sleep(0)
    await asyncio.to_thread(signal.publish)
    assert await asyncio.wait_for(task, 1) != token


async def test_only_authenticated_adapter_may_subscribe(store, monkeypatch):
    app = FastAPI()
    credentials = CredentialTable.from_config({"api-key": {"contacts": "all", "owner": ["telegram"]}})
    app.add_middleware(ApiKeyMiddleware, api_key=KEY, credentials=credentials)
    app.include_router(router.router)
    monkeypatch.setattr(router, "_mind", SimpleNamespace(store=store))
    route = "/v1/mind/dispatch-wait"
    auth = {"Authorization": f"Bearer {KEY}"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get(route)).status_code in (401, 403)
        assert (await client.get(route, headers={**auth, "X-ColonyMind-Session": "s"})).status_code == 403
        assert (await client.get(route, headers=auth, params={"since": "bad"})).status_code == 400
        first = await client.get(route, headers=auth)
        assert first.status_code == 200 and first.headers["Cache-Control"] == "no-store"
        token = first.json()["cursor"]
        waiting = asyncio.create_task(client.get(route, headers=auth, params={"since": token}))
        await asyncio.sleep(.02)
        assert not waiting.done()
        row = add(store, "event")
        reply = await asyncio.wait_for(waiting, 2)
        assert reply.status_code == 200 and set(reply.json()) == {"cursor"}
        assert token != reply.json()["cursor"] and row.id not in reply.text and "private" not in reply.text
        assert store.get(row.id).status == "approved"
