"""Real owner API and scheduled work with an offline store and scripted task reports."""
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest

from colonymind.api.credentials import CredentialTable, default_credentials, secret_digest
from colonymind.api.middleware import ApiKeyMiddleware
from colonymind.api.routers import host
from colonymind.secrets.vault import Vault
from test_grounded_ideas import KEY
from test_mind_loop import pinned_clock  # noqa: F401
from test_project_execution import ARTIFACT, fx, submit  # noqa: F401
from test_project_sequence import REVIEW, SECOND, review, sequence_on  # noqa: F401

FLAG = "COLONYMIND_PROJECT_RESULTS"
BASE = "/v1/host/initiatives"
PATH = BASE + "/ideas?contract=2"
RELAY = "test-device-relay"
MODEL = "test-ordinary-agent"


def api(fx, monkeypatch, token=RELAY):
    credentials = default_credentials()
    for name, platform, secret in (("phone", ["companion"], RELAY), ("model", ["sms"], MODEL)):
        credentials[name] = {"owner": platform, "contacts": "all", "access": ["read", "write", "manage"],
                             "secrets": [{"sha256": secret_digest(secret)}]}
    app = FastAPI()
    app.add_middleware(ApiKeyMiddleware, api_key=KEY, credentials=CredentialTable.from_config(credentials))
    app.include_router(host.router)
    monkeypatch.setattr(host, "_initiative_store", fx.store)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test",
                       headers={"Authorization": f"Bearer {token}"})


def reopen(fx):
    fx.restart().ideas._vault = Vault(fx.state, key_store="file")


@pytest.mark.parametrize("token", [RELAY, KEY])
async def test_only_owner_detail_contains_the_reviewed_pair_after_restart(fx, monkeypatch, token):
    plan, first, _, task = await review(fx)
    submit(fx, task, REVIEW, receipt="C")
    reopen(fx)
    detail = f"{BASE}/{plan.id}?contract=2"
    async with api(fx, monkeypatch, token) as client:
        before = (await client.get(detail)).json()["card"]
        assert (await client.get(PATH)).json()["sections"] == []
        assert ARTIFACT in before["result"]["packet"] and "registration entry" not in str(before["items"])
        monkeypatch.setenv(FLAG, "1")
        listing = (await client.get(PATH)).json()
        section, = listing["sections"]
        entry, = section["cards"]
        assert entry["id"] == plan.id and entry["buildState"] == "done"
        assert "result" not in entry and not entry["items"] and "registration entry" not in str(entry)
        assert not fx.mind.ideas.catalog()
        assert not (await client.get(BASE + "/ideas")).json()["sections"]
        value = (await client.get(detail)).json()["card"]
        assert "project" not in before
        assert value["project"] == entry["project"]
        assert entry["project"]["state"] == "ready_for_review" and entry["project"]["actions"] == []
        assert before["result"] == value["result"] and not value["sharing"]
        items = value["items"]
        assert all(not x["selectable"] and x["isSelected"] for x in items)
        assert [x["content"]["summary"] for x in items] == [ARTIFACT, SECOND, "Review: Both checks address double counting.",
                                                            "Owner next step: Choose a batch to reconcile."]
        assert all(x["content"]["summary"] in before["result"]["packet"] for x in items)
        assert "claim 1" not in str(items)
        sources = fx.mind.ideas.open(plan.context["idea"]["private"])["sources"]
        body = {"cards": [{"unit_id": "entry", "sources": [{k: s[k] for k in ("key", "revision")} for s in sources]}]}
        assert (await client.post(BASE + "/ideas/associate", json=body)).json()["cards"] == [{"unit_id": "entry"}]
        assert (await client.post(BASE + "/" + plan.id + "/share")).status_code >= 400
        assert not fx.store.intentions(kind=["message"])
        fx.mind.outcomes.rate(first.id, "wrong")
        assert not (await client.get(PATH)).json()["sections"]
        assert "registration entry" not in (await client.get(detail)).text


@pytest.mark.parametrize("issue", ["missing", "concern", "receipt", "expired", "withdrawn", "credential", "hand"])
async def test_no_new_exposure(fx, monkeypatch, issue):
    monkeypatch.setenv(FLAG, "1")
    plan, first, _, task = await review(fx)
    if issue != "missing":
        submit(fx, task, REVIEW.replace("consistent", "concern") if issue == "concern" else REVIEW, receipt="C")
    if issue == "receipt":
        fx.store.update(first.id, hermes_ref="another")
    elif issue == "expired":
        fx.shift(days=8)
    elif issue == "withdrawn":
        fx.commitments.update(fx.a["id"], status="cancelled")
    async with api(fx, monkeypatch, MODEL if issue == "credential" else RELAY) as client:
        if issue == "hand":
            from colonymind.hands import sessions

            async def found(*args):
                return True
            monkeypatch.setattr(sessions, "lookup", found)
            client._transport.app.state.hands_store = object()
            client.headers["X-ColonyMind-Session"] = "child"
        catalog = await client.get(PATH)
        detail = await client.get(f"{BASE}/{plan.id}?contract=2")
        if issue in {"credential", "hand"}:
            assert catalog.status_code == detail.status_code == 403
        else:
            assert not catalog.json()["sections"]
            assert detail.status_code == (404 if issue == "withdrawn" else 200)
            if issue != "withdrawn":
                assert "registration entry" not in str(detail.json()["card"]["items"])

def test_projection_revision_is_bound_to_the_owner_evidence():
    from colonymind.mind.project_cards import _read_only_project

    draft = _read_only_project("record", "needs_input", ["first"])
    revised = _read_only_project("record", "needs_input", ["second"])
    changed = _read_only_project("record", "ready_for_review", ["first"])
    other = _read_only_project("other", "needs_input", ["first"])
    assert draft["reference"] == changed["reference"] == revised["reference"]
    assert other["reference"] != draft["reference"]
    assert len({d["revision"] for d in (draft, revised, changed, other)}) == 4
    assert len(draft["revision"]) == 64 and "first" not in str(draft)
