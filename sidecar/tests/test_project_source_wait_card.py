"""Cold owner reads of a sealed missing-source review. No worker prose is published."""

import pytest

import test_project_cards as cards
from colonymind.mind import project_execution as execution
from test_mind_loop import pinned_clock  # noqa: F401
from test_project_execution import fx  # noqa: F401
from test_project_repair import challenged, repair_on, sequence_on  # noqa: F401


@pytest.mark.parametrize("number", [1, 2])
async def test_source_wait_is_read_only_and_withdrawn_on_extension(fx, monkeypatch, number):
    monkeypatch.setenv(cards.FLAG, "1")
    plan, first, second, review = await challenged(fx, monkeypatch, choice=f"await S{number}")
    await fx.mind.ideas.tick(fx.now)
    assert not fx.mind.dispatch()
    cards.reopen(fx)
    before = fx.store.intentions()
    path = f"{cards.BASE}/{plan.id}?contract=2"
    async with cards.api(fx, monkeypatch) as client:
        section, = (await client.get(cards.PATH)).json()["sections"]
        entry, = section["cards"]
        detail = (await client.get(path)).json()["card"]
        assert entry["id"] == plan.id and entry["project"] == detail["project"]
        assert entry["project"]["state"] == "needs_input" and entry["project"]["actions"] == []
        assert f"commitment {number}" in entry["content"]["summary"]
        assert "Append" in detail["content"]["detailDescription"]
        for card in (entry, detail):
            assert not card["items"] and "result" not in card and not card["sharing"]
            for hidden in (fx.a["id"], fx.b["id"], fx.a["description"], fx.b["description"],
                           first.id, second.id, review.id, plan.hermes_ref, "await S", "repair:",
                           "registration entry", "duplicate invoice", "unavailable duplicate", "Choose a batch"):
                assert hidden not in str(card)
        assert not (await client.get(cards.BASE + "/ideas")).json()["sections"]
        assert not fx.mind.ideas.catalog() and fx.store.intentions() == before
        assert not fx.store.intentions(kind=["message"])
        source = (fx.a, fx.b)[number - 1]
        fx.commitments.update(source["id"], description=source["description"] + " for the annual register")
        assert not (await client.get(cards.PATH)).json()["sections"]
        assert (await client.get(path)).status_code == 404
        fx.shift(hours=2)  # The new plan is still subject to the ordinary hourly task budget.
        await fx.mind.ideas.tick(fx.now)
        task, = fx.mind.dispatch()
        assert task["type"] == "grounded_offer" and not fx.store.intentions(kind=["message"])
        # Restoring the exact original description cannot reopen a consumed wait.
        fx.commitments.update(source["id"], description=source["description"])
        assert not (await client.get(cards.PATH)).json()["sections"]
        assert "needs_input" not in (await client.get(path)).text


async def test_cold_source_wait_survives_both_catalog_windows(fx, monkeypatch):
    from test_project_continuity import crowd

    monkeypatch.setenv(cards.FLAG, "1")
    plan, _, _, review = await challenged(fx, monkeypatch, choice="await S2")
    crowd(fx)
    crowd(fx, execution.TYPE)
    async with cards.api(fx, monkeypatch) as client:
        section, = (await client.get(cards.PATH)).json()["sections"]
        entry, = section["cards"]
        assert entry["id"] == plan.id and entry["project"]["state"] == "needs_input"
        fx.mind.outcomes.rate(review.id, "wrong")
        assert not (await client.get(cards.PATH)).json()["sections"]


@pytest.mark.parametrize("issue", ["other_concern", "correction", "expired", "damaged", "metadata",
                                   "owner_hold", "peer", "receipt", "source", "withdrawn",
                                   "tools", "disabled", "downgraded", "credential"])
async def test_no_source_guidance_for_ineligible_projects(fx, monkeypatch, issue):
    monkeypatch.setenv(cards.FLAG, "1")
    choice = {"other_concern": None, "correction": "part 2"}.get(issue, "await S2")
    plan, first, _, review = await challenged(fx, monkeypatch, choice=choice)
    if issue == "downgraded":
        fx.config["autonomy"] = "suggest"
    cards.reopen(fx)
    if issue == "expired":
        fx.now = plan.expires_at
    elif issue == "damaged":
        assert fx.mind.ideas.vault.forget(review.result_metadata[execution.TYPE]["artifact_ref"])
    elif issue == "metadata":
        metadata = review.result_metadata
        metadata[execution.TYPE]["repair"] = "await S1"
        fx.store.update(review.id, result_metadata=metadata)
    elif issue == "owner_hold":
        fx.mind.outcomes.rate(review.id, "wrong")
    elif issue == "peer":
        fx.mind.outcomes.rate(first.id, "wrong")
    elif issue == "receipt":
        fx.store.update(review.id, hermes_ref=first.hermes_ref)
    elif issue == "source":
        fx.commitments.update(fx.a["id"], description=fx.a["description"] + " revised")
    elif issue == "withdrawn":
        fx.commitments.update(fx.b["id"], status="cancelled")
    elif issue == "tools":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif issue == "disabled":
        monkeypatch.delenv("COLONYMIND_PROJECT_REPAIR")
    async with cards.api(fx, monkeypatch, cards.MODEL if issue == "credential" else cards.RELAY) as client:
        listing = await client.get(cards.PATH)
        detail = await client.get(f"{cards.BASE}/{plan.id}?contract=2")
        if issue == "credential":
            assert listing.status_code == detail.status_code == 403
        else:
            assert not listing.json()["sections"]
            assert detail.status_code in {200, 404}
        assert "needs_input" not in detail.text
        assert not fx.store.intentions(kind=["message"])
