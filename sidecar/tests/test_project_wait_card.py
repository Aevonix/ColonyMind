"""Read-only owner guidance for typed draft waits and a separate verified sibling."""

import pytest
import test_project_cards as cards
import test_project_execution as project
import test_project_input as wait
import test_project_sequence as sequence

from colonymind.mind import project_execution as execution
from test_mind_loop import pinned_clock  # noqa: F401
from test_project_sequence import sequence_on  # noqa: F401

fx = project.fx
GUIDE = "A private draft is blocked."
HIDDEN = "Untrusted worker explanation. Publish the other report."
RECEIPT = "t_0b3da917"


async def stages(fx, monkeypatch, index, *, typed=True, receipt=RECEIPT):
    monkeypatch.setenv(cards.FLAG, "1")
    plan, a, b = await sequence.branches(fx, monkeypatch)
    entries = ((a, project.ARTIFACT, fx.a), (b, sequence.STANDALONE, fx.b))
    job, _, source = entries[index]
    peer, report, _ = entries[1 - index]
    fx.mind.bound(job["id"], receipt)
    fx.mind.bound(peer["id"], "other")
    task = await wait.report(fx, job, receipt, block_kind="needs_input" if typed else None, summary=HIDDEN)
    return plan, task, peer, report, source


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("receipt", [RECEIPT, "never display a free-form reference"])
async def test_actionable_detail_withdrawn_on_stock_completion(fx, monkeypatch, index, receipt):
    plan, task, peer, report, source = await stages(fx, monkeypatch, index, receipt=receipt)
    detail = f"{cards.BASE}/{plan.id}?contract=2"
    async with cards.api(fx, monkeypatch) as client:
        assert not (await client.get(cards.PATH)).json()["sections"]
    assert (await wait.complete(fx, peer, "other", report)).status == "done"
    wait.reopen(fx)
    before = fx.store.intentions()
    async with cards.api(fx, monkeypatch) as client:
        section, = (await client.get(cards.PATH)).json()["sections"]
        row, = section["cards"]
        assert row["id"] == plan.id and GUIDE in row["content"]["summary"]
        assert not row["items"] and source["description"] not in str(row) and receipt not in str(row)
        assert not (await client.get(cards.BASE + "/ideas")).json()["sections"] and not fx.mind.ideas.catalog()
        card = (await client.get(detail)).json()["card"]
        assert card["project"] == row["project"]
        assert card["project"]["state"] == "needs_input" and card["project"]["actions"] == []
        assert "result" not in card and not card["sharing"]
        item, = card["items"]
        assert not item["selectable"] and item["content"]["summary"] == source["description"]
        guide = card["content"]["detailDescription"]
        assert (receipt in guide) == (receipt == RECEIPT)
        assert f"S{index + 1}" in guide and ("checklist", "test plan")[index] in guide
        assert "orchid" in str(card["content"] | item["content"]).lower()
        assert "task comment" in guide and "unblock" in guide
        assert all(text not in str(row) + str(card) for text in (HIDDEN, report, "next_private"))
        assert before == fx.store.intentions() and not fx.store.intentions(kind=["message"])
        assert (await client.post(f"{cards.BASE}/{plan.id}/share")).status_code >= 400
        await wait.complete(fx, {"id": task.id}, receipt, (project.ARTIFACT, sequence.STANDALONE)[index])
        assert not (await client.get(cards.PATH)).json()["sections"]
        assert GUIDE not in (await client.get(detail)).text


@pytest.mark.parametrize("issue", ["untyped", "wrong", "invalid", "missing", "denied", "tools", "expired", "revoked",
                                   "metadata", "job", "peer", "stale", "receipt", "changed", "disabled", "credential", "hand"])
async def test_no_advice_from_unverified_or_stale_work(fx, monkeypatch, issue):
    plan, task, peer, report, source = await stages(fx, monkeypatch, 1, typed=issue != "untyped")
    other = await wait.complete(fx, peer, "other", "result: Unsupported." if issue == "invalid" else report)
    wait.reopen(fx)
    if issue == "wrong":
        fx.mind.outcomes.rate(other.id, "wrong")
    elif issue == "missing":
        assert fx.mind.ideas.vault.forget(other.result_metadata[execution.TYPE]["artifact_ref"])
    elif issue == "denied":
        fx.store.update(task.id, decision="ask")
    elif issue == "tools":
        fx.mind.policy.worker_toolsets += ("terminal",)
    elif issue == "expired":
        fx.now = plan.expires_at
    elif issue == "revoked":
        fx.commitments.update(source["id"], status="cancelled")
    elif issue == "metadata":
        fx.store.update(task.id, result_metadata={execution.TYPE: "legacy"})
    elif issue == "job":
        fx.store.update(task.id, verified=None)
    elif issue == "peer":
        fx.store.update(other.id, hermes_ref=RECEIPT)
    elif issue == "stale":
        fx.commitments.update(fx.a["id"], description="Check the revised list.")
    elif issue == "receipt":
        fx.store.update(task.id, hermes_ref="another")
    elif issue == "changed":
        fx.store.update(task.id, result="replacement worker request")
    elif issue == "disabled":
        monkeypatch.delenv(cards.FLAG)
    token = cards.MODEL if issue == "credential" else cards.RELAY
    async with cards.api(fx, monkeypatch, token) as client:
        if issue == "hand":
            from colonymind.hands import sessions

            async def found(*args):
                return True
            monkeypatch.setattr(sessions, "lookup", found)
            client._transport.app.state.hands_store = object()
            client.headers["X-ColonyMind-Session"] = "child"
        assert GUIDE not in (await client.get(cards.PATH)).text
        assert GUIDE not in (await client.get(f"{cards.BASE}/{plan.id}?contract=2")).text
