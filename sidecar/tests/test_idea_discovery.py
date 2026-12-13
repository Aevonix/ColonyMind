"""Offline owner opportunity discovery via the ordinary Ideas tick."""
from datetime import timedelta
import json

import pytest

from colonymind.mind import idea_discovery as discovery
from colonymind.mind.ideas import Ideas
from test_grounded_ideas import Model, env, mailbox  # noqa: F401
from test_mind_loop import OWNER, Fixture, pinned_clock  # noqa: F401
from test_grounded_ideas_commitments import commitments  # noqa: F401


@pytest.fixture(autouse=True)
def incremental(monkeypatch):
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "incremental")


def add(env, commitments, description="Review invoice documents", **kwargs):
    return commitments.create(env.mind.owner_id, description, **kwargs)


def prior(env, ident, *, status="sent", outreach=False):
    row, _ = env.store.create_intention(
        kind="message", type="outreach_loop" if outreach else "commitment_reminder",
        title="owner reminder", drive="duty", cls="owner", decision="act", decision_reason="due",
        status=status, dedup_key=f"reminder:{ident}", recipient=env.mind.owner_id, created_at=env.clock[0],
        source_type="outreach" if outreach else "commitment",
        source_id=f"commitment:{ident}" if outreach else ident)
    return row


async def advance(env, minutes=0):
    env.clock[0] += timedelta(minutes=minutes)
    await env.ideas.tick(env.clock[0])
    if env.ideas.job:
        await env.ideas.job


def inputs(env):
    return [row["value"]["id"] for row in json.loads(env.model.messages[-1]["content"])]


def restart(env):
    env.ideas = env.mind.ideas = env.store._ideas = Ideas(env.mind, vault=env.ideas.vault, queue=env.queue)
    env.ideas.config["accounts"] = []


async def test_deadline_crossing_is_discovered_once_beyond_newest_page(env, commitments):
    deadline = env.clock[0] + timedelta(days=8)
    older = add(env, commitments, due_at=deadline.isoformat())
    await advance(env)
    assert env.model.calls == 0
    env.clock[0] += timedelta(days=1)
    for n in range(101):
        add(env, commitments, f"Review old invoice number {n}")
    env.clock[0] += timedelta(days=5)
    await advance(env)
    assert inputs(env) == [older["id"]]
    row, = env.ideas.catalog()
    assert row.status == "proposed"
    assert not env.queue.calls
    restart(env)
    await advance(env, 11)
    assert env.model.calls == 1
    assert env.ideas.valid(row)
    commitments.update(older["id"], status="fulfilled")
    await advance(env)
    assert not env.ideas.valid(row) and env.model.calls == 1


async def test_fresh_undated_joins_just_once_and_changed_evidence_rearms(env, commitments):
    row = add(env, commitments)
    await advance(env)
    assert env.model.calls == 0
    await advance(env, 1)
    assert inputs(env) == [row["id"]]
    old, = env.ideas.catalog()
    assert env.ideas.meta()["last_discovery"]["selected"] == 1
    assert "Review invoice" not in json.dumps(env.ideas.meta())
    assert row["id"] not in json.dumps(env.ideas.meta())
    commitments.update(row["id"], description="Check consent form")
    await advance(env, 1)
    assert env.model.calls == 1 and not env.ideas.valid(old)
    await advance(env, 10)
    current, = env.ideas.catalog()
    assert current.id != old.id and env.model.calls == 2
    env.store.update(current.id, status="cancelled")
    commitments.update(row["id"], description="Review annual renewal")
    await advance(env, 15)
    assert env.model.calls == 2 and not env.ideas.catalog()


async def test_ordinary_duty_and_contact_effects_are_out_of_scope(env, commitments):
    for kind in discovery.MESSAGE_KINDS:
        add(env, commitments, metadata={"kind": kind})
    for metadata in ({"recipient": "someone"}, {"kind": "deliverable", "content": "ready"},
                     {"obligor": "third-party"}, {"reschedule": {"by": "conversation"}}):
        add(env, commitments, metadata=metadata)
    add(env, commitments, due_at=(env.clock[0] - timedelta(days=1)).isoformat(), allow_overdue=True)
    commitments.create("guest", "Review invoice documents")
    for state in ["approved", "sent", "uncertain", "cancelled"]:
        prior(env, add(env, commitments)["id"], status=state)
    prior(env, add(env, commitments)["id"], outreach=True)
    await advance(env, 3)
    assert not env.ideas.job and env.model.calls == 0
    assert not env.ideas.catalog() and not env.queue.calls


async def test_empty_answers_advance_the_window_and_never_replay_old_evidence(env, commitments):
    added = [add(env, commitments, f"Research topic {i}", priority=50 + i) for i in range(8)]
    await advance(env, 2)
    assert set(inputs(env)) == {row["id"] for row in added[4:]}
    assert env.ideas.meta()["last_discovery"]["waiting"] == 4
    await advance(env, 3)
    assert env.model.calls == 1
    restart(env)
    await advance(env, 7)
    assert set(inputs(env)) == {row["id"] for row in added[:4]}
    await advance(env, 11)
    assert env.model.calls == 2
    commitments.update(added[0]["id"], priority=99)
    fresh = add(env, commitments)
    await advance(env, 1)
    assert inputs(env) == [fresh["id"]] and env.model.calls == 3


async def test_failed_batch_does_not_starve_others_or_loop_on_restart(env, commitments):
    original = env.model.complete
    ids = [add(env, commitments, f"Review invoice number {i}", priority=50 + i)["id"] for i in range(5)]

    async def fail(**kwargs):
        env.model.calls += 1
        raise TimeoutError("synthetic failure")

    env.model.complete = fail
    await advance(env, 1)
    assert env.ideas.meta()["last_discovery"]["failure"] == "TimeoutError"
    restart(env)
    env.model.complete = original
    await advance(env, 11)
    assert inputs(env) == [ids[0]]
    await advance(env, 12)
    assert env.model.calls == 2
    env.model.complete = fail
    await advance(env, 11)
    restart(env)
    await advance(env, 60)
    assert env.model.calls == 3
    assert not env.ideas.meta()["discovery"]["failed"]


async def test_resolved_or_served_during_inference_cannot_publish(env, commitments):
    first = add(env, commitments)
    second = add(env, commitments, "Review invoice for stationery")

    def mutate(offers):
        commitments.update(first["id"], status="fulfilled")
        prior(env, second["id"])
        return offers

    env.model.rewrite = mutate
    await advance(env, 1)
    assert env.model.calls == 1 and not env.ideas.catalog()


async def test_approved_work_rechecks_before_dispatch(env, commitments):
    source = add(env, commitments)
    await advance(env, 1)
    row, = env.ideas.catalog()
    env.store.update(row.id, status="approved", decision="act")
    approved = env.store.get(row.id)
    assert env.ideas.brief(approved)
    prior(env, source["id"])
    assert env.ideas.brief(approved) is None


async def test_expired_inputs_and_capacity_do_not_hide_a_smaller_candidate(env, commitments):
    add(env, commitments, source_context="x" * 17_000)
    accepted = add(env, commitments, "Review invoice documents today")
    await advance(env, 1)
    assert inputs(env) == [accepted["id"]]
    assert env.ideas.meta()["last_discovery"]["oversize"] == 1


async def test_connectors_and_commitment_batches_keep_independent_cursors(env, commitments):
    env.ideas.config["accounts"] = [dict(server="google", account="synthetic-account", calendars=["primary"])]
    source = add(env, commitments)
    env.ideas.ingest(mailbox())
    await advance(env, 1)
    assert env.model.calls == 1 and source["id"] not in inputs(env)
    last = env.ideas.meta()["last_refresh"]
    await advance(env)
    assert inputs(env) == [source["id"]]
    assert env.ideas.meta()["last_refresh"] == last
    assert env.ideas.meta()["last_discovery"]["model_calls"] == 1


async def test_legacy_default_and_disabled_mind_do_not_scan(env, commitments, monkeypatch):
    add(env, commitments)
    env.mind.enabled = False
    await advance(env, 2)
    assert env.model.calls == 0
    env.mind.enabled = True
    monkeypatch.delenv("COLONYMIND_IDEA_DISCOVERY")
    await advance(env, 2)
    assert env.model.calls == 0 and "pending_at" in env.ideas.meta()
    await advance(env, 2)
    assert env.model.calls == 1 and "last_discovery" not in env.ideas.meta()


@pytest.mark.parametrize("level, expected", [("suggest", "proposed"), ("trusted", "approved")])
async def test_real_mind_leaves_policy_in_control_of_worker_dispatch(tmp_path, monkeypatch, level, expected):
    from colonymind.api.routers import mind as routes
    from colonymind.secrets.vault import Vault

    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", OWNER)
    fx = Fixture(tmp_path, router=Model(), autonomy=level)
    try:
        ideas = fx.mind.ideas
        ideas._vault = Vault(fx.state, key_store="file")
        source = fx.commitments.create(OWNER, "Review invoice documents")
        fx.shift(minutes=2)
        await ideas.tick(fx.now)
        await ideas.job
        card, = ideas.catalog()
        assert not fx.mind.dispatch()
        await ideas.tick(fx.now)
        assert fx.store.get(card.id).status == expected
        tasks = fx.mind.dispatch()
        assert len(tasks) == (1 if level == "trusted" else 0)
        if tasks:
            assert tasks[0]["id"] == card.id
            assert "unsent" in tasks[0]["body"]
            fx.commitments.update(source["id"], status="fulfilled")
            assert not fx.mind.dispatch()
        assert not fx.store.intentions(kind=["message"])
    finally:
        routes.set_mind(None)
        fx.store.close()


async def test_one_commitment_cannot_start_two_work_families(env, commitments):
    add(env, commitments)
    env.model.rewrite = lambda offers: [offers[0], {**offers[0], "family": "document"}]
    await advance(env, 1)
    assert len(env.ideas.rows()) == 1


async def test_migration_skips_already_reviewed_commitments_once(env, commitments, monkeypatch):
    monkeypatch.delenv("COLONYMIND_IDEA_DISCOVERY")
    old = add(env, commitments, "Check the book")
    await advance(env, 2)
    await advance(env, 2)
    assert env.model.calls == 1 and inputs(env) == [old["id"]]
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "incremental")
    await advance(env, 2)
    assert env.model.calls == 1
    restart(env)
    fresh = add(env, commitments)
    await advance(env, 2)
    assert inputs(env) == [fresh["id"]]


@pytest.mark.parametrize("status", ["proposed", "approved", "dispatched"])
async def test_enabling_discovery_rechecks_pending_classic_cards_only(env, commitments, monkeypatch, status):
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "classic")
    source = add(env, commitments)
    await advance(env, 2)
    await advance(env, 2)
    card, = env.ideas.catalog()
    if status != "proposed":
        card = env.store.update(card.id, status=status, decision="act")
    prior(env, source["id"])
    assert env.ideas.valid(card)
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "incremental")
    restart(env)
    if status == "dispatched":
        assert env.ideas.valid(card)
    elif status == "approved":
        assert env.ideas.brief(card) is None
    else:
        await advance(env)
        assert env.store.get(card.id).status == "expired"
    assert env.model.calls == 1


@pytest.mark.parametrize("status", ["cancelled", "done"])
async def test_rollback_skips_discovery_history_without_losing_new_work(env, commitments, monkeypatch, status):
    source = add(env, commitments)
    await advance(env, 1)
    card, = env.ideas.catalog()
    env.store.update(card.id, status=status)
    commitments.update(source["id"], description="Review consent form")
    fresh = add(env, commitments, "Review insurance renewal")
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "classic")
    restart(env)
    await advance(env, 2)
    await advance(env, 2)
    assert inputs(env) == [fresh["id"]]
    assert len(env.ideas.rows()) == 2 and env.store.get(card.id).status == status


async def test_recheck_budget_without_consuming_opportunity(env, commitments):
    from types import SimpleNamespace

    add(env, commitments)
    env.mind.authority = SimpleNamespace(tokens_allowed=lambda: False)
    await advance(env, 3)
    assert env.model.calls == 0 and not env.ideas.meta().get("discovery")
    env.mind.authority = None
    await advance(env)
    assert env.model.calls == 1


async def test_connector_trigger_during_scan_is_preserved(env, commitments, monkeypatch):
    add(env, commitments)
    original = env.ideas.meta
    import asyncio

    run = asyncio.to_thread

    async def interleave(call, *args, **kwargs):
        result = await run(call, *args, **kwargs)
        if call == commitments.list:
            env.ideas.trigger()
        return result

    monkeypatch.setattr(asyncio, "to_thread", interleave)
    await advance(env, 3)
    assert env.model.calls == 0 and original().get("pending_at")


def test_joint_action_covers_each_member_only_for_its_owner(env):
    def card(ident, recipient, status):
        env.store.create_intention(
            kind="task", type="grounded_offer", title="Owner packet", drive="duty", cls="owner",
            decision="ask", decision_reason="offered", status=status, dedup_key=ident,
            recipient=recipient, created_at=env.clock[0],
            context={"idea": {"action_key": ident, "covered_actions": [ident + "-first", ident + "-second"]}})

    owner = env.mind.owner_id
    card("one", owner, "cancelled")
    card("two", owner, "expired")
    card("other", "different-owner", "done")
    assert env.store.issued_idea_actions(owner) == {"one", "one-first", "one-second"}
