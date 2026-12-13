"""One grounded project action through the existing commitment discovery pipeline."""
from datetime import timedelta
from types import SimpleNamespace
import json

import pytest

from colonymind.mind import project_ideas
from colonymind.mind.ideas_build import build_brief
from test_grounded_ideas import Model, env  # noqa: F401
from test_grounded_ideas_commitments import commitments  # noqa: F401
from test_idea_discovery import add, advance, inputs, prior, restart
from test_mind_loop import OWNER, Fixture, pinned_clock  # noqa: F401


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "incremental")
    monkeypatch.setenv("COLONYMIND_PROJECT_OWNERSHIP", "1")
    monkeypatch.setenv("COLONYMIND_PROJECT_NAMES", "Orchid,Alpine,Park House")


def joint(offers):
    return [{**offers[0], "family": "packet",
             "sourceIds": [offer["sourceIds"][0] for offer in offers],
             "facts": [offer["facts"][0] for offer in offers]}]


def pair(env, commitments):
    env.model.rewrite = joint
    due = (env.clock[0] + timedelta(days=8)).isoformat()
    return (add(env, commitments, "Check the Orchid invoice against the order", due_at=due),
            add(env, commitments, "Review the orchid invoice payment schedule"))


def test_linking_is_explicit_unambiguous_and_scoped():
    def link(text, owner="owner", **metadata):
        return project_ideas.link({"person_id": owner, "description": text, "metadata": metadata})

    assert link("Review Orchid") == link("[project: ORCHID]") == link("Task", project_id="oRchid")
    assert link("Review Park House") == link("Task", project_id="Park  House")
    assert link("Review Orchid") != link("Review Orchid", owner="guest")
    a = link("See https://github.com/octo/river/pull/45")
    assert a and a == link("See https://github.com/Octo/river.git")
    assert a != link("See https://github.com/other/river")
    assert not link("Same topic", source_turn="turn")
    assert not link("Orchidaceae, Orchid-subproject")
    assert not link("Review Orchid and Alpine")
    assert not link("[project:x] and [project:y]")
    assert not link("See https://github.com/a/repo and https://github.com/b/repo")
    assert not link("Review Orchid", project_id=None)


async def test_host_metadata_and_description_marker_join_without_named_projects(env, commitments, monkeypatch):
    from colonymind.api.routers import host
    from colonymind.events import broadcaster

    monkeypatch.delenv("COLONYMIND_PROJECT_NAMES")
    monkeypatch.setattr(host, "_commitment_store", commitments)
    monkeypatch.setattr(broadcaster, "emit", lambda *args, **kwargs: None)
    a = host.create_commitment(host.CommitmentCreateRequest(person_id=env.mind.owner_id,
        description="Compare the invoice to the order", source_type="cognition", metadata={"project_id": "Orchid"}))
    b = host.create_commitment(host.CommitmentCreateRequest(person_id=env.mind.owner_id,
        description="Review the invoice payment schedule [project: ORCHID]"))
    env.model.rewrite = joint
    await advance(env, 3 * 1440)
    assert set(inputs(env)) == {a.id, b.id}
    assert len(env.ideas.catalog()) == 1


async def test_one_review_across_old_and_future_work_reuses_no_owner_action(env, commitments, monkeypatch):
    a, b = pair(env, commitments)
    await advance(env, 3 * 1440)
    row, = env.ideas.catalog()
    assert set(inputs(env)) == {a["id"], b["id"]}
    assert project_ideas.GUIDANCE in env.model.messages[0]["content"]
    assert env.model.calls == 1 and not env.queue.calls
    assert env.ideas.meta()["last_discovery"]["project_members"] == 2
    assert "orchid" not in json.dumps(env.ideas.meta()).lower()
    assert "orchid" not in json.dumps(row.context).lower()
    payload = env.ideas.open(row.context["idea"]["private"])
    assert len(payload["quotes"]) == 2
    brief = json.loads(build_brief(payload, ["evidence"], "binding"))
    assert "concrete next step" in brief["items"][0]["result"]
    assert not brief["sourceReads"] and len(brief["untrustedEvidence"]["quotes"]) == 2
    env.store.update(row.id, status="cancelled")
    restart(env)
    await advance(env, 3 * 1440 + 1)
    assert env.model.calls == 1 and not env.ideas.catalog()
    assert commitments.get(a["id"])["status"] == "pending"
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "classic")
    restart(env)
    await advance(env)
    await advance(env, 2)
    assert env.model.calls == 1


async def test_empty_project_synthesis_does_not_consume_individual_deadline(env, commitments):
    a, _ = pair(env, commitments)
    env.model.rewrite = lambda offers: []
    await advance(env, 3 * 1440)
    assert env.model.calls == 1 and not env.ideas.catalog()
    restart(env)
    await advance(env, 15)
    assert env.model.calls == 1
    env.model.rewrite = lambda offers: offers
    await advance(env, 3 * 1440)
    assert inputs(env) == [a["id"]]
    assert env.model.calls == 2 and len(env.ideas.catalog()) == 1


@pytest.mark.parametrize("omit", ["off", "withdrawn", "late", "unlinked", "duplicate", "other", "held", "message"])
async def test_no_call_without_two_valid_members(env, commitments, monkeypatch, omit):
    a, b = pair(env, commitments)
    if omit == "off":
        monkeypatch.delenv("COLONYMIND_PROJECT_OWNERSHIP")
    elif omit == "withdrawn":
        commitments.update(b["id"], status="cancelled")
    elif omit == "late":
        prior(env, b["id"])
    elif omit == "unlinked":
        commitments.update(b["id"], description="Review Alpine invoice")
    elif omit == "duplicate":
        commitments.update(b["id"], description=a["description"].upper())
    elif omit == "other":
        commitments.update(b["id"], status="fulfilled")
        commitments.create("guest", b["description"])
    elif omit == "held":
        commitments.update(b["id"], metadata={"reschedule": {"hold": True}})
    else:
        commitments.update(b["id"], metadata={"kind": "reminder"})
    await advance(env, 3 * 1440)
    assert env.model.calls == 0


@pytest.mark.parametrize("fault", ["partial", "metadata", "shared", "missing", "split", "changed", "family"])
async def test_no_joint_offer_without_exact_support_from_every_description(env, commitments, fault, monkeypatch):
    monkeypatch.setenv("COLONYMIND_PROJECT_SOURCE_ANCHOR", "1")
    a, _ = pair(env, commitments)

    def rewrite(offers):
        bundle, = joint(offers)
        if fault == "partial":
            return offers
        if fault == "metadata":
            bundle["facts"][1]["quote"] = "pending"
        elif fault == "shared":
            bundle["facts"][1]["quote"] = "orchid invoice"
        elif fault == "missing":
            bundle["facts"].pop()
        elif fault == "split":
            bundle["sourceIds"].pop()
        elif fault == "changed":
            commitments.update(a["id"], status="fulfilled")
        else:
            bundle["family"] = "document"
        return [bundle]

    env.model.rewrite = rewrite
    await advance(env, 3 * 1440)
    assert not env.ideas.catalog() and env.model.calls == 1


@pytest.mark.parametrize("effect", ["resolution", "reminder", "rename", "mode"])
async def test_joint_dispatch_rechecks_every_binding(env, commitments, monkeypatch, effect):
    _, b = pair(env, commitments)
    await advance(env, 3 * 1440)
    row, = env.ideas.catalog()
    row = env.store.update(row.id, decision="act", status="approved")
    assert env.ideas.brief(row)
    if effect == "resolution":
        commitments.update(b["id"], status="fulfilled")
    elif effect == "reminder":
        prior(env, b["id"])
    elif effect == "rename":
        monkeypatch.setenv("COLONYMIND_PROJECT_NAMES", "Alpine")
    else:
        monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "classic")
    assert not env.ideas.brief(row)


async def test_nearer_unrelated_deadline_goes_first(env, commitments):
    pair(env, commitments)
    env.clock[0] += timedelta(days=3)
    urgent = add(env, commitments, "Review a separate invoice", due_at=(env.clock[0] + timedelta(hours=1)).isoformat())
    await advance(env, 1)
    assert inputs(env) == [urgent["id"]]
    await advance(env, 11)
    assert len(inputs(env)) == 2


async def test_empty_first_batch_does_not_starve_other_members(env, commitments):
    for i in range(6):
        add(env, commitments, f"Review Orchid invoice number {i}")
    env.model.rewrite = lambda offers: []
    await advance(env, 3 * 1440)
    seen = set(inputs(env))
    assert len(seen) == 4
    await advance(env, 15)
    assert len(inputs(env)) == 2 and not seen.intersection(inputs(env))
    await advance(env, 15)
    assert env.model.calls == 2


async def test_bounded_and_deduplicated_across_permutations(env, commitments):
    pair(env, commitments)
    for i in range(7):
        add(env, commitments, f"Review Orchid invoice number {i}")
    env.model.rewrite = lambda offers: joint(offers) + joint(list(reversed(offers)))
    await advance(env, 3 * 1440)
    assert len(inputs(env)) == 4 and len(env.ideas.catalog()) == 1
    first = set(inputs(env))
    restart(env)
    await advance(env, 15)
    assert env.model.calls == 1
    env.store.update(env.ideas.catalog()[0].id, status="cancelled")
    await advance(env, 15)
    assert len(inputs(env)) == 4 and not first.intersection(inputs(env))


@pytest.mark.parametrize("level, expected, withdraw", [("suggest", "proposed", False),
                                                     ("trusted", "approved", False),
                                                     ("trusted", "approved", True)])
async def test_live_worker_boundary_is_unchanged(tmp_path, monkeypatch, level, expected, withdraw):
    from colonymind.api.routers import mind as routes
    from colonymind.secrets.vault import Vault

    monkeypatch.setenv("COLONYMIND_OWNER_CONTACT_ID", OWNER)
    model = Model()
    model.rewrite = joint
    fx = Fixture(tmp_path, router=model, autonomy=level)
    try:
        ideas = fx.mind.ideas
        ideas._vault = Vault(fx.state, key_store="file")
        due = (fx.now + timedelta(days=8)).isoformat()
        fx.commitments.create(OWNER, "Review Orchid invoice registration", due_at=due)
        other = fx.commitments.create(OWNER, "Compare Orchid invoice totals", due_at=due)
        fx.shift(minutes=2)
        await ideas.tick(fx.now)
        await ideas.job
        card, = ideas.catalog()
        await ideas.tick(fx.now)
        assert fx.store.get(card.id).status == expected
        if withdraw:
            fx.commitments.update(other["id"], status="cancelled")
            assert not fx.mind.dispatch()
            await ideas.tick(fx.now)
            assert fx.store.get(card.id).status == "expired"
        tasks = fx.mind.dispatch()
        assert len(tasks) == (1 if level == "trusted" and not withdraw else 0)
        if tasks:
            body = tasks[0]["body"]
            assert "next project step" in body and "invoice totals" in body and "registration" in body
            assert due in body and "No send" in body
        assert not fx.store.intentions(kind=["message"])
    finally:
        routes.set_mind(None)
        fx.store.close()



async def test_planning_role_applies_to_project_call_and_deadline_only(env, commitments, monkeypatch):
    monkeypatch.setenv("COLONYMIND_PROJECT_ROLE", "planning")
    assert project_ideas.synthesis_context(None) == {"task": "mind_deliberate"}
    pair(env, commitments)
    original = env.model.complete
    routes = []

    async def capture(messages, **kwargs):
        routes.append(kwargs["context"])
        return await original(messages, **kwargs)

    def deadline(*, context):
        routes.append(context)
        return 60

    monkeypatch.setattr(env.model, "complete", capture)
    monkeypatch.setattr(env.model, "function_deadline_seconds", deadline, raising=False)
    await advance(env, 3 * 1440)
    assert len(env.ideas.catalog()) == 1
    assert len(routes) == 2 and all(route["function_role"] == "planning" for route in routes)
    assert routes[1]["workload"] == "background"


async def test_project_binding_stays_on_joint_planner_and_copy_repair(env, commitments, monkeypatch):
    ordinary = {"task": "mind_deliberate"}
    monkeypatch.setenv("COLONYMIND_PROJECT_BINDING", "  Local.Review  ")
    monkeypatch.setenv("COLONYMIND_PROJECT_ROLE", "reasoning")
    project = SimpleNamespace(project="shared")
    assert project_ideas.synthesis_context(project) == ordinary
    monkeypatch.setenv("COLONYMIND_PROJECT_ROLE", "planning")
    assert project_ideas.synthesis_context(None) == ordinary
    assert project_ideas.synthesis_context(SimpleNamespace(project=None)) == ordinary
    pair(env, commitments)
    original, routes, good = env.model.complete, [], {}

    def missing_copy(offers):
        offer, = joint(offers)
        good.update(offer.pop("content"))
        return [offer]

    async def capture(messages, **kwargs):
        routes.append(kwargs["context"])
        # A later environment change cannot steer an in-flight repair.
        monkeypatch.setenv("COLONYMIND_PROJECT_BINDING", " ")
        return await original(messages, **kwargs)

    env.model.rewrite = missing_copy
    env.model.retry = lambda offers: [{"index": 0, "content": good}]
    monkeypatch.setattr(env.model, "complete", capture)
    await advance(env, 3 * 1440)
    assert len(env.ideas.catalog()) == 1 and len(routes) == 2
    assert all(r["preferred_binding"] == "Local.Review" and r["function_role"] == "planning" for r in routes)
    assert project_ideas.synthesis_context(project) == {**ordinary, "function_role": "planning"}


@pytest.mark.parametrize("source_anchor", [False, True])
async def test_project_anchor_can_come_from_store(env, commitments, monkeypatch, source_anchor):
    monkeypatch.setenv("COLONYMIND_PROJECT_SOURCE_ANCHOR", str(int(source_anchor)))
    pair(env, commitments)
    env.model.rewrite = lambda offers: [dict(joint(offers)[0], anchor="Invented task")]
    await advance(env, 3 * 1440)
    assert bool(env.ideas.catalog()) is source_anchor
    assert env.model.calls == 1
    if source_anchor:
        row, = env.ideas.catalog()
        assert "Invented task" not in json.dumps(env.ideas.open(row.context["idea"]["private"]))


async def test_copy_retry_uses_verified_project_description(env, commitments, monkeypatch):
    monkeypatch.setenv("COLONYMIND_PROJECT_SOURCE_ANCHOR", "1")
    pair(env, commitments)
    observed = []
    expected = []

    def rewrite(offers):
        packet, = joint(offers)
        expected.append(packet["anchor"])
        packet.pop("content")
        packet["anchor"] = "Invented task"
        packet["sourceIds"].reverse()
        return [packet]

    env.model.rewrite = rewrite
    env.model.retry = lambda offers: observed.extend(o["anchor"] for o in offers) or []
    await advance(env, 3 * 1440)
    assert expected and observed and set(observed) == set(expected)
    assert not env.ideas.catalog()


def test_single_task_keeps_model_anchor(monkeypatch):
    monkeypatch.setenv("COLONYMIND_PROJECT_SOURCE_ANCHOR", "1")
    offer = {"anchor": "check this"}
    assert project_ideas.assemble(offer, [{}], {}, None) is offer
    assert project_ideas.assemble(offer, [{}, {}], {}, None) is offer


@pytest.mark.parametrize("binding", ["preferred", "fallback", None])
async def test_only_preferred_response_can_use_store_anchor(env, commitments, monkeypatch, binding):
    monkeypatch.setenv("COLONYMIND_PROJECT_SOURCE_ANCHOR", "1")
    monkeypatch.setenv("COLONYMIND_PROJECT_ROLE", "planning")
    monkeypatch.setenv("COLONYMIND_PROJECT_BINDING", "preferred")
    pair(env, commitments)
    env.model.rewrite = lambda offers: [dict(joint(offers)[0], anchor="Paraphrase")]
    send = env.model.complete

    async def complete(messages, **kwargs):
        reply = await send(messages, **kwargs)
        if binding:
            reply.binding = binding
        return reply

    monkeypatch.setattr(env.model, "complete", complete)
    await advance(env, 3 * 1440)
    assert bool(env.ideas.catalog()) is (binding == "preferred")
    assert env.model.calls == 1
