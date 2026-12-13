"""A short pause before a captured singleton consumes a future project's action."""
from datetime import timedelta

import pytest

from colonymind.commitments.extract import record_items
from colonymind.mind import project_ideas
from test_commitment_capture_safety import _item
from test_grounded_ideas import env  # noqa: F401
from test_grounded_ideas_commitments import commitments  # noqa: F401
from test_idea_discovery import add, advance, inputs, prior, restart
from test_project_ideas import joint


@pytest.fixture(autouse=True)
def active(monkeypatch):
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "incremental")
    monkeypatch.setenv("COLONYMIND_PROJECT_CAPTURE", "1")
    monkeypatch.setenv("COLONYMIND_PROJECT_OWNERSHIP", "1")
    monkeypatch.setenv("COLONYMIND_PROJECT_NAMES", "Orchid")


def capture(env, commitments, description="Review invoice totals", *, turn="turn-a", project="Orchid"):
    owner = env.mind.owner_id
    result = record_items([_item(description)], person_id=owner, owner_id=owner,
                          owner_text=f"[project: {project}] {description}", turn_id=turn,
                          private_owner_turn=True, commitment_store=commitments, existing=[], rejections=[])
    ident, = result["created"]
    row = commitments.get(ident)
    assert row["metadata"]["project_id"] == project.casefold()
    return row


async def test_adjacent_captures_join_without_a_single_offer(env, commitments):
    first = capture(env, commitments)
    await advance(env, 2)
    assert env.model.calls == 0 and not env.ideas.catalog()
    assert not env.ideas.meta().get("discovery")
    restart(env)
    second = capture(env, commitments, "Compare invoice entries", turn="turn-b")
    env.model.rewrite = joint
    await advance(env, 1)
    assert set(inputs(env)) == {first["id"], second["id"]}
    assert env.ideas.meta()["last_discovery"]["project_members"] == 2
    card, = env.ideas.catalog()
    assert env.ideas.valid(card)
    await advance(env, 20)
    assert env.model.calls == 1 and not env.store.intentions(kind=["message"])


async def test_lone_row_uses_creation_time_even_after_edit_and_restart(env, commitments):
    item = capture(env, commitments)
    env.clock[0] += timedelta(minutes=9, seconds=59)
    await advance(env)
    assert not env.model.calls and not env.ideas.meta().get("discovery")
    commitments.update(item["id"], description="Review corrected invoice totals")
    restart(env)
    env.clock[0] += timedelta(seconds=1)
    await advance(env)
    assert inputs(env) == [item["id"]] and "project_members" not in env.ideas.meta()["last_discovery"]
    await advance(env, 20)
    assert env.model.calls == 1 and len(env.ideas.catalog()) == 1


async def test_wait_uses_no_extra_lookups_or_inference(env, commitments, monkeypatch):
    capture(env, commitments)
    def unexpected(*args, **kwargs):
        pytest.fail("no action history needed while waiting")

    monkeypatch.setattr(env.store, "covered_commitments", unexpected)
    monkeypatch.setattr(env.store, "issued_idea_actions", unexpected)
    for minutes in [1, 1, 5]:
        await advance(env, minutes)
    assert not env.model.calls


@pytest.mark.parametrize("field", ["COLONYMIND_PROJECT_CAPTURE", "COLONYMIND_PROJECT_OWNERSHIP"])
async def test_switch_off_does_not_delay_or_retract_existing_offer(env, commitments, monkeypatch, field):
    item = capture(env, commitments)
    monkeypatch.delenv(field)
    await advance(env, 2)
    assert inputs(env) == [item["id"]]
    card, = env.ideas.catalog()
    monkeypatch.setenv(field, "1")
    assert env.ideas.valid(card)
    await advance(env, 11)
    assert env.model.calls == 1


async def test_classic_path_unchanged(env, commitments, monkeypatch):
    row = capture(env, commitments)
    monkeypatch.setenv("COLONYMIND_IDEA_DISCOVERY", "classic")
    await advance(env)
    await advance(env, 2)
    assert inputs(env) == [row["id"]]
    assert not env.ideas.meta().get("discovery")


@pytest.mark.parametrize("source,meta", [
    ("manual", {"project_id": "Orchid", "source_turn": "turn-a"}),
    ("cognition", {"project_id": "Orchid"}),
    ("cognition", {"source_turn": "turn-a"}),
    ("cognition", {"project_id": None, "source_turn": "turn-a"}),
    ("cognition", {"project_id": "unknown", "source_turn": "turn-a"}),
    ("cognition", {"project_id": "Orchid", "source_turn": " "}),
    ("cognition", {"project_id": "Orchid", "source_turn": True}),
])
async def test_no_delay_without_explicit_capture_provenance(env, commitments, source, meta):
    item = add(env, commitments, "Review Orchid invoice", source_type=source, metadata=meta)
    await advance(env, 1)
    assert inputs(env) == [item["id"]]


async def test_new_deadline_ends_wait_early(env, commitments):
    item = capture(env, commitments)
    await advance(env, 1)
    assert not env.model.calls
    commitments.update(item["id"], due_at=(env.clock[0] + timedelta(hours=1)).isoformat())
    await advance(env)
    assert inputs(env) == [item["id"]]


async def test_other_deadlines_and_nonprojects_keep_their_place(env, commitments):
    waiting = capture(env, commitments)
    ordinary = add(env, commitments, "Compare invoice rates")
    due = add(env, commitments, "Check other invoice", due_at=(env.clock[0] + timedelta(minutes=45)).isoformat())
    await advance(env, 2)
    assert inputs(env) == [due["id"], ordinary["id"]]
    await advance(env, 11)
    assert inputs(env) == [waiting["id"]]


@pytest.mark.parametrize("state", ["cancelled", "fulfilled", "covered", "held"])
async def test_wait_is_not_a_new_grant_or_rearm(env, commitments, state):
    item = capture(env, commitments)
    await advance(env, 2)
    if state == "covered":
        prior(env, item["id"])
    elif state == "held":
        commitments.update(item["id"], metadata={**item["metadata"], "reschedule": {"hold": "owner"}})
    else:
        commitments.update(item["id"], status=state)
    await advance(env, 10)
    assert not env.model.calls and not env.ideas.catalog()


async def test_different_projects_cannot_create_a_pair(env, commitments):
    a = capture(env, commitments)
    b = capture(env, commitments, "Compare invoice entries", turn="turn-b", project="Willow")
    await advance(env, 2)
    assert not env.model.calls
    await advance(env, 8)
    assert set(inputs(env)) == {a["id"], b["id"]}
    assert project_ideas.GUIDANCE not in env.model.messages[0]["content"]


async def test_late_second_does_not_replay_prior_issued_action(env, commitments):
    a = capture(env, commitments)
    await advance(env, 10)
    assert inputs(env) == [a["id"]]
    b = capture(env, commitments, "Compare invoice entries", turn="turn-b")
    await advance(env, 11)
    assert inputs(env) == [b["id"]]
    assert project_ideas.GUIDANCE not in env.model.messages[0]["content"]


async def test_earlier_deadline_does_not_claim_joint_work_as_individual_offers(env, commitments):
    a = capture(env, commitments)
    b = capture(env, commitments, "Compare invoice entries", turn="turn-b")
    urgent = add(env, commitments, "Review an unrelated invoice",
                 due_at=(env.clock[0] + timedelta(minutes=45)).isoformat())
    await advance(env, 1)
    assert inputs(env) == [urgent["id"]]
    env.model.rewrite = joint
    await advance(env, 10)
    assert set(inputs(env)) == {a["id"], b["id"]}
    assert env.ideas.meta()["last_discovery"]["project_members"] == 2


async def test_mixed_project_with_older_dated_member_forms_immediately(env, commitments):
    a = add(env, commitments, "Verify Orchid invoice entries", due_at=(env.clock[0] + timedelta(days=8)).isoformat())
    await advance(env, 15)
    assert env.model.calls == 0
    b = capture(env, commitments)
    env.model.rewrite = joint
    await advance(env, 1)
    assert set(inputs(env)) == {a["id"], b["id"]}
    assert env.ideas.meta()["last_discovery"]["project_members"] == 2
