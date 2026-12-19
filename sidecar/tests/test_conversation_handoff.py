"""The handoff only uses attributed conversations in private sessions."""

import sys
from test_colonymind_memory_provider import (
    provider_mod,
    _privacy_posture,
    _instance,
    _make_provider,
    _FakeHttpx,
    _RESOLVE,
    _ASSEMBLE,
)
from datetime import timedelta
from types import SimpleNamespace
import pytest
from httpx import ASGITransport, AsyncClient

from colonymind.memory import handoff
from test_context_packet import app_with_key, assemble_body, wired
from test_owner_continuity import continuity
from onekey import KEY


@pytest.fixture
def active(continuity, monkeypatch):
    monkeypatch.setenv("COLONYMIND_CONVERSATION_HANDOFF", "on")
    owner, guest, _, ledger, now = continuity

    def save(
        name,
        platform="voice",
        minutes=1,
        *,
        person=owner,
        session=None,
        direct=True,
        scope="person",
        content=None,
        role="user",
    ):
        return ledger.record_source(
            name,
            contact_id=person,
            session_id=session or "other-" + name,
            scope=scope,
            channel_id=platform + ":private-handle",
            derive_claims=False,
            occurred_at=(now - timedelta(minutes=minutes)).isoformat(),
            direct_conversation=direct,
            messages=[dict(role=role, content=content or name)],
        )

    def read():
        return handoff.read(
            ledger, contact_id=owner, session_id="s-1", channel="mobile"
        )

    return save, read, owner, guest


def test_across_sessions_and_platforms(active):
    save, read, _, guest = active
    save("purple binder", "whatsapp", 5)
    save("move meeting", "companion", 4)
    for k in range(36):
        save(f"recent update {k}", minutes=k / 12)
    save("in another household", person=guest)
    save("future", minutes=-2)
    save("retired", minutes=5000)
    save("local", session="s-1")
    save("private by session", scope="session")
    save("progress", direct=False)
    data = read()
    assert len(data["body"]) <= handoff.MAX_CHARS
    assert {r["source_id"] for r in data["citations"]} == {
        "purple binder",
        "move meeting",
        *(f"recent update {n}" for n in range(4)),
    }
    assert data["body"].index("purple binder") < data["body"].index("move meeting")
    assert "private-handle" not in data["body"]


def test_replay_cannot_promote_or_retain_forgotten_turn(active, monkeypatch):
    save, read, _, _ = active
    save("old", direct=False)
    assert save("old", direct=True) is False
    save("Do not read my verification code")
    save("synthetic", content="one two three four. more words")
    assert read() is None
    save("fresh")
    assert read()["citations"][0]["source_id"] == "fresh"
    monkeypatch.setattr(handoff.curated, "is_forgotten", lambda *a: True)
    assert read() is None


def test_changed_sources_fail_closed(active, monkeypatch):
    save, read, _, _ = active
    save("new")
    original = handoff.current_candidates
    calls = []

    def changed(*args, **kw):
        calls.append(1)
        return original(*args, **kw) if len(calls) == 1 else []

    monkeypatch.setattr(handoff, "current_candidates", changed)
    assert read() is None and len(calls) == 2


@pytest.mark.parametrize(
    "metadata,allowed",
    [
        ({"answer": {"chat_type": "dm", "chat_id": "room"}}, True),
        ({"direct_conversation": True}, True),
        (
            {
                "direct_conversation": True,
                "answer": {"chat_type": "group", "chat_id": "room"},
            },
            False,
        ),
        ({"direct_conversation": True, "run": "cron"}, False),
        ({"chat_type": "room", "direct_conversation": True}, False),
        ({}, False),
    ],
)
def test_capture(active, metadata, allowed):
    body = SimpleNamespace(
        sender=SimpleNamespace(group_id="", platform="mobile"),
        context=SimpleNamespace(metadata=metadata, channel_id="mobile:private"),
        source_only=False,
        checkpoint_messages=None,
    )
    assert (
        handoff.direct_source(body, resolved=True, owner=True, authenticated=True)
        is allowed
    )
    assert not handoff.direct_source(
        body, resolved=False, owner=True, authenticated=True
    )
    assert not handoff.direct_source(
        body, resolved=True, owner=False, authenticated=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meta,person,allowed",
    [
        ({"owner_private_turn": True}, True, True),
        ({"direct_conversation": True}, True, True),
        ({"owner_private_turn": True, "chat_type": "group"}, True, False),
        ({"owner_private_turn": True, "group_id": "room"}, True, False),
        ({"owner_private_turn": True, "kanban_task": "work"}, True, False),
        ({"owner_private_turn": True}, False, False),
        ({}, True, False),
    ],
)
async def test_full_request(active, meta, person, allowed):
    save, _, owner, guest = active
    save("garden plan", "whatsapp", 2)
    save("water the tulips", "voice", 1)
    body = assemble_body(owner if person else guest, query="And what was next?")
    body["context"].update(
        channel_id="companion", metadata={"conversation_handoff": True, **meta}
    )
    async with AsyncClient(
        transport=ASGITransport(app=app_with_key()), base_url="http://test"
    ) as client:
        r = await client.post(
            "/v1/host/context/assemble",
            json=body,
            headers={"Authorization": "Bearer " + KEY},
        )
    assert r.status_code == 200, r.text
    section = next(
        (s for s in r.json()["sections"] if s["id"] == "colonymind-owner-continuity"),
        None,
    )
    assert bool(section) is allowed
    if allowed:
        assert len(section["citations"]) == 2
        assert all(s in section["body"] for s in ("garden plan", "water the tulips"))


@pytest.mark.asyncio
async def test_lightweight_clock_does_not_replay_uncited_prose(active, continuity):
    from test_owner_continuity import brief

    owner, _, log, _, now = continuity
    log.log(
        owner,
        channel="sms:private",
        summary="A discarded older exchange",
        ts=now.isoformat(),
    )
    result = await brief(owner)
    assert "continuity" not in result
    assert "owner_timezone" in result and result["body"]


@pytest.mark.parametrize(
    "toggle,private,turn,recorded,expected",
    [
        (True, True, True, True, True),
        (True, True, True, False, False),
        (True, False, True, True, False),
        (False, True, True, True, False),
        (True, True, False, True, False),
    ],
)
def test_text_provider_pins_the_current_answer(
    provider_mod, monkeypatch, toggle, private, turn, recorded, expected
):
    monkeypatch.setenv("COLONYMIND_CONVERSATION_HANDOFF", "on" if toggle else "off")
    refs = [{"source_id": "trial", "source_version": "c" * 64}]
    fake = _FakeHttpx(
        routes={
            _RESOLVE: {"contact_id": "cid-base"},
            _ASSEMBLE: {
                "sections": [
                    {
                        "id": "colonymind-owner-continuity",
                        "body": "previous conversation",
                        "citations": refs,
                    }
                ]
            },
        }
    )
    provider = _make_provider(provider_mod, fake, monkeypatch)
    monkeypatch.setattr(provider, "_owner_private_turn", lambda *a: private)
    if turn:
        provider._turn_ids["sid"] = "t1"
    calls = []

    def pin(**kw):
        calls.append(kw)
        return recorded

    monkeypatch.setitem(
        sys.modules, "colonymind_capture", SimpleNamespace(record_answer_sources=pin)
    )
    sections, _ = provider._assemble(
        "follow up", session_id="sid", contact_id="cid-base"
    )
    assert ("previous conversation" in str(sections)) is expected
    assert calls == (
        [dict(session_id="sid", turn_id="t1", source_refs=refs)]
        if toggle and turn and private
        else []
    )
