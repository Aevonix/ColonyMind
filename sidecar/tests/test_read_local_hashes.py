"""Reusing message hashes must preserve revision, membership, and ambiguous pairs."""
from __future__ import annotations

import json

from colonymind.beliefs.source_projection import SourceClaimProjection
from colonymind.beliefs.source_time import MemoryTimeQuery
from colonymind.memory import curated
from colonymind.memory.recall import source_candidates
from colonymind.turns import TurnIdempotencyLedger, idempotency, source_annotations

SCOPE = {"contact_id": "reader", "session_id": "room"}
FIRST = {"role": "user", "content": "The station opens at sunrise."}
SECOND = {"role": "user", "content": "The road crosses the valley."}
OTHER = {"role": "user", "content": "Turn left at the sign."}


def record(tmp_path, messages, *, scope="person"):
    ledger = TurnIdempotencyLedger(tmp_path / "ledger.db")
    ledger.record_source("turn", **SCOPE, messages=messages, scope=scope, derive_claims=False)
    return ledger


def hit(message):
    return dict(message, turn_id="turn", source_message_hash=idempotency.source_message_hash("room", message))


def prepare(projection, hits):
    return projection.prepare_context([], hits, **SCOPE, time_query=MemoryTimeQuery(),
                                      include_conversation_inputs=True)[1]


def test_repeated_excerpts_hash_unrelated_sibling_once_per_read(tmp_path, monkeypatch):
    ledger = record(tmp_path, [FIRST, SECOND, OTHER])
    hits = [hit(FIRST), hit(SECOND)] * 3
    original = idempotency.source_message_hash
    calls = []

    def counted(session_id, message):
        if message["content"] == OTHER["content"]:
            calls.append(session_id)
        return original(session_id, message)

    monkeypatch.setattr(idempotency, "source_message_hash", counted)
    projection = SourceClaimProjection(ledger)
    for read in (1, 2):
        rows = prepare(projection, hits)
        assert [r["content"] for r in rows] == [h["content"] for h in hits]
        assert calls == ["room"] * (2 * read - 1)
        expanded = source_annotations.expand(ledger, rows, **SCOPE)
        assert [r["_annotation_message_hashes"] for r in expanded] == [
            {"turn": [h["source_message_hash"]]} for h in hits]
        assert calls == ["room"] * (2 * read)


def test_repeated_hash_does_not_turn_into_a_single_reply(tmp_path, monkeypatch):
    ledger = record(tmp_path, [FIRST, SECOND, FIRST])
    projection = SourceClaimProjection(ledger)

    def unexpected(*args, **kwargs):
        raise AssertionError("Ambiguous input reached the direct reply lookup")

    monkeypatch.setattr(projection, "_direct_reply", unexpected)
    rows = prepare(projection, [hit(FIRST)])
    assert [r["kind"] for r in rows] == ["source_quote"]


def test_each_match_is_independent_after_a_consumer_mutates_it(tmp_path, monkeypatch):
    ledger = record(tmp_path, [FIRST, OTHER])
    projection = SourceClaimProjection(ledger)
    seen = []

    def consume(conn, source, message, **scope):
        seen.append(message.pop("content"))
        return False

    monkeypatch.setattr(projection, "_direct_reply", consume)
    hits = [hit(FIRST)] * 2
    assert len(prepare(projection, hits)) == 2
    assert seen == [FIRST["content"]] * 2


def test_re_read_parent_supersedes_exactly_the_indexed_revision(tmp_path, monkeypatch):
    answer = {"role": "assistant", "content": "Take the train."}
    ledger = record(tmp_path, [FIRST, answer])
    projection = SourceClaimProjection(ledger)
    seen = []

    def revised(conn, source, message, **scope):
        return dict(source, messages_json=json.dumps([SECOND, answer])), SECOND

    def check(conn, source, message, **scope):
        seen.append(message)
        return False

    monkeypatch.setattr(projection, "_direct_input", revised)
    monkeypatch.setattr(projection, "_direct_reply", check)
    prepare(projection, [hit(answer), hit(SECOND), hit(FIRST)])
    assert seen == [SECOND]


def test_an_annotation_or_withdrawal_invalidates_an_earlier_expansion(tmp_path):
    ledger = record(tmp_path, [FIRST, SECOND], scope="session")
    rows = source_candidates([hit(FIRST), hit(SECOND)])
    old = source_annotations.expand(ledger, rows, **SCOPE)
    assert len(old) == 2
    ref, = ledger.source_references(["turn"], **SCOPE)
    note = ledger.append_source_annotation(**SCOPE, **ref, annotation_id="note",
        excerpt=FIRST["content"], correction="The station opens at noon.", author_principal="reader")
    assert source_annotations.current_candidates(ledger, old, **SCOPE) == old[1:]
    current = source_annotations.expand(ledger, rows, **SCOPE)
    assert current[0]["_annotation_ids"] == (note["source_id"],)
    assert current[1] == old[1]
    for changed in ({"contact_id": "visitor"}, {"session_id": "elsewhere"}):
        assert source_annotations.current_candidates(ledger, current, **(SCOPE | changed)) == []
    curated.forget_sources(ledger, "reader", source_ids=["turn"])
    assert source_annotations.current_candidates(ledger, current, **SCOPE) == []
    assert source_annotations.expand(ledger, rows, **SCOPE) == []
