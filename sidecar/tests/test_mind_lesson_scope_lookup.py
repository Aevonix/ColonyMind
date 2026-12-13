"""Lesson lookup stays in the owner's mind session and retains event order."""

import json
from contextlib import closing

from colonymind.mind.lessons import PREFIX, SESSION, Lessons
from colonymind.turns.idempotency import TurnIdempotencyLedger


def test_ledger_lookup_preserves_both_scopes_session_order_and_deletion(tmp_path):
    ledger = TurnIdempotencyLedger(tmp_path / "turn-idempotency.db")
    lessons = Lessons(ledger=ledger, store=None, owner_id="owner", autobiography=None)
    early, late = "2026-01-10T00:00:00Z", "2026-01-11T00:00:00Z"
    rows = [
        ("owner", "person", SESSION, PREFIX + "later", None),
        ("owner", "session", SESSION, PREFIX + "second", early),
        ("owner", "person", SESSION, PREFIX + "first", early),
        ("guest", "person", SESSION, PREFIX + "guest", early),
        ("owner", "person", "another", PREFIX + "other", early),
        ("owner", "person", SESSION, "ordinary", early),
    ]
    with closing(ledger._connect()) as conn, conn:
        for i, (owner, scope, session, ident, occurred) in enumerate(rows):
            doc = [
                {"role": "assistant", "content": "fixture", "metadata": {"position": i}}
            ]
            conn.execute(
                "INSERT INTO turn_sources(turn_id, content_sha256, contact_id, session_id, scope, "
                "messages_json, ingested_at, occurred_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    ident,
                    f"{i:064x}",
                    owner,
                    session,
                    scope,
                    json.dumps(doc),
                    late,
                    occurred,
                ),
            )
    assert [entry["metadata"]["position"] for entry in lessons._entries()] == [1, 2, 0]
    with closing(ledger._connect()) as conn, conn:
        conn.execute("DELETE FROM turn_sources WHERE turn_id=?", (PREFIX + "second",))
    assert [entry["metadata"]["position"] for entry in lessons._entries()] == [2, 0]
