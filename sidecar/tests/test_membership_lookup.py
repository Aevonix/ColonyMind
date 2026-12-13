"""An identical quotation can acquire different evidence between scoped reads."""
import json

from colonymind.beliefs.source_projection import SourceClaimProjection
from colonymind.beliefs.source_time import MemoryTimeQuery
from colonymind.turns import TurnIdempotencyLedger, idempotency, source_annotations


def test_membership_reads_changed_dependencies_even_when_message_hash_is_identical(tmp_path, monkeypatch):
    ledger = TurnIdempotencyLedger(tmp_path / "ledger.db")
    scope = {"contact_id": "owner", "session_id": "here"}
    message = {"role": "assistant", "content": "Road closed until noon."}
    ledger.record_source("snapshot", messages=[message], scope="session", derive_claims=False, **scope)
    digest = idempotency.source_message_hash("here", message)
    query = dict(message, turn_id="snapshot", source_message_hash=digest)
    original = source_annotations.correction_membership
    observed = []

    def reassigned(conn, source_id, message_hash, **options):
        # The SQL read sees two revised copies with different provenance and
        # identical words. Neither the turn id nor the message hash changed.
        refs = [{"source_id": s, "source_version": s * 64} for s in ("a", "b")]
        revised = [dict(message, _supplied_sources=[ref]) for ref in refs]
        conn.execute("UPDATE turn_sources SET messages_json=? WHERE turn_id=?", (json.dumps(revised), source_id))
        baseline = original(conn, source_id, message_hash)
        actual = original(conn, source_id, message_hash, **options)
        assert actual == baseline == frozenset(("source", s, s * 64) for s in ("a", "b"))
        observed.append(actual)
        return actual

    monkeypatch.setattr(source_annotations, "correction_membership", reassigned)
    SourceClaimProjection(ledger).prepare_context([], [query], **scope, time_query=MemoryTimeQuery(),
                                                  include_conversation_inputs=True)
    assert len(observed) == 1
