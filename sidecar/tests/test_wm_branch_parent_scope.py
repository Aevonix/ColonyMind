"""Parent erasure in either ledger scope masks the branch across new reads."""

import pytest

from colonymind.memory import curated
from colonymind.memory.branches import BranchStore
from colonymind.turns.idempotency import TurnIdempotencyLedger


@pytest.mark.parametrize("forgotten", ["person", "session"])
def test_branch_parents_include_both_scopes_for_only_the_owner_session(tmp_path, forgotten):
    ledger = TurnIdempotencyLedger(tmp_path / "turn-idempotency.db")
    store = BranchStore(ledger, key=b"fixture-key")
    for ident, subject, session, scope in (
        ("person", "owner", "parent", "person"),
        ("session", "owner", "parent", "session"),
        ("another", "owner", "another", "person"),
        ("guest", "guest", "parent", "person"),
    ):
        ledger.record_source(
            ident, contact_id=subject, session_id=session, scope=scope,
            messages=[{"role": "user", "content": f"Fixture {ident}."}],
        )
    store.capture(
        parent_session="parent", child_session="child", requester="owner",
        messages=[{"role": "assistant", "content": "Worker summary."}],
    )
    session = store.session_branch("parent", requester="owner")
    assert {span["record_id"] for span in session["spans"]} == {"person", "session"}
    before = store.list_branches("parent", requester="owner")
    assert len(before) == 2
    curated.forget_sources(ledger, "owner", source_ids=["another"])
    assert store.list_branches("parent", requester="owner") == before
    curated.forget_sources(ledger, "owner", source_ids=[forgotten])
    assert store.list_branches("parent", requester="owner") == []
