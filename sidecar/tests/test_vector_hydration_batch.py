"""Repeated projections must always pass the live source checks."""

import asyncio
import json
import sqlite3
import threading
from contextlib import closing
from types import SimpleNamespace

import pytest
from colonymind.memory import curated, producers, turn_budget
from colonymind.turns import idempotency
from colonymind.turns import source_vectors as vectors
from test_plasticity_query_adapter_driver import runtime  # noqa: F401


@pytest.fixture
def sample(tmp_path):
    ledger = idempotency.TurnIdempotencyLedger(tmp_path / 'turns.db')
    for name in ('turn', 'seed'):
        ledger.record_source(name, contact_id='owner', session_id='room', scope='session',
            messages=[{'role': 'user', 'content': name + 'a' * 2450}], derive_claims=False)
    with closing(ledger._read_connect()) as db:
        row = db.execute("SELECT * FROM turn_sources WHERE turn_id='turn'").fetchone()
        _, metadata = next(vectors.chunks(db, row))
    return vectors.SourceVectors(ledger, None, None), SimpleNamespace(metadata=metadata)


def visible(projection, hits, index):
    return projection._hydrate_hits(hits, contact_id='owner', session_id='room', index=index)


@pytest.mark.asyncio
async def test_one_read_handle_per_worker_all_membership_checks(sample, monkeypatch):
    projection, hit = sample
    ledger = projection.ledger
    opener, forgotten, digest = ledger._read_connect, curated.is_forgotten, idempotency.source_message_hash
    handles, fences, hashes = [], [], []

    def connect():
        conn = opener()
        handles.append(conn)
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        return conn

    def checked(*args):
        fences.append(True)
        return forgotten(*args)

    def hashed(*args):
        hashes.append(True)
        return digest(*args)

    expected = vectors.hydrate(ledger, hit.metadata, contact_id='owner', session_id='room')
    assert expected and expected['excerpt_truncated']
    monkeypatch.setattr(ledger, '_read_connect', connect)
    monkeypatch.setattr(curated, 'is_forgotten', checked)
    monkeypatch.setattr(idempotency, 'source_message_hash', hashed)
    index = {}

    def verify():
        valid, media = visible(projection, [hit] * 15, index)
        assert valid == [expected] * 15 and not media
        assert valid[0] is not valid[1]
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            handles[-1].execute('SELECT 1')

    with turn_budget.turn(turn_budget.TurnBudget(wait_s=5)):
        await producers.read(verify)
        await producers.read(verify)
    assert (len(handles), len(fences), len(hashes)) == (2, 30, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize('change', [
    "UPDATE turn_sources SET contact_id='other'",
    "UPDATE turn_sources SET session_id='other'",
    "UPDATE turn_sources SET scope='person'",
    """UPDATE turn_sources SET messages_json='[{"role":"user","content":"updated"}]'""",
    "DELETE FROM turn_sources WHERE turn_id='turn'",
    "INSERT INTO source_attribution_invalidations VALUES ('turn','corrected','op')",
])
async def test_change_after_first_hit_is_seen_by_same_handle(sample, change):
    projection, hit = sample

    def sequence():
        yield hit
        with closing(sqlite3.connect(projection.ledger.db_path)) as writer, writer:
            writer.execute(change)
        yield hit

    with turn_budget.turn(turn_budget.TurnBudget(wait_s=5)):
        rows, media = await producers.read(visible, projection, sequence(), {})
    assert len(rows) == 1 and rows[0]['turn_id'] == 'turn' and not media


@pytest.mark.asyncio
async def test_no_viewer_or_proof_reuse(sample):
    projection, hit = sample
    index = {}
    invalid = [SimpleNamespace(metadata={**hit.metadata, key: 'other'}) for key in
               ('scope_key', 'source_uri', 'source_projection', 'content_hash', 'source_message_hash')]
    with turn_budget.turn(turn_budget.TurnBudget(wait_s=5)):
        rows, _ = await producers.read(visible, projection, [hit, *invalid, hit], index)
        assert len(rows) == 2
        for contact, session in [('guest', 'room'), ('owner', 'elsewhere')]:
            assert await producers.read(projection._hydrate_hits, [hit], contact_id=contact,
                                        session_id=session, index=index) == ([], [])


@pytest.mark.asyncio
async def test_final_fence_retries_on_mid_batch_retraction(sample, monkeypatch):
    projection, hit = sample
    ledger = projection.ledger
    curated.forget_sources(ledger, 'owner', source_ids=['seed'])
    index = {}
    first, resume = threading.Event(), threading.Event()
    original = vectors.hydrate
    outcomes = []

    def reading(*args, **kwargs):
        result = original(*args, **kwargs)
        outcomes.append(result is not None)
        if len(outcomes) == 1:
            first.set()
            assert resume.wait(5)
        return result

    monkeypatch.setattr(vectors, 'hydrate', reading)
    with turn_budget.turn(turn_budget.TurnBudget(wait_s=10)):
        task = asyncio.create_task(producers.read(curated.fenced_read, ledger,
            lambda: visible(projection, [hit, hit], index), empty=([], [])))
        try:
            assert await asyncio.to_thread(first.wait, 4)
            curated.forget_sources(ledger, 'owner', source_ids=['turn'])
        finally:
            resume.set()
        assert await task == ([], [])
    assert outcomes == [True, False, False, False]


@pytest.mark.asyncio
async def test_reopen_on_file_replacement(tmp_path):
    path, replacement = tmp_path / 'old.db', tmp_path / 'new.db'
    for number, p in enumerate((path, replacement)):
        with closing(sqlite3.connect(p)) as writer, writer:
            writer.execute('CREATE TABLE value AS SELECT ? AS n', (number,))
    ledger = SimpleNamespace(db_path=path, _read_connect=lambda: producers.connection(path))

    def read():
        with closing(vectors._HitBatch({})) as batch:
            for n in range(2):
                if n:
                    replacement.replace(path)
                with batch.reader(ledger) as conn:
                    assert not conn.in_transaction
                    assert conn.execute('SELECT n FROM value').fetchone()[0] == n

    with turn_budget.turn(turn_budget.TurnBudget(wait_s=5)):
        await producers.read(read)


def test_exact_bytes_lazy_first_match_independent_copies_and_bounds():
    digest = 'a' * 64
    first = {'role': 'user', '_source_message_hash': digest, 'content': ['x' * 2200]}
    second = dict(first, content=['updated'])
    source = {'turn_id': 'turn', 'session_id': 'room', 'messages_json': json.dumps([first, second, None])}
    index = {}
    row = vectors._first_message(source, digest, index)
    assert row == first
    row['content'].clear()
    assert vectors._first_message(source, digest, index) == first
    source['messages_json'] = json.dumps([second, first, None])
    assert vectors._first_message(source, digest, index) == second
    for n in range(35):
        assert vectors._first_message(dict(source, turn_id=str(n)), digest, index) == second
        assert len(index) <= 32
    for n in range(5):
        raw = json.dumps([first, 'x' * 800_000, n])
        assert vectors._first_message(dict(source, messages_json=raw), digest, index) == first
        assert sum(len(k[2]) for k in index) <= 2_000_000


def test_failed_digest_does_not_advance_scan_past_malformed_input():
    digest = 'c' * 64
    row = {'role': 'user', 'content': 'x' * 2200, '_source_message_hash': digest}
    source = {'turn_id': 'turn', 'session_id': 'room', 'messages_json': json.dumps([None, row])}
    index = {}
    for _ in range(2):
        with pytest.raises(AttributeError):
            vectors._first_message(source, digest, index)
        assert not index


@pytest.mark.asyncio
async def test_cancelled_search_index_never_crosses_workers(sample, runtime, monkeypatch):  # noqa: F811
    from dataclasses import asdict
    from unittest.mock import AsyncMock

    from colonymind.plasticity.learners.query_adapter import RecallRequest
    from test_recall_query_adapter_live import Pipeline, Store

    projection, hit = sample
    hit.id = hit.metadata['projection_id']
    projection.store, projection.pipeline = Store(), Pipeline()
    projection.store.search = AsyncMock(return_value=[hit])
    driver = runtime.loaded['recall-test'].driver
    driver.document_identity = asdict(Pipeline.index_identity.document_identity)
    rq = RecallRequest.create(runtime, owner=True, turn_id='read')
    start, resume, completed = threading.Event(), threading.Event(), threading.Event()
    original, indices = vectors._first_message, []

    def checked(source, digest, index):
        row = original(source, digest, index)
        indices.append(index)
        if len(indices) == 1:
            start.set()
            assert resume.wait(8)
            completed.set()
        return row

    def search():
        return projection.search('query', contact_id='owner', session_id='room', recall_request=rq)

    monkeypatch.setattr(vectors, '_first_message', checked)
    with turn_budget.turn(turn_budget.TurnBudget(wait_s=10)):
        first = asyncio.create_task(search())
        try:
            assert await asyncio.to_thread(start.wait, 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert all(key[0] == "vector" for key in rq.memo)
            assert not turn_budget.take_writes([])
            rows, _ = await search()
            assert len(rows) == 1 and len(turn_budget.take_writes([])) == 1
            assert len(indices) == 8 and indices[0] is not indices[1]
            assert all(index is indices[1] for index in indices[2:])
        finally:
            resume.set()
            assert await asyncio.to_thread(completed.wait, 5)
