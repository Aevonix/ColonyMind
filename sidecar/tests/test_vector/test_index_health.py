"""Routine health verifies managed identity and bounded physical index reads."""
import asyncio
from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import pytest

from colonymind.turns import TurnIdempotencyLedger
from colonymind.vector.collections import Collection
from colonymind.vector.indexes import EmbeddingIdentity, IndexCatalog, IncompatibleIndex
from colonymind.vector.store import VectorStore


async def managed(tmp_path):
    identity = EmbeddingIdentity("model-a", "served-a", "revision-a", 2)
    catalog = IndexCatalog(TurnIdempotencyLedger(tmp_path / "sources.db"))
    store = VectorStore(str(tmp_path / "vectors"), identity=identity, catalog=catalog)
    await store.connect(2)
    await store.ensure_collections(2)
    return store, identity


@pytest.mark.asyncio
async def test_health_reads_ids_only_and_bounds_each_collection(tmp_path, monkeypatch):
    store, identity = await managed(tmp_path)
    for index in range(3):
        await store.add(Collection.MEMORIES, str(index), "Source text", [1.0, 0.0],
                        {"model_id": "legacy annotation is not generation provenance"})
    table = await store._table(Collection.MEMORIES)
    query_type = type(table.query())
    original = query_type.to_arrow
    observations = []

    async def inspect(query, *args, **kwargs):
        rows = await original(query, *args, **kwargs)
        observations.append((rows.column_names, rows.num_rows))
        return rows

    monkeypatch.setattr(query_type, "to_arrow", inspect)
    await store.check_index_health(identity)
    assert len(observations) == len(Collection)
    assert all(columns == ["id"] and count <= 1 for columns, count in observations)
    await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"requested_model": "model-b"}, {"served_model": "served-b"},
    {"declared_revision": "revision-b"}, {"dimensions": 3},
    {"query_format": "another-query-format"},
])
async def test_health_rejects_pipeline_and_catalog_identity_mismatches(tmp_path, change):
    store, identity = await managed(tmp_path)
    different = replace(identity, **change)
    with pytest.raises(IncompatibleIndex):
        await store.check_index_health(different)
    # A matching pointer fingerprint must not conceal inconsistent stored identity.
    with store.catalog.ledger._connect() as conn:
        conn.execute("UPDATE vector_generations SET identity_json=?", (json.dumps(asdict(different)),))
    with pytest.raises(IncompatibleIndex):
        await store.check_index_health(identity)
    await store.close()


@pytest.mark.asyncio
async def test_health_rejects_legacy_and_nonready_generation(tmp_path):
    legacy = VectorStore(str(tmp_path / "legacy"))
    await legacy.connect(2)
    with pytest.raises(IncompatibleIndex):
        await legacy.check_index_health(EmbeddingIdentity("m", "m", "r", 2))
    store, identity = await managed(tmp_path)
    with store.catalog.ledger._connect() as conn:
        conn.execute("UPDATE vector_generations SET status='building'")
    with pytest.raises(IncompatibleIndex):
        await store.check_index_health(identity)
    await store.close()
    await legacy.close()


@pytest.mark.asyncio
async def test_health_checks_actual_vector_width(tmp_path):
    store, identity = await managed(tmp_path)
    db = await store._generation_db(store.catalog.active())
    from colonymind.vector.store import _base_schema
    await db.create_table(Collection.MEMORIES.value, schema=_base_schema(3), mode="overwrite")
    with pytest.raises(IncompatibleIndex, match="width"):
        await store.check_index_health(identity)
    await store.close()


@pytest.mark.asyncio
async def test_health_accepts_empty_tables_but_rejects_missing_index(tmp_path):
    store, identity = await managed(tmp_path)
    db = await store._generation_db(store.catalog.active())
    # Empty indexes are valid; missing optional collections are not a read error.
    for collection in Collection:
        if collection != Collection.MEMORIES:
            await db.drop_table(collection.value)
    await store.check_index_health(identity)
    await db.drop_table(Collection.MEMORIES.value)
    with pytest.raises(IncompatibleIndex, match="no readable collections"):
        await store.check_index_health(identity)
    await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["catalog", "read", "timeout"])
async def test_index_failure_degrades_host_health(tmp_path, monkeypatch, failure):
    from colonymind.api.routers import host
    from colonymind import vector

    store, identity = await managed(tmp_path)

    class Embedder:
        index_identity = identity
        _provider = SimpleNamespace(_config=SimpleNamespace(model_id=identity.requested_model))

        async def health_check(self):
            return {"status": "ok"}

    monkeypatch.setenv("COLONYMIND_STATE_DIR", str(tmp_path / "host"))
    monkeypatch.setattr(host, "_embedder", Embedder())
    monkeypatch.setattr(host, "_telemetry", None)
    monkeypatch.setattr(host, "_commitment_store", None)
    monkeypatch.setattr(vector, "_store", store)
    assert (await host.health()).status == "ok"

    if failure == "catalog":
        def unavailable(*args):
            raise OSError("catalog unavailable")
        monkeypatch.setattr(store.catalog, "read_generation", unavailable)
    else:
        table = await store._table(Collection.MEMORIES)

        async def unreadable(*args, **kwargs):
            if failure == "timeout":
                await asyncio.Event().wait()
            raise OSError("index unavailable")

        monkeypatch.setattr(type(table.query()), "to_list", unreadable)
        monkeypatch.setattr(host, "_INDEX_HEALTH_TIMEOUT_SECONDS", 0.02)
    result = await host.health()
    assert result.status == "degraded"
    assert "index-check failed" in result.notes["embed"]
    if failure == "timeout":
        assert "TimeoutError" in result.notes["embed"]
    await store.close()


@pytest.mark.asyncio
async def test_search_projects_non_vector_columns_via_arrow_and_keeps_pandas_fallback(tmp_path, monkeypatch):
    import pandas as pd

    store, identity = await managed(tmp_path)
    await store.add(Collection.MEMORIES, "m-1", "alpha note", [1.0, 0.0],
                    {"model_id": "m", "category": "ops"})
    table = await store._table(Collection.MEMORIES)
    query_type = type(table.vector_search([1.0, 0.0]))
    seen_columns = []
    orig_to_arrow = query_type.to_arrow

    async def inspect_arrow(query, *args, **kwargs):
        tbl = await orig_to_arrow(query, *args, **kwargs)
        seen_columns.append(list(tbl.column_names))
        return tbl

    monkeypatch.setattr(query_type, "to_arrow", inspect_arrow)
    hits = await store.search(Collection.MEMORIES, [1.0, 0.0], limit=5,
                              filter="json_extract(metadata, '$.category') LIKE '%ops%'")
    assert [h.id for h in hits] == ["m-1"]
    assert seen_columns and "vector" not in seen_columns[0]
    assert set(seen_columns[0]) == {"id", "text", "metadata", "_distance"}

    # Test-mock fallback when .select and .to_arrow are not present on the query object.
    class MockQuery:
        def distance_type(self, _): return self
        def limit(self, _): return self
        def where(self, _): return self
        async def to_pandas(self):
            return pd.DataFrame([{"id": "mock-1", "text": "beta", "metadata": "{}", "_distance": 0.1}])

    class MockTable:
        def vector_search(self, _): return MockQuery()

    async def mock_table(*args, **kwargs):
        return MockTable()

    monkeypatch.setattr(store, "_table", mock_table)
    monkeypatch.setattr(store, "catalog", None)
    mock_hits = await store.search(Collection.MEMORIES, [1.0, 0.0], limit=5)
    assert [h.id for h in mock_hits] == ["mock-1"] and mock_hits[0].score == pytest.approx(0.9)
    await store.close()
