"""Execute shared Liskov Substitution contract suites against Ring 3 Local adapters."""

from __future__ import annotations

from pathlib import Path

from shmemgraph.adapters.local import (
    HashEmbedder,
    InMemoryCheckpointCache,
    InMemoryCoreCache,
    InMemoryInvalidationBus,
    LocalAESEncryptor,
    LocalVaultBlobStore,
    SQLiteRecordStore,
    SQLiteSummaryStore,
)
from tests.contracts.cache_contract import (
    assert_checkpoint_cache_contract,
    assert_core_cache_contract,
    assert_invalidation_bus_contract,
)
from tests.contracts.security_contract import assert_encryptor_contract
from tests.contracts.store_contract import (
    assert_record_store_contract,
    assert_summary_store_contract,
    assert_vault_blob_store_contract,
)


async def test_sqlite_record_store_contract(tmp_path: Path) -> None:
    store = SQLiteRecordStore(tmp_path / "shmemgraph.db")
    try:
        await assert_record_store_contract(store)
    finally:
        store.close()


async def test_sqlite_summary_store_contract(tmp_path: Path) -> None:
    store = SQLiteSummaryStore(tmp_path / "shmemgraph.db")
    try:
        await assert_summary_store_contract(store)
    finally:
        store.close()


async def test_local_vault_blob_store_contract(tmp_path: Path) -> None:
    store = LocalVaultBlobStore(tmp_path / "blobs")
    await assert_vault_blob_store_contract(store)


async def test_in_memory_cache_and_bus_contracts() -> None:
    await assert_core_cache_contract(InMemoryCoreCache())
    await assert_checkpoint_cache_contract(InMemoryCheckpointCache())
    await assert_invalidation_bus_contract(InMemoryInvalidationBus())


async def test_local_aes_encryptor_contract() -> None:
    await assert_encryptor_contract(LocalAESEncryptor())


async def test_hash_embedder_is_marked_functional_only_and_deterministic() -> None:
    emb = HashEmbedder(dimensions=384)
    assert emb.FUNCTIONAL_ONLY is True
    emb.warmup()
    vecs = await emb.encode_int8(["Sulfamethoxazole allergy", "Sulfamethoxazole allergy"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    assert vecs[0] == vecs[1]
