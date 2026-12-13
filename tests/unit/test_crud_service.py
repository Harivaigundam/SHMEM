"""Unit tests for Ring 2 CrudService (Chart 5 POST/PATCH/DELETE/Forget All + Live Sync)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime

import pytest

from shmemgraph.application.config import MemoryConfig
from shmemgraph.application.indexing import HippocampalIndex
from shmemgraph.application.ports import (
    CoreSnapshot,
    EncryptedPayload,
    InvalidationEvent,
)
from shmemgraph.application.services import CoreCompiler, CrudService, PolicyEnforcer
from shmemgraph.domain.models import (
    Durability,
    EpisodicSummary,
    MemoryOp,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    OverrideOp,
    Sensitivity,
)


class _FakeRecordStore:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], MemoryRecord] = {}
        self.deleted_users: list[str] = []

    async def list_records(
        self,
        uid: str,
        *,
        tiers: Sequence[MemoryTier] | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        out: list[MemoryRecord] = []
        for (rec_uid, _), rec in self.records.items():
            if rec_uid != uid:
                continue
            if tiers is not None and rec.tier not in tiers:
                continue
            if active_only and not rec.is_active():
                continue
            out.append(rec)
        return out

    async def get_record(self, uid: str, record_id: str) -> MemoryRecord | None:
        return self.records.get((uid, record_id))

    async def upsert_record(self, record: MemoryRecord) -> None:
        self.records[(record.uid, record.record_id)] = record

    async def commit_consolidation_batch(
        self,
        uid: str,
        ops: Sequence[MemoryOp],
        summary: EpisodicSummary | None = None,
    ) -> None:
        return None

    async def delete_user_records(self, uid: str) -> None:
        self.deleted_users.append(uid)
        for key in [k for k in self.records if k[0] == uid]:
            del self.records[key]


class _FakeSummaryStore:
    def __init__(self) -> None:
        self.summaries: list[EpisodicSummary] = []
        self.deleted_users: list[str] = []

    async def list_recent_summaries(self, uid: str, *, days: int = 7) -> list[EpisodicSummary]:
        return [s for s in self.summaries if s.uid == uid]

    async def save_summary(self, summary: EpisodicSummary) -> None:
        self.summaries.append(summary)

    async def delete_user_summaries(self, uid: str) -> None:
        self.deleted_users.append(uid)
        self.summaries = [s for s in self.summaries if s.uid != uid]


class _FakeCoreCache:
    def __init__(self) -> None:
        self.core: dict[str, CoreSnapshot] = {}
        self.versions: dict[str, int] = {}

    async def get_core(self, uid: str) -> CoreSnapshot | None:
        return self.core.get(uid)

    async def publish_core(
        self, uid: str, core_text: str, *, ttl_seconds: int = 86400
    ) -> int:
        v = self.versions.get(uid, 0) + 1
        self.versions[uid] = v
        self.core[uid] = CoreSnapshot(core_text=core_text, ctx_version=v)
        return v

    async def delete_core(self, uid: str) -> None:
        self.core.pop(uid, None)


class _FakeInvalidationBus:
    def __init__(self) -> None:
        self.events: list[InvalidationEvent] = []

    async def publish_invalidation(self, event: InvalidationEvent) -> None:
        self.events.append(event)

    async def subscribe_invalidations(self, uid: str) -> AsyncIterator[InvalidationEvent]:
        for evt in self.events:
            if evt.uid == uid:
                yield evt


class _FakeEncryptor:
    def __init__(self) -> None:
        self.destroyed_users: list[str] = []
        self.call_order: list[str] = []

    async def get_or_create_user_dek(self, uid: str) -> bytearray:
        return bytearray(b"k" * 32)

    def encrypt_text(self, plaintext: str, *, dek: bytearray, aad: str) -> EncryptedPayload:
        return EncryptedPayload(ciphertext=plaintext.encode(), nonce=b"n" * 12)

    def decrypt_text(self, payload: EncryptedPayload, *, dek: bytearray, aad: str) -> str:
        return payload.ciphertext.decode()

    async def destroy_user_dek(self, uid: str) -> None:
        self.destroyed_users.append(uid)
        self.call_order.append("destroy_dek")


class _FakeVaultBlobStore:
    def __init__(self) -> None:
        self.deleted_users: list[str] = []

    async def get_vault_blob(self, uid: str) -> tuple[bytes, int] | None:
        return None

    async def put_vault_blob(self, uid: str, payload: bytes, version: int) -> None:
        return None

    async def read_archive_range(self, uid: str, *, offset: int, length: int) -> bytes:
        return b""

    async def append_archive(self, uid: str, chunk: bytes) -> tuple[int, int]:
        return (0, len(chunk))

    async def delete_user_blobs(self, uid: str) -> None:
        self.deleted_users.append(uid)


def _build_crud() -> tuple[
    CrudService,
    _FakeRecordStore,
    _FakeSummaryStore,
    _FakeCoreCache,
    _FakeInvalidationBus,
    _FakeEncryptor,
    _FakeVaultBlobStore,
    HippocampalIndex,
]:
    cfg = MemoryConfig()
    store = _FakeRecordStore()
    summaries = _FakeSummaryStore()
    cache = _FakeCoreCache()
    bus = _FakeInvalidationBus()
    encryptor = _FakeEncryptor()
    blobs = _FakeVaultBlobStore()
    vault = HippocampalIndex()
    svc = CrudService(
        record_store=store,
        summary_store=summaries,
        core_cache=cache,
        invalidation_bus=bus,
        encryptor=encryptor,
        policy_enforcer=PolicyEnforcer(cfg.policy_guardrails),
        core_compiler=CoreCompiler(cfg.core_budget),
        vault_blob_store=blobs,
    )
    return svc, store, summaries, cache, bus, encryptor, blobs, vault


async def test_crud_post_patch_and_delete_recompile_core_and_broadcast_invalidation() -> None:
    svc, store, _, cache, bus, _, _, vault = _build_crud()
    now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

    # 1. POST: user manually adds medication
    created = await svc.create_memory(
        uid="u1",
        text="Metformin 500mg morning",
        topic="medication",
        tags=["medication"],
        exact_kv={"drug": "Metformin", "dose_mg": 500},
        sensitivity=Sensitivity.NORMAL,  # PolicyEnforcer must upgrade to HIGH!
        durability=Durability.PERMANENT,
        pinned=True,
        hippocampal=vault,
        now=now,
    )
    assert created.source == MemorySource.USER_MANUAL
    assert created.confidence == 1.0
    assert created.salience == 1.0
    assert created.policy.sensitivity == Sensitivity.HIGH
    assert created.tier == MemoryTier.LTM_CORE
    assert cache.core["u1"].ctx_version == 1
    assert "Metformin 500mg morning" in cache.core["u1"].core_text
    assert bus.events[-1].op == OverrideOp.POST
    assert bus.events[-1].record_id == created.record_id

    # 2. PATCH: user changes dosage -> creates override record & supersedes old
    patched = await svc.patch_memory(
        uid="u1",
        record_id=created.record_id,
        text="Metformin 250mg nightly",
        exact_kv={"drug": "Metformin", "dose_mg": 250},
        hippocampal=vault,
        now=now,
    )
    assert patched.supersedes == created.record_id
    assert patched.source == MemorySource.USER_MANUAL
    old_in_store = await store.get_record("u1", created.record_id)
    assert old_in_store is not None
    assert old_in_store.superseded_by == patched.record_id
    assert cache.core["u1"].ctx_version == 2
    assert "Metformin 250mg nightly" in cache.core["u1"].core_text
    assert "Metformin 500mg morning" not in cache.core["u1"].core_text
    assert bus.events[-1].op == OverrideOp.PATCH
    assert bus.events[-1].updated_record == patched
    assert [e.record_id for e in vault.intersect(tags=["medication"])] == [patched.record_id]

    # 3. DELETE: user deletes patched record -> tombstoned & removed from Core
    await svc.delete_memory(uid="u1", record_id=patched.record_id, hippocampal=vault, now=now)
    deleted_in_store = await store.get_record("u1", patched.record_id)
    assert deleted_in_store is not None
    assert deleted_in_store.invalid_at is not None
    assert cache.core["u1"].ctx_version == 3
    assert "Metformin 250mg nightly" not in cache.core["u1"].core_text
    assert bus.events[-1].op == OverrideOp.DELETE
    assert vault.intersect(tags=["medication"]) == []


async def test_crud_patch_and_delete_raise_on_missing_record() -> None:
    svc, *_ = _build_crud()
    with pytest.raises(KeyError, match="missing_id"):
        await svc.patch_memory(uid="u1", record_id="missing_id", text="new text")
    with pytest.raises(KeyError, match="missing_id"):
        await svc.delete_memory(uid="u1", record_id="missing_id")


async def test_crud_forget_all_performs_o1_crypto_erasure_and_purges_all_stores() -> None:
    svc, store, summaries, cache, _, encryptor, blobs, vault = _build_crud()
    await svc.create_memory(
        uid="u1",
        text="Allergic to Sulfa",
        topic="allergy",
        tags=["allergy"],
        safety_critical=True,
        hippocampal=vault,
    )
    await svc.forget_all("u1", hippocampal=vault)

    assert encryptor.destroyed_users == ["u1"]
    assert "u1" not in cache.core
    assert store.deleted_users == ["u1"]
    assert summaries.deleted_users == ["u1"]
    assert blobs.deleted_users == ["u1"]
    assert vault.intersect(tags=["allergy"]) == []
