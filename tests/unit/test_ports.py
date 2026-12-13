"""Unit tests for Ring 2 segregated Protocol ports (SOLID Interface Segregation)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime

import pytest

from shmemgraph.application.ports import (
    CheckpointCache,
    ConsolidationResult,
    CoreCache,
    CoreSnapshot,
    Embedder,
    EncryptedPayload,
    EnvelopeEncryptor,
    InvalidationBus,
    InvalidationEvent,
    LiveContextSink,
    RecordStore,
    SinglePassMemoryLLM,
    StmCheckpoint,
    SummaryStore,
    VaultBlobStore,
)
from shmemgraph.domain.models import (
    EpisodicSummary,
    MemoryOp,
    MemoryRecord,
    MemoryTier,
    OverrideOp,
)


class _DummyRecordStore:
    async def list_records(
        self,
        uid: str,
        *,
        tiers: Sequence[MemoryTier] | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        return []

    async def get_record(self, uid: str, record_id: str) -> MemoryRecord | None:
        return None

    async def upsert_record(self, record: MemoryRecord) -> None:
        return None

    async def commit_consolidation_batch(
        self,
        uid: str,
        ops: Sequence[MemoryOp],
        summary: EpisodicSummary | None = None,
    ) -> None:
        return None

    async def delete_user_records(self, uid: str) -> None:
        return None


class _DummySummaryStore:
    async def list_recent_summaries(self, uid: str, *, days: int = 7) -> list[EpisodicSummary]:
        return []

    async def save_summary(self, summary: EpisodicSummary) -> None:
        return None

    async def delete_user_summaries(self, uid: str) -> None:
        return None


class _DummyVaultBlobStore:
    async def get_vault_blob(self, uid: str) -> tuple[bytes, int] | None:
        return None

    async def put_vault_blob(self, uid: str, payload: bytes, version: int) -> None:
        return None

    async def read_archive_range(self, uid: str, *, offset: int, length: int) -> bytes:
        return b""

    async def append_archive(self, uid: str, chunk: bytes) -> tuple[int, int]:
        return (0, len(chunk))

    async def delete_user_blobs(self, uid: str) -> None:
        return None


class _DummyCoreCache:
    async def get_core(self, uid: str) -> CoreSnapshot | None:
        return None

    async def publish_core(self, uid: str, core_text: str, *, ttl_seconds: int = 86400) -> int:
        return 1

    async def delete_core(self, uid: str) -> None:
        return None


class _DummyCheckpointCache:
    async def save_stm_ckpt(
        self, checkpoint: StmCheckpoint, *, ttl_seconds: int = 900
    ) -> None:
        return None

    async def get_stm_ckpt(self, session_id: str) -> StmCheckpoint | None:
        return None

    async def delete_stm_ckpt(self, session_id: str) -> None:
        return None


class _DummyInvalidationBus:
    async def publish_invalidation(self, event: InvalidationEvent) -> None:
        return None

    async def subscribe_invalidations(self, uid: str) -> AsyncIterator[InvalidationEvent]:
        if False:  # pragma: no cover - structural conformance stub
            yield InvalidationEvent(
                uid=uid, ctx_version=1, op=OverrideOp.PATCH, record_id="r1"
            )


class _DummyEncryptor:
    async def get_or_create_user_dek(self, uid: str) -> bytearray:
        return bytearray(32)

    def encrypt_text(self, plaintext: str, *, dek: bytearray, aad: str) -> EncryptedPayload:
        return EncryptedPayload(ciphertext=plaintext.encode(), nonce=b"0" * 12)

    def decrypt_text(self, payload: EncryptedPayload, *, dek: bytearray, aad: str) -> str:
        return payload.ciphertext.decode()

    async def destroy_user_dek(self, uid: str) -> None:
        return None


class _DummyEmbedder:
    @property
    def dimensions(self) -> int:
        return 384

    def warmup(self) -> None:
        return None

    async def encode_int8(self, texts: Sequence[str]) -> list[bytes]:
        return [bytes(384) for _ in texts]


class _DummySinglePassLLM:
    async def extract_stm(
        self,
        *,
        uid: str,
        user_text: str,
        assistant_text: str,
        active_tags: Sequence[str],
        keyframe_jpeg: bytes | None = None,
    ) -> list[MemoryRecord]:
        return []

    async def consolidate_session(
        self,
        *,
        uid: str,
        session_id: str,
        transcript: str,
        stm_records: Sequence[MemoryRecord],
        candidate_ltm: Sequence[MemoryRecord],
        active_tags: Sequence[str],
    ) -> ConsolidationResult:
        return ConsolidationResult(ops=[], summary_bullets=[], topics=[])


class _DummyLiveSink:
    async def lock_system_instruction(self, system_instruction: str) -> None:
        return None

    async def inject_silent_context(self, content: str) -> None:
        return None


def test_all_segregated_ports_are_runtime_checkable() -> None:
    assert isinstance(_DummyRecordStore(), RecordStore)
    assert isinstance(_DummySummaryStore(), SummaryStore)
    assert isinstance(_DummyVaultBlobStore(), VaultBlobStore)
    assert isinstance(_DummyCoreCache(), CoreCache)
    assert isinstance(_DummyCheckpointCache(), CheckpointCache)
    assert isinstance(_DummyInvalidationBus(), InvalidationBus)
    assert isinstance(_DummyEncryptor(), EnvelopeEncryptor)
    assert isinstance(_DummyEmbedder(), Embedder)
    assert isinstance(_DummySinglePassLLM(), SinglePassMemoryLLM)
    assert isinstance(_DummyLiveSink(), LiveContextSink)


def test_ports_are_segregated_so_record_store_is_not_vault_store() -> None:
    assert not isinstance(_DummyRecordStore(), VaultBlobStore)
    assert not isinstance(_DummyCoreCache(), CheckpointCache)
    assert not isinstance(_DummyEmbedder(), SinglePassMemoryLLM)


def test_port_dtos_validate_payloads() -> None:
    now = datetime(2026, 12, 13, tzinfo=UTC)
    rec = MemoryRecord(
        record_id="r1",
        uid="u1",
        text="Metformin 250mg",
        topic="medication",
        tags=["medication"],
        created_at=now,
        updated_at=now,
        valid_from=now,
    )

    snap = CoreSnapshot(core_text="core", ctx_version=3)
    assert snap.ctx_version == 3

    ckpt = StmCheckpoint(
        session_id="s1",
        uid="u1",
        last_turns=["hello"],
        stm_records=[rec],
        injected_ids=["r1"],
        updated_at_ms=1765612800000,
    )
    assert ckpt.stm_records[0].record_id == "r1"

    evt = InvalidationEvent(
        uid="u1",
        ctx_version=4,
        op=OverrideOp.PATCH,
        record_id="r1",
        updated_record=rec,
    )
    assert evt.op == OverrideOp.PATCH

    enc = EncryptedPayload(ciphertext=b"abc", nonce=b"123456789012")
    assert enc.key_version == "v1"

    res = ConsolidationResult(ops=[], summary_bullets=["bullet 1"], topics=["health"])
    assert res.summary_bullets == ["bullet 1"]

    with pytest.raises(ValueError):
        CoreSnapshot(core_text="core", ctx_version=-1)
