"""Ring 2 CrudService: Chart 5 manual REST CRUD, tombstones, Core recompile & live sync."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from shmemgraph.application.indexing.hippocampal import HippocampalIndex
from shmemgraph.application.ports import (
    CoreCache,
    EnvelopeEncryptor,
    InvalidationBus,
    InvalidationEvent,
    RecordStore,
    SummaryStore,
    VaultBlobStore,
)
from shmemgraph.application.services.core_compiler import CoreCompiler
from shmemgraph.application.services.policy_enforcer import PolicyEnforcer
from shmemgraph.domain.models import (
    Durability,
    ExactKVValue,
    MemoryEngram,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    OverrideOp,
    PolicyTraits,
    Sensitivity,
)


def _to_engram(record: MemoryRecord) -> MemoryEngram:
    words = record.text.split()
    gist = " ".join(words[:15])
    return MemoryEngram(
        record_id=record.record_id,
        uid=record.uid,
        gist=gist,
        topic=record.topic,
        tags=list(record.tags),
        exact_kv=dict(record.exact_kv),
        policy=record.policy,
        source=record.source,
        salience=record.salience,
        recall_count=record.recall_count,
        valid_from=record.valid_from,
        invalid_at=record.invalid_at,
    )


class CrudService:
    """Authoritative Chart 5 memory CRUD service with O(1) crypto erasure & live push."""

    def __init__(
        self,
        *,
        record_store: RecordStore,
        summary_store: SummaryStore,
        core_cache: CoreCache,
        invalidation_bus: InvalidationBus,
        encryptor: EnvelopeEncryptor,
        policy_enforcer: PolicyEnforcer,
        core_compiler: CoreCompiler,
        vault_blob_store: VaultBlobStore | None = None,
    ) -> None:
        self._records = record_store
        self._summaries = summary_store
        self._core_cache = core_cache
        self._bus = invalidation_bus
        self._encryptor = encryptor
        self._enforcer = policy_enforcer
        self._compiler = core_compiler
        self._vault_blobs = vault_blob_store

    async def create_memory(
        self,
        *,
        uid: str,
        text: str,
        topic: str,
        tags: Sequence[str],
        exact_kv: Mapping[str, ExactKVValue] | None = None,
        sensitivity: Sensitivity = Sensitivity.NORMAL,
        durability: Durability = Durability.EVOLVING,
        safety_critical: bool = False,
        pinned: bool = False,
        record_id: str | None = None,
        hippocampal: HippocampalIndex | None = None,
        now: datetime | None = None,
    ) -> MemoryRecord:
        """Chart 5 POST: create a Rank-1 USER_MANUAL fact, recompile Core, and push live."""
        ts = now.astimezone(UTC) if now is not None else datetime.now(tz=UTC)
        rid = record_id or f"mem_{uuid.uuid4().hex[:12]}"
        tier = MemoryTier.LTM_CORE if (pinned or safety_critical) else MemoryTier.LTM_DEEP

        raw = MemoryRecord(
            record_id=rid,
            uid=uid,
            text=text,
            topic=topic,
            tags=list(tags),
            exact_kv=dict(exact_kv or {}),
            tier=tier,
            policy=PolicyTraits(
                sensitivity=sensitivity,
                durability=durability,
                safety_critical=safety_critical,
            ),
            source=MemorySource.USER_MANUAL,
            confidence=1.0,
            salience=1.0,
            pinned=pinned,
            created_at=ts,
            updated_at=ts,
            valid_from=ts,
        )
        enforced = self._enforcer.enforce(raw)
        await self._records.upsert_record(enforced)
        if hippocampal is not None:
            hippocampal.put(_to_engram(enforced))

        ctx_version = await self.recompile_and_publish_core(uid, now=ts)
        await self._bus.publish_invalidation(
            InvalidationEvent(
                uid=uid,
                ctx_version=ctx_version,
                op=OverrideOp.POST,
                record_id=enforced.record_id,
                updated_record=enforced,
            )
        )
        return enforced

    async def patch_memory(
        self,
        *,
        uid: str,
        record_id: str,
        text: str | None = None,
        topic: str | None = None,
        tags: Sequence[str] | None = None,
        exact_kv: Mapping[str, ExactKVValue] | None = None,
        sensitivity: Sensitivity | None = None,
        durability: Durability | None = None,
        safety_critical: bool | None = None,
        pinned: bool | None = None,
        hippocampal: HippocampalIndex | None = None,
        now: datetime | None = None,
    ) -> MemoryRecord:
        """Chart 5 PATCH: write an LSM-tree Override Engram without rewriting cold archives."""
        existing = await self._records.get_record(uid, record_id)
        if existing is None:
            raise KeyError(f"Memory record '{record_id}' not found for uid '{uid}'.")

        ts = now.astimezone(UTC) if now is not None else datetime.now(tz=UTC)
        new_id = f"mem_{uuid.uuid4().hex[:12]}"
        new_pinned = existing.pinned if pinned is None else pinned
        new_safety = (
            existing.policy.safety_critical if safety_critical is None else safety_critical
        )
        new_tier = (
            MemoryTier.LTM_CORE
            if (new_pinned or new_safety or existing.tier == MemoryTier.LTM_CORE)
            else existing.tier
        )

        candidate = MemoryRecord(
            record_id=new_id,
            uid=uid,
            text=existing.text if text is None else text,
            topic=existing.topic if topic is None else topic,
            tags=list(existing.tags) if tags is None else list(tags),
            exact_kv=dict(existing.exact_kv) if exact_kv is None else dict(exact_kv),
            tier=new_tier,
            policy=PolicyTraits(
                sensitivity=(
                    existing.policy.sensitivity if sensitivity is None else sensitivity
                ),
                durability=existing.policy.durability if durability is None else durability,
                safety_critical=new_safety,
            ),
            source=MemorySource.USER_MANUAL,
            confidence=1.0,
            salience=1.0,
            pinned=new_pinned,
            created_at=ts,
            updated_at=ts,
            valid_from=ts,
            supersedes=existing.record_id,
        )
        enforced = self._enforcer.enforce(candidate)
        superseded_old = existing.model_copy(
            update={"superseded_by": enforced.record_id, "updated_at": ts}
        )

        await self._records.upsert_record(superseded_old)
        await self._records.upsert_record(enforced)
        if hippocampal is not None:
            hippocampal.record_override(existing.record_id, _to_engram(enforced))

        ctx_version = await self.recompile_and_publish_core(uid, now=ts)
        await self._bus.publish_invalidation(
            InvalidationEvent(
                uid=uid,
                ctx_version=ctx_version,
                op=OverrideOp.PATCH,
                record_id=enforced.record_id,
                updated_record=enforced,
            )
        )
        return enforced

    async def delete_memory(
        self,
        *,
        uid: str,
        record_id: str,
        hippocampal: HippocampalIndex | None = None,
        now: datetime | None = None,
    ) -> None:
        """Chart 5 DELETE: insert LSM-tree tombstone, recompile Core, and push live."""
        existing = await self._records.get_record(uid, record_id)
        if existing is None:
            raise KeyError(f"Memory record '{record_id}' not found for uid '{uid}'.")

        ts = now.astimezone(UTC) if now is not None else datetime.now(tz=UTC)
        tombstoned = existing.model_copy(update={"invalid_at": ts, "updated_at": ts})
        await self._records.upsert_record(tombstoned)
        if hippocampal is not None:
            hippocampal.record_tombstone(record_id)

        ctx_version = await self.recompile_and_publish_core(uid, now=ts)
        await self._bus.publish_invalidation(
            InvalidationEvent(
                uid=uid,
                ctx_version=ctx_version,
                op=OverrideOp.DELETE,
                record_id=record_id,
                updated_record=None,
            )
        )

    async def forget_all(
        self,
        uid: str,
        *,
        hippocampal: HippocampalIndex | None = None,
    ) -> None:
        """Chart 5 Forget All: O(1) Cryptographic Erasure first, then purge caches & stores."""
        # 1. O(1) Cryptographic Erasure: destroy per-user DEK immediately (< 20 ms).
        await self._encryptor.destroy_user_dek(uid)
        # 2. Evict hot Core cache & in-memory vault.
        await self._core_cache.delete_core(uid)
        if hippocampal is not None:
            hippocampal.clear()
        # 3. Purge durable stores.
        await self._records.delete_user_records(uid)
        await self._summaries.delete_user_summaries(uid)
        if self._vault_blobs is not None:
            await self._vault_blobs.delete_user_blobs(uid)

    async def recompile_and_publish_core(
        self,
        uid: str,
        *,
        now: datetime | None = None,
    ) -> int:
        """Recompile bounded LTM Core from active Core records + 7d summaries & publish."""
        core_records = await self._records.list_records(
            uid, tiers=[MemoryTier.LTM_CORE], active_only=True
        )
        recent_summaries = await self._summaries.list_recent_summaries(uid, days=7)
        core_text = self._compiler.compile_core(core_records, recent_summaries, now=now)
        return await self._core_cache.publish_core(uid, core_text)
