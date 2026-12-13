"""Unit tests for SleepConsolidator, all 6 flow graphs, ShmemGraphEngine & SessionRuntime."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime

import pytest

from shmemgraph import MemoryConfig, SessionRuntime, ShmemGraphBuilder, ShmemGraphEngine
from shmemgraph.application.ports import (
    ConsolidationResult,
    CoreSnapshot,
    EncryptedPayload,
    InvalidationEvent,
    StmCheckpoint,
)
from shmemgraph.domain.models import (
    Durability,
    EpisodicSummary,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    OverrideOp,
    PolicyTraits,
    Sensitivity,
    TurnEvent,
)


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _rec(
    record_id: str,
    text: str,
    *,
    uid: str = "u1",
    topic: str = "medication",
    tags: list[str] | None = None,
    tier: MemoryTier = MemoryTier.LTM_CORE,
    source: MemorySource = MemorySource.USER_CONFIRMED,
    sensitivity: Sensitivity = Sensitivity.NORMAL,
    safety_critical: bool = False,
    pinned: bool = False,
) -> MemoryRecord:
    ts = _utc(2026, 12, 13)
    return MemoryRecord(
        record_id=record_id,
        uid=uid,
        text=text,
        topic=topic,
        tags=tags if tags is not None else [topic],
        tier=tier,
        policy=PolicyTraits(
            sensitivity=sensitivity,
            durability=Durability.PERMANENT if safety_critical else Durability.EVOLVING,
            safety_critical=safety_critical,
        ),
        source=source,
        pinned=pinned,
        confidence=0.95,
        salience=1.0 if safety_critical else 0.7,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
    )


class _MemRecordStore:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], MemoryRecord] = {}
        self.committed_batches: list[tuple[str, list[MemoryOp], EpisodicSummary | None]] = []

    async def list_records(
        self,
        uid: str,
        *,
        tiers: Sequence[MemoryTier] | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        out: list[MemoryRecord] = []
        for (ruid, _), r in self.records.items():
            if ruid != uid:
                continue
            if tiers is not None and r.tier not in tiers:
                continue
            if active_only and not r.is_active():
                continue
            out.append(r)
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
        self.committed_batches.append((uid, list(ops), summary))
        for op in ops:
            if op.op == MemoryOpType.ADD and op.record is not None:
                self.records[(uid, op.record.record_id)] = op.record
            elif op.op == MemoryOpType.UPDATE and op.record is not None and op.target_record_id:
                old = self.records.get((uid, op.target_record_id))
                if old is not None:
                    self.records[(uid, op.target_record_id)] = old.model_copy(
                        update={"superseded_by": op.record.record_id}
                    )
                self.records[(uid, op.record.record_id)] = op.record
            elif op.op == MemoryOpType.INVALIDATE and op.target_record_id:
                old = self.records.get((uid, op.target_record_id))
                if old is not None:
                    self.records[(uid, op.target_record_id)] = old.model_copy(
                        update={"invalid_at": datetime.now(tz=UTC)}
                    )

    async def delete_user_records(self, uid: str) -> None:
        for k in [k for k in self.records if k[0] == uid]:
            del self.records[k]


class _MemSummaryStore:
    def __init__(self) -> None:
        self.items: list[EpisodicSummary] = []

    async def list_recent_summaries(self, uid: str, *, days: int = 7) -> list[EpisodicSummary]:
        return [s for s in self.items if s.uid == uid]

    async def save_summary(self, summary: EpisodicSummary) -> None:
        self.items.append(summary)

    async def delete_user_summaries(self, uid: str) -> None:
        self.items = [s for s in self.items if s.uid != uid]


class _MemCoreCache:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.core: dict[str, CoreSnapshot] = {}
        self.versions: dict[str, int] = {}

    async def get_core(self, uid: str) -> CoreSnapshot | None:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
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


class _MemCheckpointCache:
    def __init__(self) -> None:
        self.ckpts: dict[str, StmCheckpoint] = {}

    async def save_stm_ckpt(
        self, checkpoint: StmCheckpoint, *, ttl_seconds: int = 900
    ) -> None:
        self.ckpts[checkpoint.session_id] = checkpoint

    async def get_stm_ckpt(self, session_id: str) -> StmCheckpoint | None:
        return self.ckpts.get(session_id)

    async def delete_stm_ckpt(self, session_id: str) -> None:
        self.ckpts.pop(session_id, None)


class _MemInvalidationBus:
    def __init__(self) -> None:
        self.events: list[InvalidationEvent] = []
        self._queues: dict[str, list[asyncio.Queue[InvalidationEvent]]] = {}

    async def publish_invalidation(self, event: InvalidationEvent) -> None:
        self.events.append(event)
        for q in self._queues.get(event.uid, []):
            q.put_nowait(event)

    async def subscribe_invalidations(self, uid: str) -> AsyncIterator[InvalidationEvent]:
        q: asyncio.Queue[InvalidationEvent] = asyncio.Queue()
        self._queues.setdefault(uid, []).append(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._queues[uid].remove(q)


class _MemEncryptor:
    def __init__(self) -> None:
        self.issued_deks: list[bytearray] = []
        self.encrypted_aads: list[str] = []
        self.destroyed: list[str] = []

    async def get_or_create_user_dek(self, uid: str) -> bytearray:
        dek = bytearray(b"SECRET_USER_DEK_32_BYTES_LONG!!!")
        self.issued_deks.append(dek)
        return dek

    def encrypt_text(self, plaintext: str, *, dek: bytearray, aad: str) -> EncryptedPayload:
        self.encrypted_aads.append(aad)
        return EncryptedPayload(ciphertext=plaintext.encode("utf-8"), nonce=b"n" * 12)

    def decrypt_text(self, payload: EncryptedPayload, *, dek: bytearray, aad: str) -> str:
        return payload.ciphertext.decode("utf-8")

    async def destroy_user_dek(self, uid: str) -> None:
        self.destroyed.append(uid)


class _MemEmbedder:
    def __init__(self) -> None:
        self.embedded_texts: list[str] = []

    @property
    def dimensions(self) -> int:
        return 8

    def warmup(self) -> None:
        return None

    async def encode_int8(self, texts: Sequence[str]) -> list[bytes]:
        self.embedded_texts.extend(texts)
        return [bytes([127] + [0] * 7) for _ in texts]


class _MemLLM:
    def __init__(self, result: ConsolidationResult | None = None) -> None:
        self.result = result or ConsolidationResult()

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
        return self.result


class _MemSink:
    def __init__(self) -> None:
        self.locked_instruction: str | None = None
        self.injections: list[str] = []

    async def lock_system_instruction(self, system_instruction: str) -> None:
        self.locked_instruction = system_instruction

    async def inject_silent_context(self, content: str) -> None:
        self.injections.append(content)


def _build_engine(
    *,
    core_cache: _MemCoreCache | None = None,
    llm_result: ConsolidationResult | None = None,
) -> tuple[
    ShmemGraphEngine,
    _MemRecordStore,
    _MemSummaryStore,
    _MemCoreCache,
    _MemCheckpointCache,
    _MemInvalidationBus,
    _MemEncryptor,
    _MemEmbedder,
]:
    cfg = MemoryConfig.from_dict(
        {"multimodal": {"redis_circuit_breaker_ms": 40}}
    )
    records = _MemRecordStore()
    summaries = _MemSummaryStore()
    cache = core_cache or _MemCoreCache()
    ckpts = _MemCheckpointCache()
    bus = _MemInvalidationBus()
    encryptor = _MemEncryptor()
    embedder = _MemEmbedder()
    llm = _MemLLM(result=llm_result)

    engine = (
        ShmemGraphBuilder(cfg)
        .with_record_store(records)
        .with_summary_store(summaries)
        .with_core_cache(cache)
        .with_checkpoint_cache(ckpts)
        .with_invalidation_bus(bus)
        .with_encryptor(encryptor)
        .with_embedder(embedder)
        .with_llm(llm)
        .build()
    )
    return engine, records, summaries, cache, ckpts, bus, encryptor, embedder


async def test_session_runtime_hydrates_core_and_guarantees_dek_zero_fill_and_ram_wipe() -> None:
    engine, records, _, _, ckpts, _, encryptor, _ = _build_engine()
    await records.upsert_record(
        _rec(
            "a1",
            "Severe allergy to Sulfamethoxazole",
            topic="allergy",
            tags=["allergy"],
            tier=MemoryTier.LTM_CORE,
            sensitivity=Sensitivity.HIGH,
            safety_critical=True,
            pinned=True,
        )
    )
    await records.upsert_record(
        _rec(
            "d1",
            "Morning walk in Cubbon Park",
            topic="routine",
            tags=["routine"],
            tier=MemoryTier.LTM_DEEP,
            sensitivity=Sensitivity.NORMAL,
        )
    )
    # Seed reconnect checkpoint to verify Graph 1b restores STM + injected_ids
    stm_rec = _rec("stm_prev", "Ate idli for breakfast", topic="diet", tier=MemoryTier.STM_LIVE)
    await ckpts.save_stm_ckpt(
        StmCheckpoint(
            session_id="sess_1",
            uid="u1",
            last_turns=["I ate idli"],
            stm_records=[stm_rec],
            injected_ids=["already_sent"],
            updated_at_ms=1000,
        )
    )

    sink = _MemSink()
    runtime_ref: SessionRuntime | None = None

    with pytest.raises(RuntimeError, match="simulated crash"):
        async with engine.open_session(
            uid="u1",
            session_id="sess_1",
            live_sink=sink,
            is_reconnect=True,
        ) as session:
            runtime_ref = session
            # Graph 1a locked immutable system_instruction BEFORE first audio
            assert sink.locked_instruction is not None
            assert "Sulfamethoxazole" in sink.locked_instruction
            assert session.hydrate_core_trace is not None
            assert "compile_core" in [n.name for n in session.hydrate_core_trace.nodes]

            # Wait for background Graph 1b (hydrate_deep) to complete
            await session.wait_deep_hydrated()
            assert session.index.size == 2  # d1 + restored stm_prev
            assert "already_sent" in session.shadow_brain.injected_ids

            session.push_keyframe(timestamp_ms=2000, jpeg_bytes=b"JPEG_BYTES")
            session.push_turn(
                TurnEvent(
                    session_id="sess_1",
                    uid="u1",
                    turn_id=1,
                    partial_text="morning walk",
                    timestamp_ms=2100,
                )
            )
            raise RuntimeError("simulated crash")

    # Even after exception inside `async with`, DEK MUST be zero-filled & RAM empty!
    assert runtime_ref is not None
    assert runtime_ref.index.size == 0
    assert len(runtime_ref.ring_buffer) == 0
    assert len(encryptor.issued_deks) == 1
    assert all(b == 0 for b in encryptor.issued_deks[0])


async def test_hydrate_core_circuit_breaker_falls_back_to_record_store_on_slow_redis() -> None:
    slow_cache = _MemCoreCache(delay_s=0.15)  # exceeds 40 ms circuit breaker
    engine, records, _, _, _, _, _, _ = _build_engine(core_cache=slow_cache)
    await records.upsert_record(
        _rec("c1", "Pinned profile note", topic="profile", tier=MemoryTier.LTM_CORE, pinned=True)
    )
    sink = _MemSink()
    async with engine.open_session(uid="u1", session_id="s_cb", live_sink=sink) as session:
        assert sink.locked_instruction is not None
        assert "Pinned profile note" in sink.locked_instruction
        assert session.hydrate_core_trace is not None
        assert "load_core_records" in [n.name for n in session.hydrate_core_trace.nodes]


async def test_consolidator_protects_rank1_manual_selectively_embeds_and_encrypts() -> None:
    manual_rec = _rec(
        "manual_1",
        "Metformin 250mg nightly (edited by user)",
        topic="medication",
        tags=["medication"],
        tier=MemoryTier.LTM_CORE,
        source=MemorySource.USER_MANUAL,
        sensitivity=Sensitivity.HIGH,
        pinned=True,
    )
    new_normal = _rec(
        "new_travel",
        "Booked Mysore weekend train",
        topic="travel",
        tags=["travel"],
        tier=MemoryTier.LTM_DEEP,
        sensitivity=Sensitivity.NORMAL,
    )
    new_high = _rec(
        "new_allergy",
        "Allergic to Peanuts",
        topic="allergy",
        tags=["allergy"],
        tier=MemoryTier.LTM_DEEP,
        sensitivity=Sensitivity.NORMAL,  # PolicyEnforcer must upgrade to HIGH & block embedding!
        safety_critical=True,
    )

    llm_result = ConsolidationResult(
        ops=[
            # Attempt to overwrite Rank 1 manual record -> MUST BE BLOCKED!
            MemoryOp(op=MemoryOpType.INVALIDATE, target_record_id="manual_1", reason="llm guess"),
            MemoryOp(op=MemoryOpType.ADD, record=new_normal),
            MemoryOp(op=MemoryOpType.ADD, record=new_high),
        ],
        summary_bullets=["Discussed Mysore train and peanut allergy"],
        topics=["travel", "allergy"],
    )
    engine, records, summaries, cache, _, _, encryptor, embedder = _build_engine(
        llm_result=llm_result
    )
    await records.upsert_record(manual_rec)

    execution = await engine.consolidate_session(
        uid="u1",
        session_id="s_cons",
        transcript="User discussed Mysore train and peanut allergy.",
        stm_records=[],
    )

    assert execution.trace.timed_out is False
    # Rank 1 manual record stayed active and untouched!
    still_manual = await records.get_record("u1", "manual_1")
    assert still_manual is not None and still_manual.is_active()
    # Selective embedding: ONLY new_normal was embedded; new_high was NEVER embedded!
    assert embedder.embedded_texts == ["Booked Mysore weekend train"]
    # High-sensitivity fact + EpisodicSummary were envelope-encrypted with user-scoped AAD!
    assert "fact:u1" in encryptor.encrypted_aads
    assert "summary:u1" in encryptor.encrypted_aads
    # Summary saved & Core recompiled with both manual med + verified peanut allergy!
    assert len(summaries.items) == 1
    assert "u1" in cache.core
    assert "Allergic to Peanuts" in cache.core["u1"].core_text


async def test_engine_mutate_graph_pushes_live_override_to_active_session() -> None:
    engine, _, _, _, _, _, _, _ = _build_engine()
    sink = _MemSink()

    async with engine.open_session(uid="u1", session_id="s_live", live_sink=sink) as session:
        await session.wait_deep_hydrated()
        created_exec = await engine.mutate_memory(
            uid="u1",
            op=OverrideOp.POST,
            text="Metformin 250mg nightly",
            topic="medication",
            tags=["medication"],
            pinned=True,
        )
        assert created_exec.state.result_record is not None
        # Give live Pub/Sub listener task a tick to absorb the event
        await asyncio.sleep(0.02)
        assert any("[MEM_OVERRIDE authority=user op=POST" in msg for msg in sink.injections)

        # Forget All via mutate graph
        forget_exec = await engine.forget_all("u1")
        assert "destroy_dek_and_purge" in [n.name for n in forget_exec.trace.nodes]
