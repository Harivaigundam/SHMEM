"""Unit tests for Ring 2 ShadowBrain (recall deadline, deictic fusion, checkpoints, overrides)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from datetime import UTC, datetime

from shmemgraph.application.config import MemoryConfig
from shmemgraph.application.indexing import InRAMMicroIndex, KeyframeRingBuffer
from shmemgraph.application.ports import (
    ConsolidationResult,
    InvalidationEvent,
    StmCheckpoint,
)
from shmemgraph.application.services.policy_enforcer import PolicyEnforcer
from shmemgraph.application.services.shadow_brain import DeicticFusionRouter, ShadowBrain
from shmemgraph.domain.models import (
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
    topic: str = "allergy",
    tags: list[str] | None = None,
    tier: MemoryTier = MemoryTier.LTM_DEEP,
    source: MemorySource = MemorySource.USER_CONFIRMED,
    safety_critical: bool = False,
    confidence: float = 0.92,
) -> MemoryRecord:
    ts = _utc(2026, 12, 13)
    return MemoryRecord(
        record_id=record_id,
        uid="u1",
        text=text,
        topic=topic,
        tags=tags if tags is not None else [topic],
        tier=tier,
        policy=PolicyTraits(
            sensitivity=Sensitivity.HIGH if safety_critical else Sensitivity.NORMAL,
            safety_critical=safety_critical,
        ),
        source=source,
        confidence=confidence,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
    )


class _StubEmbedder:
    def __init__(self, delay_s: float = 0.0, dim: int = 8) -> None:
        self._delay_s = delay_s
        self._dim = dim

    @property
    def dimensions(self) -> int:
        return self._dim

    def warmup(self) -> None:
        return None

    async def encode_int8(self, texts: Sequence[str]) -> list[bytes]:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        vec = bytes([127] + [0] * (self._dim - 1))
        return [vec for _ in texts]


class _StubLLM:
    def __init__(self, to_return: list[MemoryRecord] | None = None) -> None:
        self.to_return = to_return or []
        self.calls: list[dict[str, object]] = []

    async def extract_stm(
        self,
        *,
        uid: str,
        user_text: str,
        assistant_text: str,
        active_tags: Sequence[str],
        keyframe_jpeg: bytes | None = None,
    ) -> list[MemoryRecord]:
        self.calls.append(
            {
                "uid": uid,
                "user_text": user_text,
                "assistant_text": assistant_text,
                "has_jpeg": keyframe_jpeg is not None,
            }
        )
        return list(self.to_return)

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
        return ConsolidationResult()


class _StubSink:
    def __init__(self) -> None:
        self.locked_prompts: list[str] = []
        self.injections: list[str] = []

    async def lock_system_instruction(self, system_instruction: str) -> None:
        self.locked_prompts.append(system_instruction)

    async def inject_silent_context(self, content: str) -> None:
        self.injections.append(content)


class _StubCheckpointCache:
    def __init__(self) -> None:
        self.saved: list[StmCheckpoint] = []

    async def save_stm_ckpt(
        self, checkpoint: StmCheckpoint, *, ttl_seconds: int = 900
    ) -> None:
        self.saved.append(checkpoint)

    async def get_stm_ckpt(self, session_id: str) -> StmCheckpoint | None:
        return self.saved[-1] if self.saved else None

    async def delete_stm_ckpt(self, session_id: str) -> None:
        self.saved.clear()


def test_deictic_fusion_router_fast_path_skips_vision_and_fallback_uses_ring_buffer() -> None:
    ring = KeyframeRingBuffer(window_seconds=5, max_frames=5)
    ring.push(timestamp_ms=10_000, jpeg_bytes=b"FAKE_JPEG_FRAME")
    router = DeicticFusionRouter()

    # Fast path (~85%): Gemini explicitly named the plate contents -> 0 extra vision tokens!
    fast_jpeg = router.select_keyframe(
        user_text="I just ate this for breakfast",
        assistant_text="Got it, I'll note that you had idli and sambar for breakfast.",
        turn_ts_ms=10_200,
        ring_buffer=ring,
    )
    assert fast_jpeg is None

    # Fallback (~15%): Gemini gave a vague reply on a deictic turn -> grab 1 matched JPEG!
    fallback_jpeg = router.select_keyframe(
        user_text="I just ate this",
        assistant_text="Okay, noted!",
        turn_ts_ms=10_200,
        ring_buffer=ring,
    )
    assert fallback_jpeg == b"FAKE_JPEG_FRAME"

    # Non-deictic turn never touches video ring buffer
    non_deictic = router.select_keyframe(
        user_text="I switched to Metformin 250mg nightly",
        assistant_text="Okay, noted!",
        turn_ts_ms=10_200,
        ring_buffer=ring,
    )
    assert non_deictic is None


async def test_shadow_brain_recall_injects_silent_context_and_emits_trace() -> None:
    cfg = MemoryConfig.from_dict(
        {"retrieval": {"min_injection_score": 0.4, "asr_stability_debounce_ms": 0}}
    )
    idx = InRAMMicroIndex(dimensions=8, max_records=50)
    idx.upsert(
        _rec(
            "m_sulfa",
            "Mysore 2018 rash caused by Sulfamethoxazole antibiotic",
            topic="allergy",
            tags=["health", "allergy"],
            safety_critical=True,
        ),
        vector=bytes([127] + [0] * 7),
    )
    sink = _StubSink()
    brain = ShadowBrain(
        uid="u1",
        session_id="s1",
        config=cfg,
        index=idx,
        ring_buffer=KeyframeRingBuffer(),
        embedder=_StubEmbedder(),
        llm=_StubLLM(),
        policy_enforcer=PolicyEnforcer(cfg.policy_guardrails),
        live_sink=sink,
        checkpoint_cache=_StubCheckpointCache(),
    )

    event = TurnEvent(
        session_id="s1",
        uid="u1",
        turn_id=3,
        partial_text="Can I take Sulfamethoxazole antibiotic for this rash",
        timestamp_ms=5000,
    )
    brain.set_active_turn(3)
    trace = await brain.run_recall(event)

    assert trace.timed_out is False
    assert len(sink.injections) == 1
    assert "[MEM turn=3 domain=allergy]" in sink.injections[0]
    assert "Sulfamethoxazole" in sink.injections[0]
    assert "m_sulfa" in brain.injected_ids
    assert [n.name for n in trace.nodes] == [
        "stability_gate",
        "cascade_search",
        "precedence_tombstone_filter",
        "epoch_check",
        "inject_silent",
    ]

    # Second recall on same memory does NOT re-inject duplicate ID
    await brain.run_recall(event)
    assert len(sink.injections) == 1


async def test_shadow_brain_enforces_150ms_recall_deadline_and_topic_matched_defer() -> None:
    cfg = MemoryConfig.from_dict(
        {
            "retrieval": {
                "min_injection_score": 0.4,
                "asr_stability_debounce_ms": 0,
                "recall_deadline_ms": 40,
            }
        }
    )
    idx = InRAMMicroIndex(dimensions=8, max_records=50)
    idx.upsert(
        _rec("m_sulfa", "Sulfamethoxazole allergy warning", topic="allergy", tags=["allergy"]),
        vector=bytes([127] + [0] * 7),
    )
    sink = _StubSink()
    # Embedder takes 120 ms > 40 ms deadline -> MUST time out & drop on Turn 1!
    slow_embedder = _StubEmbedder(delay_s=0.12)
    brain = ShadowBrain(
        uid="u1",
        session_id="s1",
        config=cfg,
        index=idx,
        ring_buffer=KeyframeRingBuffer(),
        embedder=slow_embedder,
        llm=_StubLLM(),
        policy_enforcer=PolicyEnforcer(cfg.policy_guardrails),
        live_sink=sink,
        checkpoint_cache=_StubCheckpointCache(),
    )

    brain.set_active_turn(1)
    t0 = time.perf_counter()
    trace = await brain.run_recall(
        TurnEvent(
            session_id="s1",
            uid="u1",
            turn_id=1,
            partial_text="Sulfamethoxazole allergy check please",
            timestamp_ms=1000,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert trace.timed_out is True
    assert elapsed_ms < 100.0
    assert sink.injections == []

    # Now embedder is fast again: Turn 2 matches topic ("allergy") -> succeeds!
    slow_embedder._delay_s = 0.0
    brain.set_active_turn(2)
    trace2 = await brain.run_recall(
        TurnEvent(
            session_id="s1",
            uid="u1",
            turn_id=2,
            partial_text="Tell me about my Sulfamethoxazole allergy",
            timestamp_ms=2000,
        )
    )
    assert trace2.timed_out is False
    assert len(sink.injections) == 1


async def test_shadow_brain_epoch_gate_rejects_stale_turn_injection() -> None:
    cfg = MemoryConfig.from_dict(
        {"retrieval": {"min_injection_score": 0.4, "asr_stability_debounce_ms": 0}}
    )
    idx = InRAMMicroIndex(dimensions=8, max_records=50)
    idx.upsert(
        _rec("m1", "Sulfamethoxazole allergy", topic="allergy", tags=["allergy"]),
        vector=bytes([127] + [0] * 7),
    )
    sink = _StubSink()
    brain = ShadowBrain(
        uid="u1",
        session_id="s1",
        config=cfg,
        index=idx,
        ring_buffer=KeyframeRingBuffer(),
        embedder=_StubEmbedder(),
        llm=_StubLLM(),
        policy_enforcer=PolicyEnforcer(cfg.policy_guardrails),
        live_sink=sink,
        checkpoint_cache=_StubCheckpointCache(),
    )

    # Active turn already moved to turn 5 while stale event from turn 4 arrives
    brain.set_active_turn(5)
    await brain.run_recall(
        TurnEvent(
            session_id="s1",
            uid="u1",
            turn_id=4,
            partial_text="Sulfamethoxazole allergy question",
            timestamp_ms=4000,
        )
    )
    assert sink.injections == []


async def test_shadow_brain_capture_cue_gate_policy_and_checkpoint_discipline() -> None:
    cfg = MemoryConfig()
    idx = InRAMMicroIndex(dimensions=8, max_records=50)
    ring = KeyframeRingBuffer()
    ring.push(timestamp_ms=5000, jpeg_bytes=b"PLATE_JPEG")
    ckpt_cache = _StubCheckpointCache()

    extracted = _rec(
        "stm_1",
        "Possible Penicillin reaction",
        topic="allergy",
        tags=["allergy"],
        tier=MemoryTier.LTM_CORE,
        safety_critical=True,
        confidence=0.82,  # < 0.90 -> PolicyEnforcer must tag needs_review=True!
    )
    llm = _StubLLM(to_return=[extracted])
    brain = ShadowBrain(
        uid="u1",
        session_id="s1",
        config=cfg,
        index=idx,
        ring_buffer=ring,
        embedder=_StubEmbedder(),
        llm=llm,
        policy_enforcer=PolicyEnforcer(cfg.policy_guardrails),
        live_sink=_StubSink(),
        checkpoint_cache=ckpt_cache,
    )

    # 1. Casual chatter -> skipped by cue_gate (0 LLM calls, 0 checkpoints!)
    casual = TurnEvent(
        session_id="s1",
        uid="u1",
        turn_id=1,
        user_text="Nice weather today",
        assistant_text="Yes, it is sunny!",
        is_final=True,
        timestamp_ms=4500,
    )
    await brain.run_capture(casual)
    assert len(llm.calls) == 0
    assert len(ckpt_cache.saved) == 0

    # 2. Deictic + cue turn with vague assistant reply -> 1 JPEG fallback, policy gate, 1 checkpoint
    deictic = TurnEvent(
        session_id="s1",
        uid="u1",
        turn_id=2,
        user_text="Remember I am allergic to this tablet",
        assistant_text="Okay, noted!",
        is_final=True,
        timestamp_ms=5100,
    )
    await brain.run_capture(deictic)
    assert len(llm.calls) == 1
    assert llm.calls[0]["has_jpeg"] is True
    assert len(brain.stm_records) == 1
    assert brain.stm_records[0].policy.needs_review is True
    assert brain.stm_records[0].policy.sensitivity == Sensitivity.HIGH
    assert len(ckpt_cache.saved) == 1


async def test_shadow_brain_non_blocking_queue_drop_oldest_and_live_override() -> None:
    cfg = MemoryConfig()
    idx = InRAMMicroIndex(dimensions=8, max_records=50)
    old = _rec("mem_91a4", "Metformin 500mg morning", topic="medication", tags=["medication"])
    idx.upsert(old, vector=None)
    sink = _StubSink()
    brain = ShadowBrain(
        uid="u1",
        session_id="s1",
        config=cfg,
        index=idx,
        ring_buffer=KeyframeRingBuffer(),
        embedder=_StubEmbedder(),
        llm=_StubLLM(),
        policy_enforcer=PolicyEnforcer(cfg.policy_guardrails),
        live_sink=sink,
        checkpoint_cache=_StubCheckpointCache(),
        queue_maxsize=2,
    )

    # Pushing 5 events non-blockingly must never block and must drop oldest cleanly
    for i in range(5):
        brain.push_turn_nowait(
            TurnEvent(
                session_id="s1",
                uid="u1",
                turn_id=i,
                partial_text=f"turn {i}",
                timestamp_ms=1000 + i,
            )
        )
    assert brain.queue_size == 2

    # Live Chart 5 PATCH invalidation patches RAM and injects [MEM_OVERRIDE] silently
    patched = _rec(
        "mem_91a4_v2",
        "Active medication is now Metformin 250mg nightly",
        topic="medication",
        tags=["medication"],
        source=MemorySource.USER_MANUAL,
    )
    await brain.apply_live_invalidation(
        InvalidationEvent(
            uid="u1",
            ctx_version=2,
            op=OverrideOp.PATCH,
            record_id="mem_91a4",
            updated_record=patched,
        )
    )
    assert len(sink.injections) == 1
    assert "[MEM_OVERRIDE authority=user op=PATCH id=mem_91a4]" in sink.injections[0]
    hits = idx.search(query_text="Metformin nightly", query_tags=["medication"], top_k=5)
    assert [h.record_id for h in hits] == ["mem_91a4_v2"]
