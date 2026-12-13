"""Phase 6 Gate: 20-Transcript Synthetic Evaluation Suite.

Verifies end-to-end SHmemgraph behavior across 20 realistic transcripts covering:
- Allergies & safety-critical confidence gates (>= 0.90 vs < 0.90)
- Exact dosage updates & lossless exact_kv preservation (0 hallucinated dosages)
- 10-year Mysore 2018-09 Sulfamethoxazole rash recall (0 hallucinated dates)
- Chart 5 manual PATCH / DELETE / live [MEM_OVERRIDE] / Rank-1 protection
- Multimodal Deictic Fusion fast path (0 vision calls) vs 1-frame JPEG fallback
- Casual chatter zero-cost skip (0 LLM calls, 0 checkpoints)
- Contradictions, duplicate suppression, reconnect checkpoints, TTLs, MISSING honesty,
  high-sensitivity finance guardrails, and O(1) Forget All cryptographic erasure.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from shmemgraph import MemoryConfig, ShmemGraphBuilder, ShmemGraphEngine
from shmemgraph.adapters.local import (
    HashEmbedder,
    InMemoryCheckpointCache,
    InMemoryCoreCache,
    InMemoryInvalidationBus,
    LocalAESEncryptor,
    LocalVaultBlobStore,
    MockSinglePassLLM,
    SQLiteRecordStore,
    SQLiteSummaryStore,
)
from shmemgraph.domain.grounding import format_mem_block
from shmemgraph.domain.models import (
    Durability,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    OverrideOp,
    PolicyTraits,
    Sensitivity,
    TurnEvent,
)


class _RecordingLiveSink:
    def __init__(self) -> None:
        self.locked_prompts: list[str] = []
        self.injections: list[str] = []

    async def lock_system_instruction(self, system_instruction: str) -> None:
        self.locked_prompts.append(system_instruction)

    async def inject_silent_context(self, content: str) -> None:
        self.injections.append(content)


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _make_local_engine(
    tmp_path: Path,
) -> tuple[
    ShmemGraphEngine,
    SQLiteRecordStore,
    SQLiteSummaryStore,
    InMemoryCoreCache,
    InMemoryCheckpointCache,
    LocalAESEncryptor,
    MockSinglePassLLM,
]:
    cfg = MemoryConfig.from_dict(
        {
            "retrieval": {
                "min_injection_score": 0.35,
                "asr_stability_debounce_ms": 0,
            }
        }
    )
    db_path = tmp_path / "eval20.db"
    records = SQLiteRecordStore(db_path)
    summaries = SQLiteSummaryStore(db_path)
    core_cache = InMemoryCoreCache()
    ckpt_cache = InMemoryCheckpointCache()
    bus = InMemoryInvalidationBus()
    encryptor = LocalAESEncryptor()
    embedder = HashEmbedder(dimensions=384)
    llm = MockSinglePassLLM()
    blobs = LocalVaultBlobStore(tmp_path / "vaults")

    engine = (
        ShmemGraphBuilder(cfg)
        .with_record_store(records)
        .with_summary_store(summaries)
        .with_core_cache(core_cache)
        .with_checkpoint_cache(ckpt_cache)
        .with_invalidation_bus(bus)
        .with_encryptor(encryptor)
        .with_embedder(embedder)
        .with_llm(llm)
        .with_vault_blob_store(blobs)
        .build()
    )
    return engine, records, summaries, core_cache, ckpt_cache, encryptor, llm


async def test_20_transcript_synthetic_evaluation_suite(tmp_path: Path) -> None:
    engine, records, _, core_cache, ckpt_cache, encryptor, llm = _make_local_engine(tmp_path)
    try:
        uid = "eval_user"

        # ------------------------------------------------------------------
        # Transcript 1: Verified severe allergy (>= 0.90) -> LTM_CORE pinned
        # ------------------------------------------------------------------
        sink = _RecordingLiveSink()
        async with engine.open_session(uid=uid, session_id="t1", live_sink=sink) as sess:
            await sess.wait_deep_hydrated()
            await sess.shadow_brain.run_capture(
                TurnEvent(
                    session_id="t1",
                    uid=uid,
                    turn_id=1,
                    user_text="Remember I am severely allergic to Penicillin confirmed by doctor",
                    assistant_text="Noted, I will remember your Penicillin allergy.",
                    is_final=True,
                    timestamp_ms=1000,
                )
            )
            assert len(sess.shadow_brain.stm_records) == 1
            rec1 = sess.shadow_brain.stm_records[0]
            assert rec1.policy.safety_critical is True
            assert rec1.policy.sensitivity == Sensitivity.HIGH
            assert rec1.policy.needs_review is False
            assert rec1.tier == MemoryTier.LTM_CORE

        # ------------------------------------------------------------------
        # Transcript 2: Low-confidence unverified allergy (< 0.90) -> needs_review
        # ------------------------------------------------------------------
        async with engine.open_session(uid=uid, session_id="t2", live_sink=sink) as sess:
            await sess.wait_deep_hydrated()
            await sess.shadow_brain.run_capture(
                TurnEvent(
                    session_id="t2",
                    uid=uid,
                    turn_id=1,
                    user_text="Maybe I am allergic to shellfish I am not sure",
                    assistant_text="Okay, I can note that for review.",
                    is_final=True,
                    timestamp_ms=2000,
                )
            )
            rec2 = sess.shadow_brain.stm_records[0]
            assert rec2.policy.needs_review is True
            assert rec2.pinned is False
            assert rec2.tier != MemoryTier.LTM_CORE

        # ------------------------------------------------------------------
        # Transcript 3: Exact dosage update (Metformin 500mg -> 250mg nightly)
        # ------------------------------------------------------------------
        await engine.mutate_memory(
            uid=uid,
            op=OverrideOp.POST,
            record_id="med_500",
            text="Metformin 500mg morning",
            topic="medication",
            tags=["medication"],
            exact_kv={"drug": "Metformin", "dose_mg": 500},
            pinned=True,
        )
        patch_exec = await engine.mutate_memory(
            uid=uid,
            op=OverrideOp.PATCH,
            record_id="med_500",
            text="Metformin 250mg nightly",
            exact_kv={"drug": "Metformin", "dose_mg": 250},
        )
        assert patch_exec.state.result_record is not None
        assert patch_exec.state.result_record.exact_kv == {"drug": "Metformin", "dose_mg": 250}
        assert "250mg" in (await core_cache.get_core(uid) or _fail()).core_text
        assert "500mg" not in (await core_cache.get_core(uid) or _fail()).core_text

        # ------------------------------------------------------------------
        # Transcript 4: 10-year Mysore 2018-09 Sulfamethoxazole rash recall
        # ------------------------------------------------------------------
        mysore_2018 = MemoryRecord(
            record_id="mysore_2018",
            uid=uid,
            text="Mysore 2018-09 rash caused by Sulfamethoxazole ER advised permanent avoidance",
            topic="allergy",
            tags=["health", "allergy", "antibiotic"],
            exact_kv={"drug": "Sulfamethoxazole", "date": "2018-09", "city": "Mysore"},
            tier=MemoryTier.LTM_DEEP,
            policy=PolicyTraits(
                sensitivity=Sensitivity.HIGH,
                durability=Durability.PERMANENT,
                safety_critical=True,
            ),
            source=MemorySource.USER_CONFIRMED,
            confidence=0.98,
            salience=1.0,
            created_at=_utc(2018, 9, 15),
            updated_at=_utc(2018, 9, 15),
            valid_from=_utc(2018, 9, 15),
        )
        await records.upsert_record(mysore_2018)

        sink4 = _RecordingLiveSink()
        async with engine.open_session(uid=uid, session_id="t4", live_sink=sink4) as sess:
            await sess.wait_deep_hydrated()
            sess.shadow_brain.set_active_turn(9)
            await sess.shadow_brain.run_recall(
                TurnEvent(
                    session_id="t4",
                    uid=uid,
                    turn_id=9,
                    partial_text="Can I take this Sulfamethoxazole Bactrim tablet",
                    timestamp_ms=9000,
                )
            )
            assert len(sink4.injections) == 1
            assert "2018-09-15" in sink4.injections[0]
            assert "drug=Sulfamethoxazole" in sink4.injections[0]
            assert "Mysore" in sink4.injections[0]

        # ------------------------------------------------------------------
        # Transcript 5: Rank-1 manual PATCH overrides spoken fact
        # ------------------------------------------------------------------
        assert patch_exec.state.result_record.source == MemorySource.USER_MANUAL
        assert patch_exec.state.result_record.confidence == 1.0

        # ------------------------------------------------------------------
        # Transcript 6: Chart 5 DELETE tombstone suppresses recall permanently
        # ------------------------------------------------------------------
        del_target = await engine.mutate_memory(
            uid=uid,
            op=OverrideOp.POST,
            record_id="del_me",
            text="Old address in Koramangala",
            topic="address",
            tags=["routine"],
        )
        assert del_target.state.result_record is not None
        await engine.mutate_memory(uid=uid, op=OverrideOp.DELETE, record_id="del_me")
        sink6 = _RecordingLiveSink()
        async with engine.open_session(uid=uid, session_id="t6", live_sink=sink6) as sess:
            await sess.wait_deep_hydrated()
            sess.shadow_brain.set_active_turn(1)
            await sess.shadow_brain.run_recall(
                TurnEvent(
                    session_id="t6",
                    uid=uid,
                    turn_id=1,
                    partial_text="What is my old address in Koramangala",
                    timestamp_ms=1000,
                )
            )
            assert sink6.injections == []

        # ------------------------------------------------------------------
        # Transcript 7: Rank-1 USER_MANUAL protected during Sleep Consolidation
        # ------------------------------------------------------------------
        manual_id = patch_exec.state.result_record.record_id
        llm.queue_next_consolidation_invalidate(manual_id)
        await engine.consolidate_session(
            uid=uid,
            session_id="t7",
            transcript="User casually mentioned skipping pills.",
            stm_records=[],
        )
        still_active = await records.get_record(uid, manual_id)
        assert still_active is not None and still_active.is_active()

        # ------------------------------------------------------------------
        # Transcript 8: Deictic Fusion fast path (Gemini named food -> 0 JPEG)
        # ------------------------------------------------------------------
        async with engine.open_session(uid=uid, session_id="t8", live_sink=sink) as sess:
            await sess.wait_deep_hydrated()
            sess.push_keyframe(timestamp_ms=8000, jpeg_bytes=b"IDLI_PLATE_JPEG")
            calls_before = len(llm.extract_calls)
            await sess.shadow_brain.run_capture(
                TurnEvent(
                    session_id="t8",
                    uid=uid,
                    turn_id=1,
                    user_text="I just ate this for breakfast",
                    assistant_text="Got it, I will log that you had idli and sambar.",
                    is_final=True,
                    timestamp_ms=8200,
                )
            )
            assert len(llm.extract_calls) == calls_before + 1
            assert llm.extract_calls[-1]["has_jpeg"] is False

        # ------------------------------------------------------------------
        # Transcript 9: Deictic Fusion 1-frame fallback (vague reply -> 1 JPEG)
        # ------------------------------------------------------------------
        async with engine.open_session(uid=uid, session_id="t9", live_sink=sink) as sess:
            await sess.wait_deep_hydrated()
            sess.push_keyframe(timestamp_ms=9000, jpeg_bytes=b"MYSTERY_PLATE_JPEG")
            await sess.shadow_brain.run_capture(
                TurnEvent(
                    session_id="t9",
                    uid=uid,
                    turn_id=1,
                    user_text="I just ate this",
                    assistant_text="Okay, noted!",
                    is_final=True,
                    timestamp_ms=9200,
                )
            )
            assert llm.extract_calls[-1]["has_jpeg"] is True

        # ------------------------------------------------------------------
        # Transcripts 10, 11, 12: Three casual chatter turns -> 0 LLM, 0 ckpt
        # ------------------------------------------------------------------
        casual_turns = [
            ("Nice sunny weather outside today", "Yes, very pleasant!"),
            ("Good morning how are you doing", "Doing great, ready to help!"),
            ("Did you see the cricket match score", "It was an exciting finish!"),
        ]
        async with engine.open_session(uid=uid, session_id="t10_12", live_sink=sink) as sess:
            await sess.wait_deep_hydrated()
            llm_count_before = len(llm.extract_calls)
            for idx_t, (u_txt, a_txt) in enumerate(casual_turns, start=1):
                await sess.shadow_brain.run_capture(
                    TurnEvent(
                        session_id="t10_12",
                        uid=uid,
                        turn_id=idx_t,
                        user_text=u_txt,
                        assistant_text=a_txt,
                        is_final=True,
                        timestamp_ms=10_000 + idx_t * 100,
                    )
                )
            assert len(llm.extract_calls) == llm_count_before
            assert await ckpt_cache.get_stm_ckpt("t10_12") is None

        # ------------------------------------------------------------------
        # Transcript 13: Contradiction resolution (Vegan -> Vegetarian in live STM)
        # ------------------------------------------------------------------
        old_diet = MemoryRecord(
            record_id="diet_old",
            uid=uid,
            text="Follows strict vegan diet",
            topic="diet",
            tags=["diet"],
            tier=MemoryTier.LTM_DEEP,
            created_at=_utc(2025, 1, 1),
            updated_at=_utc(2025, 1, 1),
            valid_from=_utc(2025, 1, 1),
        )
        await records.upsert_record(old_diet)
        sink13 = _RecordingLiveSink()
        async with engine.open_session(uid=uid, session_id="t13", live_sink=sink13) as sess:
            await sess.wait_deep_hydrated()
            await sess.shadow_brain.run_capture(
                TurnEvent(
                    session_id="t13",
                    uid=uid,
                    turn_id=1,
                    user_text="Remember I switched to vegetarian diet",
                    assistant_text="Updated your diet preference to vegetarian.",
                    is_final=True,
                    timestamp_ms=13_000,
                )
            )
            sess.shadow_brain.set_active_turn(2)
            await sess.shadow_brain.run_recall(
                TurnEvent(
                    session_id="t13",
                    uid=uid,
                    turn_id=2,
                    partial_text="What diet do I follow now",
                    timestamp_ms=13_500,
                )
            )
            assert len(sink13.injections) == 1
            assert "vegetarian" in sink13.injections[0].lower()
            assert "vegan" not in sink13.injections[0].lower()

        # ------------------------------------------------------------------
        # Transcript 14: Duplicate injection suppression within same session
        # ------------------------------------------------------------------
        sink14 = _RecordingLiveSink()
        async with engine.open_session(uid=uid, session_id="t14", live_sink=sink14) as sess:
            await sess.wait_deep_hydrated()
            ev = TurnEvent(
                session_id="t14",
                uid=uid,
                turn_id=1,
                partial_text="Sulfamethoxazole Mysore rash check",
                timestamp_ms=14_000,
            )
            sess.shadow_brain.set_active_turn(1)
            await sess.shadow_brain.run_recall(ev)
            await sess.shadow_brain.run_recall(ev)
            assert len(sink14.injections) == 1

        # ------------------------------------------------------------------
        # Transcript 15: Cross-server reconnect recovery via STM checkpoint
        # ------------------------------------------------------------------
        async with engine.open_session(uid=uid, session_id="t15", live_sink=sink) as sess_a:
            await sess_a.wait_deep_hydrated()
            await sess_a.shadow_brain.run_capture(
                TurnEvent(
                    session_id="t15",
                    uid=uid,
                    turn_id=1,
                    user_text="Remember I booked dentist appointment Friday",
                    assistant_text="Noted your Friday dentist appointment.",
                    is_final=True,
                    timestamp_ms=15_000,
                )
            )
        # Reconnect on Server B with same session_id
        async with engine.open_session(
            uid=uid, session_id="t15", live_sink=sink, is_reconnect=True
        ) as sess_b:
            await sess_b.wait_deep_hydrated()
            assert any("dentist" in r.text.lower() for r in sess_b.shadow_brain.stm_records)

        # ------------------------------------------------------------------
        # Transcript 16: High-sensitivity finance guardrail (upgraded, not embedded)
        # ------------------------------------------------------------------
        fin_exec = await engine.mutate_memory(
            uid=uid,
            op=OverrideOp.POST,
            text="Quarterly tax filing due on 15th",
            topic="finance",
            tags=["finance"],
            sensitivity=Sensitivity.NORMAL,
        )
        assert fin_exec.state.result_record is not None
        assert fin_exec.state.result_record.policy.sensitivity == Sensitivity.HIGH

        # ------------------------------------------------------------------
        # Transcript 17: Ephemeral 14-day auto-TTL vs Permanent no TTL
        # ------------------------------------------------------------------
        async with engine.open_session(uid=uid, session_id="t17", live_sink=sink) as sess:
            await sess.wait_deep_hydrated()
            await sess.shadow_brain.run_capture(
                TurnEvent(
                    session_id="t17",
                    uid=uid,
                    turn_id=1,
                    user_text="Remember to pick up laundry today",
                    assistant_text="I will remind you about laundry.",
                    is_final=True,
                    timestamp_ms=17_000,
                )
            )
            ephem = sess.shadow_brain.stm_records[0]
            assert ephem.expires_at == ephem.valid_from + timedelta(days=14)

        # ------------------------------------------------------------------
        # Transcript 18: Explicit MISSING honesty (zero hallucinated dates)
        # ------------------------------------------------------------------
        missing_block = format_mem_block(
            turn_id=18,
            domain="diet",
            records=[],
            missing_notes=["No food records logged for Dec 9, 11."],
        )
        assert "- MISSING: No food records logged for Dec 9, 11." in missing_block

        # ------------------------------------------------------------------
        # Transcript 19: Live mid-call Chart 5 [MEM_OVERRIDE] preserves prefix cache
        # ------------------------------------------------------------------
        sink19 = _RecordingLiveSink()
        async with engine.open_session(uid=uid, session_id="t19", live_sink=sink19) as sess:
            await sess.wait_deep_hydrated()
            assert len(sink19.locked_prompts) == 1
            await engine.mutate_memory(
                uid=uid,
                op=OverrideOp.POST,
                text="Prefer large print labels",
                topic="accessibility",
                tags=["accessibility"],
                pinned=True,
            )
            await asyncio.sleep(0.02)
            # system_instruction was NEVER mutated mid-call (still 1 lock!)
            assert len(sink19.locked_prompts) == 1
            assert any("[MEM_OVERRIDE authority=user op=POST" in m for m in sink19.injections)

        # ------------------------------------------------------------------
        # Transcript 20: Forget All O(1) Cryptographic Erasure
        # ------------------------------------------------------------------
        dek_before = await encryptor.get_or_create_user_dek(uid)
        sealed = encryptor.encrypt_text("Private medical truth", dek=dek_before, aad=f"fact:{uid}")
        await engine.forget_all(uid)
        assert await core_cache.get_core(uid) is None
        assert await records.list_records(uid, active_only=False) == []
        dek_after = await encryptor.get_or_create_user_dek(uid)
        with pytest.raises(Exception):  # noqa: B017
            encryptor.decrypt_text(sealed, dek=dek_after, aad=f"fact:{uid}")
    finally:
        records.close()


def _fail() -> None:  # pragma: no cover - assertion helper
    raise AssertionError("Expected non-None CoreSnapshot")
