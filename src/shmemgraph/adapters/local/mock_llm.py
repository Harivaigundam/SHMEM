"""Ring 3 MockSinglePassLLM: deterministic local extractor & consolidator for dev/eval."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from shmemgraph.application.ports import ConsolidationResult
from shmemgraph.domain.models import (
    Durability,
    ExactKVValue,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)

_DOSE_RE = re.compile(r"(\d+)\s*mg", re.IGNORECASE)


class MockSinglePassLLM:
    """Deterministic local SinglePassMemoryLLM (zero network, zero hallucinated dates/doses)."""

    def __init__(self) -> None:
        self.extract_calls: list[dict[str, object]] = []
        self.consolidate_calls: list[dict[str, object]] = []
        self._queued_invalidates: list[str] = []

    def queue_next_consolidation_invalidate(self, record_id: str) -> None:
        """Test helper: force next consolidation diff to attempt invalidating ``record_id``."""
        self._queued_invalidates.append(record_id)

    async def extract_stm(
        self,
        *,
        uid: str,
        user_text: str,
        assistant_text: str,
        active_tags: Sequence[str],
        keyframe_jpeg: bytes | None = None,
    ) -> list[MemoryRecord]:
        self.extract_calls.append(
            {
                "uid": uid,
                "user_text": user_text,
                "assistant_text": assistant_text,
                "has_jpeg": keyframe_jpeg is not None,
            }
        )
        now = datetime.now(tz=UTC)
        low = user_text.lower()
        combined_low = f"{user_text} {assistant_text}".lower()

        # Allergy extraction (distinguishes uncertain vs doctor-confirmed confidence).
        if "allergic" in low or "allergy" in low:
            uncertain = any(w in low for w in ("maybe", "not sure", "might", "possibly"))
            return [
                MemoryRecord(
                    record_id=f"stm_{uuid.uuid4().hex[:10]}",
                    uid=uid,
                    text=user_text.strip(),
                    topic="allergy",
                    tags=["health", "allergy"],
                    tier=MemoryTier.LTM_CORE,
                    policy=PolicyTraits(
                        sensitivity=Sensitivity.NORMAL,  # PolicyEnforcer must upgrade to HIGH!
                        durability=Durability.PERMANENT,
                        safety_critical=True,
                    ),
                    source=MemorySource.INFERRED if uncertain else MemorySource.USER_CONFIRMED,
                    confidence=0.75 if uncertain else 0.95,
                    created_at=now,
                    updated_at=now,
                    valid_from=now,
                )
            ]

        # Diet switch / meal extraction (deictic fast path or fallback).
        if any(w in combined_low for w in ("vegetarian", "vegan", "ate ", "breakfast", "idli")):
            text = (
                assistant_text.strip()
                if ("idli" in assistant_text.lower() or "sambar" in assistant_text.lower())
                else user_text.strip()
            )
            return [
                MemoryRecord(
                    record_id=f"stm_{uuid.uuid4().hex[:10]}",
                    uid=uid,
                    text=text,
                    topic="diet",
                    tags=["diet", "routine"],
                    tier=MemoryTier.STM_LIVE,
                    policy=PolicyTraits(
                        sensitivity=Sensitivity.NORMAL,
                        durability=Durability.EVOLVING,
                    ),
                    source=MemorySource.USER_CONFIRMED,
                    confidence=0.90,
                    created_at=now,
                    updated_at=now,
                    valid_from=now,
                )
            ]

        # Medication dosage extraction preserving exact_kv.
        if any(w in low for w in ("metformin", "tablet", "dosage", "dose")):
            kv: dict[str, ExactKVValue] = {}
            dose_match = _DOSE_RE.search(user_text)
            if dose_match:
                kv["dose_mg"] = int(dose_match.group(1))
            return [
                MemoryRecord(
                    record_id=f"stm_{uuid.uuid4().hex[:10]}",
                    uid=uid,
                    text=user_text.strip(),
                    topic="medication",
                    tags=["health", "medication"],
                    exact_kv=kv,
                    tier=MemoryTier.STM_LIVE,
                    policy=PolicyTraits(
                        sensitivity=Sensitivity.NORMAL,
                        durability=Durability.EVOLVING,
                    ),
                    source=MemorySource.USER_CONFIRMED,
                    confidence=0.90,
                    created_at=now,
                    updated_at=now,
                    valid_from=now,
                )
            ]

        # Ephemeral errand / appointment extraction.
        is_ephemeral = any(w in low for w in ("laundry", "today", "pick up", "errand"))
        return [
            MemoryRecord(
                record_id=f"stm_{uuid.uuid4().hex[:10]}",
                uid=uid,
                text=user_text.strip(),
                topic="errand" if is_ephemeral else "routine",
                tags=["routine"],
                tier=MemoryTier.STM_LIVE,
                policy=PolicyTraits(
                    sensitivity=Sensitivity.NORMAL,
                    durability=Durability.EPHEMERAL if is_ephemeral else Durability.EVOLVING,
                ),
                source=MemorySource.USER_CONFIRMED,
                confidence=0.88,
                created_at=now,
                updated_at=now,
                valid_from=now,
            )
        ]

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
        self.consolidate_calls.append(
            {
                "uid": uid,
                "session_id": session_id,
                "stm_count": len(stm_records),
                "ltm_count": len(candidate_ltm),
            }
        )
        ops: list[MemoryOp] = []
        while self._queued_invalidates:
            target = self._queued_invalidates.pop(0)
            ops.append(
                MemoryOp(
                    op=MemoryOpType.INVALIDATE,
                    target_record_id=target,
                    reason="mock_requested_invalidate",
                )
            )
        for rec in stm_records:
            ops.append(
                MemoryOp(
                    op=MemoryOpType.ADD,
                    record=rec.model_copy(update={"tier": MemoryTier.LTM_DEEP}),
                    reason="promote_stm",
                )
            )
        bullets = [rec.text for rec in stm_records[:4]] or (
            [transcript[:100]] if transcript.strip() else []
        )
        topics = sorted({rec.topic for rec in stm_records})
        return ConsolidationResult(ops=ops, summary_bullets=bullets, topics=topics)
