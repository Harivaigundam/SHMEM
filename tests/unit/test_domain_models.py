"""Unit tests for Ring 1 domain models (shmemgraph.domain.models)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from shmemgraph.domain.models import (
    ByteRangePointer,
    Durability,
    EpisodicSummary,
    MemoryEngram,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
    TurnEvent,
    normalize_snake_case,
)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=UTC)


def test_normalize_snake_case_handles_mixed_input() -> None:
    assert normalize_snake_case("  Mysore Trip! ") == "mysore_trip"
    assert normalize_snake_case("Blood-Sugar / A1C") == "blood_sugar_a1c"
    assert normalize_snake_case("already_snake_case") == "already_snake_case"


def test_normalize_snake_case_rejects_empty_result() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        normalize_snake_case("   --- !!!  ")


def test_memory_record_normalizes_open_topic_and_deduplicates_tags() -> None:
    now = _utc(2026, 12, 13, 12)
    rec = MemoryRecord(
        record_id="mem_1",
        uid="u_1",
        text="Allergic to Sulfamethoxazole since Mysore 2018 ER visit",
        topic="Drug Allergy",
        tags=["Health", "allergy", "HEALTH", "Antibiotic-Sulfa"],
        exact_kv={"drug": "Sulfamethoxazole", "year": 2018, "severity": "ER"},
        tier=MemoryTier.LTM_CORE,
        policy=PolicyTraits(
            sensitivity=Sensitivity.HIGH,
            durability=Durability.PERMANENT,
            safety_critical=True,
        ),
        source=MemorySource.USER_CONFIRMED,
        confidence=0.95,
        created_at=now,
        updated_at=now,
        valid_from=now,
    )

    assert rec.topic == "drug_allergy"
    assert rec.tags == ["health", "allergy", "antibiotic_sulfa"]
    assert rec.exact_kv == {"drug": "Sulfamethoxazole", "year": 2018, "severity": "ER"}
    assert rec.is_active(at=now) is True


def test_memory_record_requires_at_least_one_tag_and_utc_timestamps() -> None:
    now = _utc(2026, 12, 13)
    with pytest.raises(ValidationError):
        MemoryRecord(
            record_id="mem_empty_tags",
            uid="u_1",
            text="Some fact",
            topic="diet",
            tags=[],
            created_at=now,
            updated_at=now,
            valid_from=now,
        )

    naive = datetime(2026, 12, 13, 12, 0, 0)
    rec = MemoryRecord(
        record_id="mem_naive",
        uid="u_1",
        text="Naive timestamp normalized to UTC",
        topic="diet",
        tags=["diet"],
        created_at=naive,
        updated_at=naive,
        valid_from=naive,
    )
    assert rec.created_at.tzinfo == UTC
    assert rec.updated_at.tzinfo == UTC
    assert rec.valid_from.tzinfo == UTC


def test_memory_record_is_active_checks_invalid_superseded_and_expiry() -> None:
    base = _utc(2026, 12, 1)
    active = MemoryRecord(
        record_id="r1",
        uid="u1",
        text="Metformin 500mg",
        topic="medication",
        tags=["medication"],
        created_at=base,
        updated_at=base,
        valid_from=base,
        expires_at=base + timedelta(days=14),
    )
    assert active.is_active(at=base + timedelta(days=1)) is True
    assert active.is_active(at=base + timedelta(days=14)) is False
    assert active.is_active() in (True, False)

    invalidated = active.model_copy(update={"invalid_at": base + timedelta(days=2)})
    assert invalidated.is_active(at=base + timedelta(days=1)) is False

    superseded = active.model_copy(update={"superseded_by": "r2"})
    assert superseded.is_active(at=base + timedelta(days=1)) is False


def test_memory_engram_enforces_15_word_gist_limit_and_byte_range() -> None:
    now = _utc(2026, 12, 13)
    ptr = ByteRangePointer(blob_uri="gs://bucket/u1/cortex.archive", offset=4096, length=1024)
    engram = MemoryEngram(
        record_id="eng_1",
        uid="u1",
        gist="Mysore 2018 rash caused by Sulfamethoxazole ER advised permanent avoidance",
        topic="allergy",
        tags=["Health", "Allergy"],
        exact_kv={"drug": "Sulfamethoxazole", "date": "2018-09"},
        policy=PolicyTraits(sensitivity=Sensitivity.HIGH, safety_critical=True),
        source=MemorySource.USER_CONFIRMED,
        salience=1.0,
        valid_from=now,
        archive_pointer=ptr,
    )
    assert engram.tags == ["health", "allergy"]
    assert engram.archive_pointer == ptr

    invalidated_engram = engram.model_copy(update={"invalid_at": datetime(2026, 12, 14, 1, 0)})
    validated_engram = MemoryEngram.model_validate(invalidated_engram.model_dump())
    assert validated_engram.invalid_at is not None
    assert validated_engram.invalid_at.tzinfo == UTC

    too_long_gist = " ".join(f"word{i}" for i in range(16))
    with pytest.raises(ValidationError, match="15 words"):
        MemoryEngram(
            record_id="eng_2",
            uid="u1",
            gist=too_long_gist,
            topic="allergy",
            tags=["allergy"],
            policy=PolicyTraits(),
            source=MemorySource.INFERRED,
            salience=0.5,
            valid_from=now,
        )


def test_episodic_summary_defaults_high_sensitivity_and_bounds_bullets() -> None:
    now = _utc(2026, 12, 13)
    summary = EpisodicSummary(
        summary_id="sum_1",
        uid="u1",
        session_id="sess_1",
        bullets=["Logged breakfast: idli and sambar", "Confirmed nightly Metformin 250mg"],
        topics=["Diet", "Medication"],
        created_at=now,
    )
    assert summary.sensitivity == Sensitivity.HIGH
    assert summary.topics == ["diet", "medication"]

    with pytest.raises(ValidationError):
        EpisodicSummary(
            summary_id="sum_empty",
            uid="u1",
            session_id="sess_1",
            bullets=[],
            topics=["diet"],
            created_at=now,
        )


def test_turn_event_is_frozen() -> None:
    event = TurnEvent(
        session_id="s1",
        uid="u1",
        turn_id=4,
        partial_text="what pills did I take",
        timestamp_ms=1765612800000,
    )
    with pytest.raises(ValidationError):
        event.turn_id = 5  # type: ignore[misc]


def test_memory_op_validates_invariants() -> None:
    now = _utc(2026, 12, 13)
    rec = MemoryRecord(
        record_id="r1",
        uid="u1",
        text="Metformin 250mg nightly",
        topic="medication",
        tags=["medication"],
        created_at=now,
        updated_at=now,
        valid_from=now,
    )

    assert MemoryOp(op=MemoryOpType.NOOP).op == MemoryOpType.NOOP
    assert MemoryOp(op=MemoryOpType.ADD, record=rec).record == rec
    upd_op = MemoryOp(op=MemoryOpType.UPDATE, target_record_id="r0", record=rec)
    assert upd_op.target_record_id == "r0"
    assert MemoryOp(op=MemoryOpType.INVALIDATE, target_record_id="r0").target_record_id == "r0"

    with pytest.raises(ValidationError, match="ADD requires record"):
        MemoryOp(op=MemoryOpType.ADD)

    with pytest.raises(ValidationError, match="UPDATE requires target_record_id and record"):
        MemoryOp(op=MemoryOpType.UPDATE, record=rec)

    with pytest.raises(ValidationError, match="INVALIDATE requires target_record_id"):
        MemoryOp(op=MemoryOpType.INVALIDATE)
