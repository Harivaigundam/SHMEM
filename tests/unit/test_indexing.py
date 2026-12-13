"""Unit tests for Ring 2 indexing (InRAMMicroIndex, HippocampalIndex, KeyframeRingBuffer)."""

from __future__ import annotations

import array
import math
from datetime import UTC, datetime

import pytest

from shmemgraph.application.indexing import (
    HippocampalIndex,
    InRAMMicroIndex,
    KeyframeRingBuffer,
    SearchResult,
)
from shmemgraph.domain.models import (
    ByteRangePointer,
    MemoryEngram,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _unit_int8(values: list[float], dim: int = 8) -> bytes:
    padded = (values + [0.0] * dim)[:dim]
    norm = math.sqrt(sum(v * v for v in padded)) or 1.0
    arr = array.array("b", [max(-127, min(127, round((v / norm) * 127.0))) for v in padded])
    return arr.tobytes()


def _rec(
    record_id: str,
    text: str,
    *,
    topic: str = "health",
    tags: list[str] | None = None,
    tier: MemoryTier = MemoryTier.LTM_DEEP,
    source: MemorySource = MemorySource.USER_CONFIRMED,
    exact_kv: dict[str, str | int | float | bool | None] | None = None,
    supersedes: str | None = None,
) -> MemoryRecord:
    ts = _utc(2026, 12, 13)
    return MemoryRecord(
        record_id=record_id,
        uid="u1",
        text=text,
        topic=topic,
        tags=tags if tags is not None else [topic],
        exact_kv=exact_kv or {},
        tier=tier,
        source=source,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
        supersedes=supersedes,
    )


# ---------------------------------------------------------------------------
# InRAMMicroIndex tests
# ---------------------------------------------------------------------------


def test_micro_index_3stage_cascade_hybrid_search_and_no_pydantic_storage() -> None:
    idx = InRAMMicroIndex(dimensions=8, max_records=100)

    r1 = _rec(
        "m1",
        "Mysore 2018 rash caused by Sulfamethoxazole antibiotic",
        topic="allergy",
        tags=["health", "allergy", "antibiotic"],
        exact_kv={"drug": "Sulfamethoxazole"},
    )
    r2 = _rec(
        "m2",
        "Morning walk in Cubbon Park for thirty minutes",
        topic="routine",
        tags=["routine", "fitness"],
    )
    r3 = _rec(
        "m3",
        "Car service scheduled for next Tuesday morning",
        topic="car_service",
        tags=["errand", "car"],
    )

    idx.hydrate(
        [
            (r1, _unit_int8([1.0, 0.2, 0.0, 0.0])),
            (r2, _unit_int8([0.0, 1.0, 0.0, 0.0])),
            (r3, _unit_int8([0.0, 0.0, 1.0, 0.0])),
        ]
    )
    assert idx.size == 3

    # Stage 1 tag narrowing + Stage 2 BM25 + Stage 3 int8 vector
    hits = idx.search(
        query_text="Sulfamethoxazole rash",
        query_vector=_unit_int8([0.98, 0.15, 0.0, 0.0]),
        query_tags=["allergy"],
        top_k=3,
    )
    assert len(hits) == 1
    assert isinstance(hits[0], SearchResult)
    assert hits[0].record_id == "m1"
    assert hits[0].score > 0.7
    assert hits[0].exact_kv == {"drug": "Sulfamethoxazole"}

    # Full search without tag filter still ranks r1 top
    broad_hits = idx.search(
        query_text="Sulfamethoxazole antibiotic",
        query_vector=_unit_int8([1.0, 0.0, 0.0, 0.0]),
        top_k=2,
    )
    assert broad_hits[0].record_id == "m1"


def test_micro_index_high_sensitivity_records_work_without_vector() -> None:
    idx = InRAMMicroIndex(dimensions=8, max_records=100)
    r_high = _rec(
        "h1",
        "Allergic to Penicillin severe hives",
        topic="allergy",
        tags=["allergy", "health"],
    )
    idx.upsert(r_high, vector=None)

    # Even with query_vector provided, high-sensitivity record without vector matches via BM25/tags
    hits = idx.search(
        query_text="Penicillin hives",
        query_vector=_unit_int8([1.0, 0.0, 0.0, 0.0]),
        query_tags=["allergy"],
        top_k=5,
    )
    assert [h.record_id for h in hits] == ["h1"]
    assert hits[0].score > 0.0


def test_micro_index_stm_upsert_supersedes_tombstones_overrides_and_wipe() -> None:
    idx = InRAMMicroIndex(dimensions=8, max_records=10)
    old = _rec("m_old", "Metformin 500mg morning", topic="medication", tags=["medication"])
    idx.upsert(old, vector=_unit_int8([1.0, 0.0]))

    new = _rec(
        "m_new",
        "Metformin 250mg nightly",
        topic="medication",
        tags=["medication"],
        tier=MemoryTier.STM_LIVE,
        supersedes="m_old",
    )
    idx.upsert(new, vector=_unit_int8([1.0, 0.0]))

    hits = idx.search(query_text="Metformin", query_tags=["medication"], top_k=5)
    assert [h.record_id for h in hits] == ["m_new"]

    # Chart 5 live override & tombstone
    patched = _rec(
        "m_patch",
        "Metformin 250mg nightly with dinner",
        topic="medication",
        tags=["medication"],
        source=MemorySource.USER_MANUAL,
    )
    idx.apply_override("m_new", patched, vector=None)
    hits_after_patch = idx.search(query_text="Metformin dinner", query_tags=["medication"], top_k=5)
    assert [h.record_id for h in hits_after_patch] == ["m_patch"]

    idx.apply_tombstone("m_patch")
    assert idx.search(query_text="Metformin", query_tags=["medication"], top_k=5) == []

    idx.wipe()
    assert idx.size == 0


def test_micro_index_rejects_mismatched_vector_dimensions_and_respects_max_records() -> None:
    idx = InRAMMicroIndex(dimensions=8, max_records=2)
    with pytest.raises(ValueError, match="vector length"):
        idx.upsert(_rec("bad", "bad dim"), vector=b"\x01\x02")

    idx.upsert(_rec("r1", "alpha first"), vector=_unit_int8([1.0, 0.0]))
    idx.upsert(_rec("r2", "beta second"), vector=_unit_int8([0.0, 1.0]))
    idx.upsert(_rec("r3", "gamma third"), vector=_unit_int8([0.0, 0.0, 1.0]))
    assert idx.size == 2


# ---------------------------------------------------------------------------
# HippocampalIndex tests
# ---------------------------------------------------------------------------


def test_hippocampal_index_posting_intersection_tombstones_overrides_and_serialization() -> None:
    vault = HippocampalIndex()
    now = _utc(2018, 9, 10)
    ptr = ByteRangePointer(blob_uri="gs://b/u1/cortex.archive", offset=1024, length=512)
    e1 = MemoryEngram(
        record_id="eng_1",
        uid="u1",
        gist="Mysore 2018 rash caused by Sulfamethoxazole ER advised permanent avoidance",
        topic="allergy",
        tags=["health", "allergy", "antibiotic"],
        exact_kv={"drug": "Sulfamethoxazole", "year": 2018},
        policy=PolicyTraits(sensitivity=Sensitivity.HIGH, safety_critical=True),
        source=MemorySource.USER_CONFIRMED,
        salience=1.0,
        valid_from=now,
        archive_pointer=ptr,
    )
    e2 = MemoryEngram(
        record_id="eng_2",
        uid="u1",
        gist="Annual eye exam at Sankara Nethralaya",
        topic="eye_exam",
        tags=["health", "vision"],
        policy=PolicyTraits(sensitivity=Sensitivity.HIGH),
        source=MemorySource.USER_CONFIRMED,
        salience=0.8,
        valid_from=_utc(2024, 5, 1),
    )

    vault.put(e1)
    vault.put(e2)

    # O(1) posting list intersection
    res = vault.intersect(tags=["health", "allergy"])
    assert [e.record_id for e in res] == ["eng_1"]
    assert res[0].archive_pointer == ptr

    # LSM-tree override
    e1_patched = e1.model_copy(
        update={
            "record_id": "eng_1_v2",
            "gist": "Permanent Sulfamethoxazole allergy confirmed by allergist",
            "source": MemorySource.USER_MANUAL,
        }
    )
    vault.record_override("eng_1", e1_patched)
    res_patched = vault.intersect(tags=["allergy"])
    assert [e.record_id for e in res_patched] == ["eng_1_v2"]

    # LSM-tree tombstone
    vault.record_tombstone("eng_2")
    assert vault.intersect(tags=["vision"]) == []

    # Roundtrip compact serialization for v2 VaultBlobStore
    raw = vault.to_bytes()
    restored = HippocampalIndex.from_bytes(raw)
    assert [e.record_id for e in restored.intersect(tags=["allergy"])] == ["eng_1_v2"]
    assert restored.intersect(tags=["vision"]) == []


# ---------------------------------------------------------------------------
# KeyframeRingBuffer tests
# ---------------------------------------------------------------------------


def test_keyframe_ring_buffer_5s_window_nearest_frame_and_wipe() -> None:
    buf = KeyframeRingBuffer(window_seconds=5, max_frames=5)
    buf.push(timestamp_ms=1000, jpeg_bytes=b"frame1")
    buf.push(timestamp_ms=2000, jpeg_bytes=b"frame2")
    buf.push(timestamp_ms=3500, jpeg_bytes=b"frame3")
    buf.push(timestamp_ms=4800, jpeg_bytes=b"frame4")

    assert len(buf) == 4
    assert buf.memory_bytes() == 24

    nearest = buf.nearest_frame(target_ts_ms=3400, max_delta_ms=500)
    assert nearest is not None
    assert nearest.jpeg_bytes == b"frame3"

    # Too far away returns None
    assert buf.nearest_frame(target_ts_ms=9000, max_delta_ms=500) is None

    # Pushing at t=7500 evicts frames older than 7500 - 5000 = 2500
    buf.push(timestamp_ms=7500, jpeg_bytes=b"frame5")
    assert len(buf) == 3  # 3500, 4800, 7500 remain

    # Exceeding max_frames drops oldest
    for i in range(6):
        buf.push(timestamp_ms=8000 + i * 100, jpeg_bytes=f"f{i}".encode())
    assert len(buf) == 5

    buf.wipe()
    assert len(buf) == 0
    assert buf.memory_bytes() == 0
