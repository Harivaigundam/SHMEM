"""Unit tests for Ring 1 salience math, compaction, and 5-level precedence."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from shmemgraph.domain.models import (
    Durability,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)
from shmemgraph.domain.policies import (
    DomainStakes,
    PrecedenceRanker,
    SalienceInputs,
    SalienceScorer,
)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=UTC)


def _make_record(
    record_id: str,
    *,
    topic: str = "medication",
    tier: MemoryTier = MemoryTier.LTM_DEEP,
    source: MemorySource = MemorySource.INFERRED,
    confidence: float = 0.85,
    salience: float = 0.5,
    pinned: bool = False,
    safety_critical: bool = False,
    needs_review: bool = False,
    valid_from: datetime | None = None,
    updated_at: datetime | None = None,
    invalid_at: datetime | None = None,
    expires_at: datetime | None = None,
    superseded_by: str | None = None,
    supersedes: str | None = None,
    text: str = "fact text",
) -> MemoryRecord:
    ts = valid_from or _utc(2026, 12, 1)
    upd = updated_at or ts
    return MemoryRecord(
        record_id=record_id,
        uid="u1",
        text=text,
        topic=topic,
        tags=[topic],
        tier=tier,
        policy=PolicyTraits(
            sensitivity=Sensitivity.HIGH if safety_critical else Sensitivity.NORMAL,
            durability=Durability.PERMANENT if safety_critical else Durability.EVOLVING,
            safety_critical=safety_critical,
            needs_review=needs_review,
        ),
        source=source,
        confidence=confidence,
        salience=salience,
        pinned=pinned,
        created_at=ts,
        updated_at=upd,
        valid_from=ts,
        invalid_at=invalid_at,
        expires_at=expires_at,
        superseded_by=superseded_by,
        supersedes=supersedes,
    )


# ---------------------------------------------------------------------------
# SalienceScorer tests (Section 4.1)
# ---------------------------------------------------------------------------


def test_salience_formula_exact_math() -> None:
    scorer = SalienceScorer()
    inputs = SalienceInputs(
        source=MemorySource.USER_CONFIRMED,
        stakes=DomainStakes.MEDIUM,
        is_state_change=True,
        recall_count=5,
    )
    expected = min(
        1.0,
        0.35 * 0.85 + 0.30 * 0.70 + 0.20 * 1.0 + 0.15 * (math.log(1 + 5) / 3.0),
    )
    assert scorer.score(inputs) == pytest.approx(expected, abs=1e-9)


def test_salience_routine_inferred_memory_scores_below_compaction_threshold() -> None:
    scorer = SalienceScorer()
    score = scorer.score(
        SalienceInputs(
            source=MemorySource.INFERRED,
            stakes=DomainStakes.LOW,
            is_state_change=False,
            recall_count=0,
        )
    )
    # 0.35*0.50 + 0.30*0.25 + 0.20*0.20 + 0 = 0.175 + 0.075 + 0.04 = 0.29
    assert score == pytest.approx(0.29, abs=1e-9)
    assert score < 0.65


def test_salience_caps_at_one_with_high_recall_count() -> None:
    scorer = SalienceScorer()
    score = scorer.score(
        SalienceInputs(
            source=MemorySource.USER_CONFIRMED,
            stakes=DomainStakes.HIGH,
            is_state_change=True,
            recall_count=10_000,
        )
    )
    assert score == 1.0


def test_salience_hard_floor_locks_manual_pinned_and_verified_safety_critical() -> None:
    scorer = SalienceScorer()

    manual = SalienceInputs(
        source=MemorySource.USER_MANUAL,
        stakes=DomainStakes.LOW,
        is_state_change=False,
        recall_count=0,
    )
    assert scorer.score(manual) == 1.0

    pinned = SalienceInputs(
        source=MemorySource.INFERRED,
        stakes=DomainStakes.LOW,
        is_state_change=False,
        recall_count=0,
        pinned=True,
    )
    assert scorer.score(pinned) == 1.0

    verified_safety = SalienceInputs(
        source=MemorySource.INFERRED,
        stakes=DomainStakes.LOW,
        is_state_change=False,
        recall_count=0,
        safety_critical=True,
        needs_review=False,
    )
    assert scorer.score(verified_safety) == 1.0

    # Unverified safety_critical (needs_review=True) does NOT get hard-floor 1.0,
    # though safety_critical still uses K=1.0 stakes.
    unverified_safety = SalienceInputs(
        source=MemorySource.INFERRED,
        stakes=DomainStakes.LOW,
        is_state_change=False,
        recall_count=0,
        safety_critical=True,
        needs_review=True,
    )
    expected_unverified = 0.35 * 0.50 + 0.30 * 1.0 + 0.20 * 0.20
    assert scorer.score(unverified_safety) == pytest.approx(expected_unverified, abs=1e-9)


def test_should_compact_respects_14_day_window_threshold_and_hard_floor() -> None:
    scorer = SalienceScorer()
    now = _utc(2026, 12, 20)

    # Older than 14 days, low salience -> compact
    old_routine = _make_record("old_low", salience=0.30, valid_from=now - timedelta(days=20))
    assert scorer.should_compact(old_routine, now=now) is True

    # Within 14-day exact STM window -> NEVER compact
    recent_routine = _make_record("recent_low", salience=0.20, valid_from=now - timedelta(days=10))
    assert scorer.should_compact(recent_routine, now=now) is False

    # High salience >= 0.65 -> do not compact
    old_important = _make_record("old_high", salience=0.65, valid_from=now - timedelta(days=30))
    assert scorer.should_compact(old_important, now=now) is False

    # Hard-floor protected records -> NEVER compact even if salience field were artificially low
    old_manual = _make_record(
        "old_manual",
        source=MemorySource.USER_MANUAL,
        salience=0.10,
        valid_from=now - timedelta(days=60),
    )
    assert scorer.should_compact(old_manual, now=now) is False

    old_pinned = _make_record(
        "old_pinned",
        pinned=True,
        salience=0.10,
        valid_from=now - timedelta(days=60),
    )
    assert scorer.should_compact(old_pinned, now=now) is False

    old_safety = _make_record(
        "old_safety",
        safety_critical=True,
        needs_review=False,
        salience=0.10,
        valid_from=now - timedelta(days=60),
    )
    assert scorer.should_compact(old_safety, now=now) is False

    # Already inactive -> do not compact
    old_inactive = _make_record(
        "old_inactive",
        salience=0.20,
        valid_from=now - timedelta(days=30),
        invalid_at=now - timedelta(days=5),
    )
    assert scorer.should_compact(old_inactive, now=now) is False


# ---------------------------------------------------------------------------
# 5-Level PrecedenceRanker & Tombstone Suppression tests (Sections 4.2 & 4.3)
# ---------------------------------------------------------------------------


def test_precedence_rank_of_all_five_levels() -> None:
    ranker = PrecedenceRanker()
    r1 = _make_record("r1", source=MemorySource.USER_MANUAL, tier=MemoryTier.LTM_DEEP)
    r2 = _make_record("r2", source=MemorySource.USER_CONFIRMED, tier=MemoryTier.STM_LIVE)
    r3 = _make_record("r3", source=MemorySource.USER_CONFIRMED, tier=MemoryTier.STM_JOURNAL)
    r4 = _make_record("r4", source=MemorySource.USER_CONFIRMED, tier=MemoryTier.LTM_CORE)
    r5_deep = _make_record("r5a", source=MemorySource.INFERRED, tier=MemoryTier.LTM_DEEP)
    r5_cold = _make_record("r5b", source=MemorySource.INFERRED, tier=MemoryTier.COLD_ARCHIVE)

    assert ranker.rank_of(r1) == 1
    assert ranker.rank_of(r2) == 2
    assert ranker.rank_of(r3) == 3
    assert ranker.rank_of(r4) == 4
    assert ranker.rank_of(r5_deep) == 5
    assert ranker.rank_of(r5_cold) == 5


def test_precedence_resolves_conflicts_strictly_by_five_level_ladder() -> None:
    ranker = PrecedenceRanker()
    now = _utc(2026, 12, 13)

    r_deep = _make_record(
        "deep",
        topic="medication",
        tier=MemoryTier.LTM_DEEP,
        confidence=0.99,
        valid_from=now,
        text="Metformin 1000mg",
    )
    r_core = _make_record(
        "core",
        topic="medication",
        tier=MemoryTier.LTM_CORE,
        confidence=0.95,
        valid_from=now - timedelta(days=1),
        text="Metformin 500mg",
    )
    r_journal = _make_record(
        "journal",
        topic="medication",
        tier=MemoryTier.STM_JOURNAL,
        confidence=0.85,
        valid_from=now - timedelta(days=2),
        text="Metformin 500mg split",
    )
    r_live = _make_record(
        "live",
        topic="medication",
        tier=MemoryTier.STM_LIVE,
        confidence=0.80,
        valid_from=now - timedelta(days=3),
        text="Metformin 250mg spoken",
    )
    r_manual = _make_record(
        "manual",
        topic="medication",
        tier=MemoryTier.LTM_CORE,
        source=MemorySource.USER_MANUAL,
        confidence=1.0,
        valid_from=now - timedelta(days=10),
        text="Metformin 250mg nightly (manual)",
    )

    # All 5 compete on topic="medication": Rank 1 wins
    all_five = [r_deep, r_core, r_journal, r_live, r_manual]
    assert [r.record_id for r in ranker.resolve(all_five, now=now)] == ["manual"]
    # Without Rank 1, Rank 2 (STM_LIVE) beats Ranks 3, 4, 5
    assert [r.record_id for r in ranker.resolve([r_deep, r_core, r_journal, r_live], now=now)] == [
        "live"
    ]
    # Without Rank 1 & 2, Rank 3 (STM_JOURNAL) beats Ranks 4 & 5
    assert [r.record_id for r in ranker.resolve([r_deep, r_core, r_journal], now=now)] == [
        "journal"
    ]
    # Without Rank 1..3, Rank 4 (LTM_CORE) beats Rank 5
    assert [r.record_id for r in ranker.resolve([r_deep, r_core], now=now)] == ["core"]


def test_precedence_tombstones_override_map_and_supersedes_suppression() -> None:
    ranker = PrecedenceRanker()
    now = _utc(2026, 12, 13)

    old_med = _make_record(
        "med_old", topic="medication", tier=MemoryTier.LTM_DEEP, text="Metformin 500mg"
    )
    patched_med = _make_record(
        "med_patch",
        topic="medication",
        tier=MemoryTier.LTM_CORE,
        source=MemorySource.USER_MANUAL,
        confidence=1.0,
        supersedes="med_old",
        text="Metformin 250mg nightly",
    )
    deleted_allergy = _make_record(
        "allergy_del", topic="allergy", tier=MemoryTier.LTM_CORE, text="Peanuts"
    )
    superseded_diet = _make_record("diet_old", topic="diet", tier=MemoryTier.STM_LIVE, text="Vegan")
    new_diet = _make_record(
        "diet_new",
        topic="diet",
        tier=MemoryTier.STM_LIVE,
        supersedes="diet_old",
        text="Vegetarian",
    )
    expired_rec = _make_record(
        "ephem_exp",
        topic="errand",
        tier=MemoryTier.STM_JOURNAL,
        expires_at=now - timedelta(hours=1),
    )

    resolved = ranker.resolve(
        candidates=[old_med, deleted_allergy, superseded_diet, new_diet, expired_rec],
        tombstone_ids=frozenset({"allergy_del"}),
        override_map={"med_old": patched_med},
        now=now,
    )

    assert [r.record_id for r in resolved] == ["med_patch", "diet_new"]


def test_precedence_tombstoned_override_is_suppressed_and_tiebreakers_deterministic() -> None:
    ranker = PrecedenceRanker()
    now = _utc(2026, 12, 13)

    old_rec = _make_record("r_old", topic="travel", tier=MemoryTier.LTM_DEEP)
    override_rec = _make_record("r_ovr", topic="travel", source=MemorySource.USER_MANUAL)

    # Override itself is tombstoned -> neither old nor override survives
    assert (
        ranker.resolve(
            [old_rec],
            tombstone_ids=frozenset({"r_ovr"}),
            override_map={"r_old": override_rec},
            now=now,
        )
        == []
    )

    # Same rank tie-breakers: confidence -> valid_from -> updated_at -> record_id
    a = _make_record("a", topic="diet", tier=MemoryTier.STM_LIVE, confidence=0.80, valid_from=now)
    b = _make_record(
        "b",
        topic="diet",
        tier=MemoryTier.STM_LIVE,
        confidence=0.90,
        valid_from=now - timedelta(hours=1),
    )
    assert [r.record_id for r in ranker.resolve([a, b], now=now)] == ["b"]

    c = _make_record("c", topic="diet", tier=MemoryTier.STM_LIVE, confidence=0.90, valid_from=now)
    assert [r.record_id for r in ranker.resolve([b, c], now=now)] == ["c"]

    # Custom conflict key lets two facts with same topic coexist if entities differ
    med_a = _make_record(
        "m1", topic="medication", tier=MemoryTier.LTM_CORE, salience=0.9, text="Metformin"
    )
    med_b = _make_record(
        "m2", topic="medication", tier=MemoryTier.LTM_CORE, salience=0.8, text="Atorvastatin"
    )
    both = ranker.resolve(
        [med_b, med_a],
        conflict_key_fn=lambda r: (r.topic, r.record_id),
        now=now,
    )
    assert [r.record_id for r in both] == ["m1", "m2"]
