"""Ring 1 pure salience scoring and 5-level deterministic precedence ranking."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from shmemgraph.domain.models import MemoryRecord, MemorySource, MemoryTier


class DomainStakes(StrEnum):
    """Domain stakes factor K for nightly Sleep Consolidation salience scoring."""

    HIGH = "high"      # Safety-critical, medical, accessibility -> 1.0
    MEDIUM = "medium"  # Relationships, work, milestones -> 0.70
    LOW = "low"        # Casual routine -> 0.25


_AUTHORITY_WEIGHT: dict[MemorySource, float] = {
    MemorySource.USER_MANUAL: 1.0,
    MemorySource.USER_CONFIRMED: 0.85,
    MemorySource.INFERRED: 0.50,
}

_STAKES_WEIGHT: dict[DomainStakes, float] = {
    DomainStakes.HIGH: 1.0,
    DomainStakes.MEDIUM: 0.70,
    DomainStakes.LOW: 0.25,
}

_TIER_RANK: dict[MemoryTier, int] = {
    MemoryTier.STM_LIVE: 2,
    MemoryTier.STM_JOURNAL: 3,
    MemoryTier.LTM_CORE: 4,
    MemoryTier.LTM_DEEP: 5,
    MemoryTier.COLD_ARCHIVE: 5,
}


class SalienceInputs(BaseModel):
    """Inputs to the deterministic Sleep Consolidation salience equation."""

    model_config = ConfigDict(frozen=True)

    source: MemorySource
    stakes: DomainStakes
    is_state_change: bool
    recall_count: int = Field(default=0, ge=0)
    pinned: bool = False
    safety_critical: bool = False
    needs_review: bool = False


class SalienceScorer:
    """Computes deterministic salience S in [0, 1] and compaction eligibility.

    Formula (Section 4.1):
        S = min(1.0, 0.35*A + 0.30*K + 0.20*N + 0.15 * ln(1 + R) / 3)
    """

    def is_hard_floor_protected(
        self,
        *,
        source: MemorySource,
        pinned: bool,
        safety_critical: bool,
        needs_review: bool,
    ) -> bool:
        """Return True if the memory locks at S=1.0 and must never compact."""
        return (
            source == MemorySource.USER_MANUAL
            or pinned
            or (safety_critical and not needs_review)
        )

    def score(self, inputs: SalienceInputs) -> float:
        """Compute salience S in [0.0, 1.0] with hard-floor lock."""
        if self.is_hard_floor_protected(
            source=inputs.source,
            pinned=inputs.pinned,
            safety_critical=inputs.safety_critical,
            needs_review=inputs.needs_review,
        ):
            return 1.0

        authority = _AUTHORITY_WEIGHT[inputs.source]
        stakes = 1.0 if inputs.safety_critical else _STAKES_WEIGHT[inputs.stakes]
        novelty = 1.0 if inputs.is_state_change else 0.20
        recall_term = math.log(1.0 + inputs.recall_count) / 3.0

        raw = 0.35 * authority + 0.30 * stakes + 0.20 * novelty + 0.15 * recall_term
        return min(1.0, raw)

    def should_compact(
        self,
        record: MemoryRecord,
        *,
        now: datetime,
        exact_stm_window_days: int = 14,
        compaction_salience_threshold: float = 0.65,
    ) -> bool:
        """Return True iff an active record is eligible for nightly compaction."""
        if not record.is_active(at=now):
            return False
        if self.is_hard_floor_protected(
            source=record.source,
            pinned=record.pinned,
            safety_critical=record.policy.safety_critical,
            needs_review=record.policy.needs_review,
        ):
            return False
        cutoff = now.astimezone(UTC) - timedelta(days=exact_stm_window_days)
        if record.valid_from > cutoff:
            return False
        return record.salience < compaction_salience_threshold


class PrecedenceRanker:
    """5-level deterministic conflict resolver with tombstone & override suppression.

    Precedence Ladder (Section 4.3):
        Rank 1: Manual User Edit / Tombstone (source == USER_MANUAL)
        Rank 2: Live Session STM (tier == STM_LIVE)
        Rank 3: 14-Day Exact STM Journal (tier == STM_JOURNAL)
        Rank 4: Compiled LTM Core (tier == LTM_CORE)
        Rank 5: 10-Year Hippocampal Vault / Cold Cortex Archive (LTM_DEEP / COLD_ARCHIVE)
    """

    def rank_of(self, record: MemoryRecord) -> int:
        """Return integer precedence rank in 1..5 (lower number = higher priority)."""
        if record.source == MemorySource.USER_MANUAL:
            return 1
        return _TIER_RANK[record.tier]

    def resolve(
        self,
        candidates: Sequence[MemoryRecord],
        *,
        tombstone_ids: frozenset[str] = frozenset(),
        override_map: Mapping[str, MemoryRecord] | None = None,
        conflict_key_fn: Callable[[MemoryRecord], Hashable] | None = None,
        now: datetime | None = None,
    ) -> list[MemoryRecord]:
        """Filter tombstones/inactive records, apply overrides, and resolve conflicts."""
        overrides = override_map or {}
        key_fn: Callable[[MemoryRecord], Hashable] = conflict_key_fn or (lambda r: r.topic)

        # Step 1: Apply LSM-tree tombstones, overrides, and active check.
        surviving_by_id: dict[str, MemoryRecord] = {}
        for candidate in candidates:
            effective = overrides.get(candidate.record_id, candidate)
            if (
                candidate.record_id in tombstone_ids
                or effective.record_id in tombstone_ids
                or not effective.is_active(at=now)
            ):
                continue
            surviving_by_id[effective.record_id] = effective

        # Step 2: Suppress any record explicitly superseded by a surviving record.
        superseded_ids = {
            rec.supersedes for rec in surviving_by_id.values() if rec.supersedes is not None
        }
        active_records = [
            rec for rec_id, rec in surviving_by_id.items() if rec_id not in superseded_ids
        ]

        # Step 3: Resolve conflicts deterministically per conflict key.
        winners: dict[Hashable, MemoryRecord] = {}
        for rec in active_records:
            key = key_fn(rec)
            incumbent = winners.get(key)
            if incumbent is None or self._beats(rec, incumbent):
                winners[key] = rec

        # Step 4: Return deterministically ordered winners.
        return sorted(
            winners.values(),
            key=lambda r: (
                self.rank_of(r),
                -r.salience,
                -r.valid_from.timestamp(),
                r.record_id,
            ),
        )

    def _beats(self, challenger: MemoryRecord, incumbent: MemoryRecord) -> bool:
        """Return True iff challenger strictly outranks incumbent."""
        challenger_key = (
            -self.rank_of(challenger),
            challenger.confidence,
            challenger.valid_from.timestamp(),
            challenger.updated_at.timestamp(),
            challenger.record_id,
        )
        incumbent_key = (
            -self.rank_of(incumbent),
            incumbent.confidence,
            incumbent.valid_from.timestamp(),
            incumbent.updated_at.timestamp(),
            incumbent.record_id,
        )
        return challenger_key > incumbent_key
