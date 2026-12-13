"""Unit tests for Ring 2 PolicyEnforcer (Phase 3 Verification Gate)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from shmemgraph.application.config import MemoryConfig
from shmemgraph.application.services.policy_enforcer import PolicyEnforcer
from shmemgraph.domain.models import (
    Durability,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _record(
    *,
    topic: str = "routine",
    tags: list[str] | None = None,
    sensitivity: Sensitivity = Sensitivity.NORMAL,
    durability: Durability = Durability.EVOLVING,
    safety_critical: bool = False,
    confidence: float = 0.85,
    source: MemorySource = MemorySource.INFERRED,
    tier: MemoryTier = MemoryTier.STM_LIVE,
    pinned: bool = False,
    expires_at: datetime | None = None,
) -> MemoryRecord:
    ts = _utc(2026, 12, 13)
    return MemoryRecord(
        record_id="rec_1",
        uid="u1",
        text="Sample fact",
        topic=topic,
        tags=tags if tags is not None else [topic],
        tier=tier,
        policy=PolicyTraits(
            sensitivity=sensitivity,
            durability=durability,
            safety_critical=safety_critical,
        ),
        source=source,
        confidence=confidence,
        pinned=pinned,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
        expires_at=expires_at,
    )


def test_gate_llm_normal_sensitivity_with_allergy_tag_upgrades_to_high() -> None:
    enforcer = PolicyEnforcer(MemoryConfig().policy_guardrails)
    llm_output = _record(
        topic="food_reaction",
        tags=["diet", "allergy"],
        sensitivity=Sensitivity.NORMAL,
    )

    enforced = enforcer.enforce(llm_output)
    assert enforced.policy.sensitivity == Sensitivity.HIGH
    assert enforcer.requires_encryption(enforced) is True
    assert enforcer.can_embed(enforced) is False


def test_topic_matching_guardrail_also_upgrades_to_high_sensitivity() -> None:
    enforcer = PolicyEnforcer(MemoryConfig().policy_guardrails)
    llm_output = _record(
        topic="finance",
        tags=["budget_note"],
        sensitivity=Sensitivity.NORMAL,
    )

    enforced = enforcer.enforce(llm_output)
    assert enforced.policy.sensitivity == Sensitivity.HIGH
    assert enforcer.can_embed(enforced) is False


def test_normal_unprotected_memory_remains_normal_and_embeddable() -> None:
    enforcer = PolicyEnforcer(MemoryConfig().policy_guardrails)
    rec = _record(topic="travel", tags=["travel", "mysore"], sensitivity=Sensitivity.NORMAL)

    enforced = enforcer.enforce(rec)
    assert enforced.policy.sensitivity == Sensitivity.NORMAL
    assert enforcer.requires_encryption(enforced) is False
    assert enforcer.can_embed(enforced) is True


def test_gate_safety_critical_below_090_sets_needs_review_and_blocks_core_lock() -> None:
    enforcer = PolicyEnforcer(MemoryConfig().policy_guardrails)
    rec = _record(
        topic="drug_reaction",
        tags=["reaction"],
        sensitivity=Sensitivity.NORMAL,
        safety_critical=True,
        confidence=0.89,
        tier=MemoryTier.LTM_CORE,
        pinned=True,
    )

    enforced = enforcer.enforce(rec)
    assert enforced.policy.sensitivity == Sensitivity.HIGH
    assert enforced.policy.needs_review is True
    assert enforced.pinned is False
    assert enforced.tier == MemoryTier.LTM_DEEP


def test_safety_critical_at_or_above_090_pins_to_ltm_core_with_salience_one() -> None:
    enforcer = PolicyEnforcer(MemoryConfig().policy_guardrails)
    rec = _record(
        topic="drug_allergy",
        tags=["allergy"],
        safety_critical=True,
        confidence=0.90,
        tier=MemoryTier.STM_LIVE,
    )

    enforced = enforcer.enforce(rec)
    assert enforced.policy.sensitivity == Sensitivity.HIGH
    assert enforced.policy.needs_review is False
    assert enforced.pinned is True
    assert enforced.tier == MemoryTier.LTM_CORE
    assert enforced.salience == 1.0


def test_user_manual_authority_locks_confidence_and_salience_and_clears_review() -> None:
    enforcer = PolicyEnforcer(MemoryConfig().policy_guardrails)
    rec = _record(
        topic="medication",
        tags=["medication"],
        safety_critical=True,
        confidence=0.50,
        source=MemorySource.USER_MANUAL,
        tier=MemoryTier.STM_LIVE,
    )

    enforced = enforcer.enforce(rec)
    assert enforced.confidence == 1.0
    assert enforced.salience == 1.0
    assert enforced.policy.needs_review is False
    assert enforced.policy.sensitivity == Sensitivity.HIGH
    assert enforced.pinned is True
    assert enforced.tier == MemoryTier.LTM_CORE


def test_durability_default_ttl_applied_only_to_ephemeral_unprotected_records() -> None:
    enforcer = PolicyEnforcer(MemoryConfig().policy_guardrails)

    ephemeral = _record(topic="errand", tags=["routine"], durability=Durability.EPHEMERAL)
    enforced_ephem = enforcer.enforce(ephemeral)
    assert enforced_ephem.expires_at == ephemeral.valid_from + timedelta(days=14)

    # Explicit expires_at is preserved
    custom_exp = ephemeral.valid_from + timedelta(days=3)
    with_custom = _record(
        topic="errand", tags=["routine"], durability=Durability.EPHEMERAL, expires_at=custom_exp
    )
    assert enforcer.enforce(with_custom).expires_at == custom_exp

    # Manual / pinned / safety_critical / permanent do NOT get auto-TTL
    manual_ephem = _record(
        topic="errand",
        tags=["routine"],
        durability=Durability.EPHEMERAL,
        source=MemorySource.USER_MANUAL,
    )
    assert enforcer.enforce(manual_ephem).expires_at is None

    permanent = _record(topic="profile", tags=["work"], durability=Durability.PERMANENT)
    assert enforcer.enforce(permanent).expires_at is None
