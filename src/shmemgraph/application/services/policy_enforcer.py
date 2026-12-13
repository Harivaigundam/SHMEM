"""Ring 2 PolicyEnforcer: fail-closed encryption guardrails & safety confidence gates."""

from __future__ import annotations

from datetime import timedelta

from shmemgraph.application.config import PolicyGuardrailsConfig
from shmemgraph.domain.models import (
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)


class PolicyEnforcer:
    """Enforces fail-closed YAML policy guardrails on every MemoryRecord."""

    def __init__(self, guardrails: PolicyGuardrailsConfig) -> None:
        self._guardrails = guardrails
        self._high_sensitivity_tags: frozenset[str] = frozenset(
            guardrails.force_high_sensitivity_tags
        )

    def enforce(self, record: MemoryRecord) -> MemoryRecord:
        """Return a new MemoryRecord with fail-closed sensitivity, pinning, and TTL applied."""
        sensitivity = record.policy.sensitivity
        safety_critical = record.policy.safety_critical
        needs_review = record.policy.needs_review
        confidence = record.confidence
        salience = record.salience
        pinned = record.pinned
        tier = record.tier
        expires_at = record.expires_at

        # 1. Fail-closed High Sensitivity Guardrail (tags, topic, or safety_critical).
        if (
            safety_critical
            or record.topic in self._high_sensitivity_tags
            or any(tag in self._high_sensitivity_tags for tag in record.tags)
        ):
            sensitivity = Sensitivity.HIGH

        # 2. Manual user authority always locks confidence=1.0, salience=1.0, clears review.
        is_manual = record.source == MemorySource.USER_MANUAL
        if is_manual:
            confidence = 1.0
            salience = 1.0
            needs_review = False

        # 3. Safety-critical confidence verification gate (default 0.90).
        if safety_critical:
            if not is_manual and confidence < self._guardrails.safety_critical_min_confidence:
                needs_review = True
                pinned = False
                if tier == MemoryTier.LTM_CORE:
                    tier = MemoryTier.LTM_DEEP
            else:
                needs_review = False
                pinned = True
                tier = MemoryTier.LTM_CORE
                salience = 1.0

        # 4. Durability-driven default TTL (never overrides explicit expires_at or protected facts).
        if expires_at is None and not pinned and not is_manual and not safety_critical:
            default_ttl_days = self._guardrails.durability_default_ttl_days.get(
                record.policy.durability
            )
            if default_ttl_days is not None:
                expires_at = record.valid_from + timedelta(days=default_ttl_days)

        updated_policy = PolicyTraits(
            sensitivity=sensitivity,
            durability=record.policy.durability,
            safety_critical=safety_critical,
            needs_review=needs_review,
        )
        return record.model_copy(
            update={
                "policy": updated_policy,
                "confidence": confidence,
                "salience": salience,
                "pinned": pinned,
                "tier": tier,
                "expires_at": expires_at,
            }
        )

    def requires_encryption(self, record: MemoryRecord) -> bool:
        """Return True iff the record must be envelope-encrypted before storage."""
        return record.policy.sensitivity == Sensitivity.HIGH

    def can_embed(self, record: MemoryRecord) -> bool:
        """Return True iff the record is permitted to be vector-embedded (NORMAL only)."""
        return record.policy.sensitivity == Sensitivity.NORMAL
