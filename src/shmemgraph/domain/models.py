"""Ring 1 pure domain models for SHmemgraph (zero I/O, zero external SDKs)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

type ExactKVValue = str | int | float | bool | None

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_snake_case(value: str) -> str:
    """Normalize an open topic or tag label into deterministic ``snake_case``."""
    cleaned = _NON_ALNUM_RE.sub("_", value.strip().lower()).strip("_")
    if not cleaned:
        raise ValueError("Label must contain at least one non-empty alphanumeric character.")
    return cleaned


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _normalize_tag_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in values:
        tag = normalize_snake_case(raw)
        if tag not in seen:
            seen.add(tag)
            normalized.append(tag)
    return normalized


class MemoryTier(StrEnum):
    """4-tier hybrid memory classes (Tier 0 live/journal through Tier 3 cold archive)."""

    STM_LIVE = "stm_live"
    STM_JOURNAL = "stm_journal"
    LTM_CORE = "ltm_core"
    LTM_DEEP = "ltm_deep"
    COLD_ARCHIVE = "cold_archive"


class Sensitivity(StrEnum):
    """Security classification driving envelope encryption and vector indexing."""

    NORMAL = "normal"
    HIGH = "high"


class Durability(StrEnum):
    """Retention classification replacing hardcoded category TTL enums."""

    PERMANENT = "permanent"
    EVOLVING = "evolving"
    EPHEMERAL = "ephemeral"


class MemorySource(StrEnum):
    """Provenance of a memory fact, driving authority weight and precedence."""

    USER_MANUAL = "user_manual"
    USER_CONFIRMED = "user_confirmed"
    INFERRED = "inferred"


class MemoryOpType(StrEnum):
    """Single-pass consolidation diff operation types."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    INVALIDATE = "INVALIDATE"
    NOOP = "NOOP"


class OverrideOp(StrEnum):
    """Chart 5 manual REST CRUD operation types."""

    POST = "POST"
    PATCH = "PATCH"
    DELETE = "DELETE"


class PolicyTraits(BaseModel):
    """Orthogonal policy traits decoupled from open semantic topics/tags."""

    model_config = ConfigDict(frozen=True)

    sensitivity: Sensitivity = Sensitivity.NORMAL
    durability: Durability = Durability.EVOLVING
    safety_critical: bool = False
    needs_review: bool = False


class ByteRangePointer(BaseModel):
    """Pointer to a compressed/encrypted narrative slice in a cold cortex archive."""

    model_config = ConfigDict(frozen=True)

    blob_uri: str = Field(min_length=1)
    offset: int = Field(ge=0)
    length: int = Field(gt=0)
    checksum_sha256: str | None = None


class MemoryRecord(BaseModel):
    """Canonical bi-temporal memory record with open taxonomy and lossless exact_kv."""

    record_id: str = Field(min_length=1)
    uid: str = Field(min_length=1)
    text: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    exact_kv: dict[str, ExactKVValue] = Field(default_factory=dict)

    tier: MemoryTier = MemoryTier.STM_LIVE
    policy: PolicyTraits = Field(default_factory=PolicyTraits)
    source: MemorySource = MemorySource.INFERRED

    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    salience: float = Field(default=0.5, ge=0.0, le=1.0)
    recall_count: int = Field(default=0, ge=0)
    pinned: bool = False

    created_at: datetime
    updated_at: datetime
    valid_from: datetime
    invalid_at: datetime | None = None
    expires_at: datetime | None = None
    superseded_by: str | None = None
    supersedes: str | None = None

    @field_validator("topic")
    @classmethod
    def _validate_topic(cls, value: str) -> str:
        return normalize_snake_case(value)

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, values: list[str]) -> list[str]:
        return _normalize_tag_list(values)

    @field_validator("created_at", "updated_at", "valid_from")
    @classmethod
    def _validate_required_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @field_validator("invalid_at", "expires_at")
    @classmethod
    def _validate_optional_utc(cls, value: datetime | None) -> datetime | None:
        return _ensure_utc(value) if value is not None else None

    def is_active(self, at: datetime | None = None) -> bool:
        """Return True iff the record is valid, not superseded, and not expired at ``at``."""
        if self.invalid_at is not None or self.superseded_by is not None:
            return False
        if self.expires_at is not None:
            check_time = _ensure_utc(at) if at is not None else datetime.now(tz=UTC)
            if self.expires_at <= check_time:
                return False
        return True


class MemoryEngram(BaseModel):
    """Tier 2 Hippocampal Vault record pairing <=15-word gist with lossless exact_kv."""

    record_id: str = Field(min_length=1)
    uid: str = Field(min_length=1)
    gist: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    exact_kv: dict[str, ExactKVValue] = Field(default_factory=dict)

    policy: PolicyTraits
    source: MemorySource
    salience: float = Field(ge=0.0, le=1.0)
    recall_count: int = Field(default=0, ge=0)

    valid_from: datetime
    invalid_at: datetime | None = None
    archive_pointer: ByteRangePointer | None = None

    @field_validator("gist")
    @classmethod
    def _validate_gist_word_count(cls, value: str) -> str:
        words = value.split()
        if len(words) > 15:
            raise ValueError(f"Engram gist must be <= 15 words (got {len(words)}).")
        return " ".join(words)

    @field_validator("topic")
    @classmethod
    def _validate_topic(cls, value: str) -> str:
        return normalize_snake_case(value)

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, values: list[str]) -> list[str]:
        return _normalize_tag_list(values)

    @field_validator("valid_from")
    @classmethod
    def _validate_valid_from(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @field_validator("invalid_at")
    @classmethod
    def _validate_invalid_at(cls, value: datetime | None) -> datetime | None:
        return _ensure_utc(value) if value is not None else None


class EpisodicSummary(BaseModel):
    """Post-session episodic summary (always envelope-encrypted per Chart 4)."""

    summary_id: str = Field(min_length=1)
    uid: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    bullets: list[str] = Field(min_length=1, max_length=6)
    topics: list[str] = Field(default_factory=list)
    created_at: datetime
    sensitivity: Sensitivity = Sensitivity.HIGH

    @field_validator("topics")
    @classmethod
    def _validate_topics(cls, values: list[str]) -> list[str]:
        return _normalize_tag_list(values)

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class TurnEvent(BaseModel):
    """Immutable live multimodal turn event pushed onto Shadow Brain queues."""

    model_config = ConfigDict(frozen=True)

    session_id: str = Field(min_length=1)
    uid: str = Field(min_length=1)
    turn_id: int = Field(ge=0)
    partial_text: str = ""
    user_text: str = ""
    assistant_text: str = ""
    is_final: bool = False
    timestamp_ms: int = Field(ge=0)


class MemoryOp(BaseModel):
    """Single-pass consolidation diff operation."""

    op: MemoryOpType
    target_record_id: str | None = None
    record: MemoryRecord | None = None
    reason: str = ""

    @model_validator(mode="after")
    def _validate_op_invariants(self) -> Self:
        if self.op == MemoryOpType.ADD and self.record is None:
            raise ValueError("MemoryOp ADD requires record.")
        if self.op == MemoryOpType.UPDATE and (
            self.target_record_id is None or self.record is None
        ):
            raise ValueError("MemoryOp UPDATE requires target_record_id and record.")
        if self.op == MemoryOpType.INVALIDATE and self.target_record_id is None:
            raise ValueError("MemoryOp INVALIDATE requires target_record_id.")
        return self
