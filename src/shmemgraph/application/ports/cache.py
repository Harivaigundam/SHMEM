"""Ring 2 segregated cache & live invalidation ports (Chart 5 & Chart 6)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from shmemgraph.domain.models import MemoryRecord, OverrideOp


class CoreSnapshot(BaseModel):
    """Versioned compiled LTM Core text returned by CoreCache."""

    model_config = ConfigDict(frozen=True)

    core_text: str
    ctx_version: int = Field(ge=0)


class StmCheckpoint(BaseModel):
    """Live session STM checkpoint for cross-server reconnect recovery (Chart 6 R2/R3)."""

    model_config = ConfigDict(frozen=True)

    session_id: str = Field(min_length=1)
    uid: str = Field(min_length=1)
    last_turns: list[str] = Field(default_factory=list)
    stm_records: list[MemoryRecord] = Field(default_factory=list)
    injected_ids: list[str] = Field(default_factory=list)
    updated_at_ms: int = Field(ge=0)


class InvalidationEvent(BaseModel):
    """200-byte control event broadcast on Chart 5 manual CRUD edits."""

    model_config = ConfigDict(frozen=True)

    uid: str = Field(min_length=1)
    ctx_version: int = Field(ge=0)
    op: OverrideOp
    record_id: str = Field(min_length=1)
    updated_record: MemoryRecord | None = None


@runtime_checkable
class CoreCache(Protocol):
    """Hot cache for compiled LTM Core (Redis MGET / atomic MULTI-EXEC publish)."""

    async def get_core(self, uid: str) -> CoreSnapshot | None:
        """Fetch cached ``core_ctx`` and ``ctx_version``, or ``None`` on miss/timeout."""
        ...

    async def publish_core(
        self,
        uid: str,
        core_text: str,
        *,
        ttl_seconds: int = 86400,
    ) -> int:
        """Atomically increment ``ctx_version``, store ``core_ctx``, and return new version."""
        ...

    async def delete_core(self, uid: str) -> None:
        """Evict cached LTM Core for ``uid`` (Forget All)."""
        ...


@runtime_checkable
class CheckpointCache(Protocol):
    """Session-scoped live STM checkpoint cache (written only on STM write or 30 s timer)."""

    async def save_stm_ckpt(
        self,
        checkpoint: StmCheckpoint,
        *,
        ttl_seconds: int = 900,
    ) -> None:
        """Persist a session STM checkpoint with TTL."""
        ...

    async def get_stm_ckpt(self, session_id: str) -> StmCheckpoint | None:
        """Load a session STM checkpoint on reconnect, or ``None`` if absent."""
        ...

    async def delete_stm_ckpt(self, session_id: str) -> None:
        """Delete a session STM checkpoint."""
        ...


@runtime_checkable
class InvalidationBus(Protocol):
    """Pub/Sub control bus delivering live Chart 5 overrides to active sessions."""

    async def publish_invalidation(self, event: InvalidationEvent) -> None:
        """Broadcast an invalidation event for ``event.uid``."""
        ...

    def subscribe_invalidations(self, uid: str) -> AsyncIterator[InvalidationEvent]:
        """Yield live invalidation events for ``uid``."""
        ...
