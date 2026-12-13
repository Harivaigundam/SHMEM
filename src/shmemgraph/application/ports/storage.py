"""Ring 2 segregated storage ports (RecordStore, SummaryStore, v2 VaultBlobStore)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from shmemgraph.domain.models import EpisodicSummary, MemoryOp, MemoryRecord, MemoryTier


@runtime_checkable
class RecordStore(Protocol):
    """Durable store for bi-temporal MemoryRecord documents (e.g., Firestore, SQLite)."""

    async def list_records(
        self,
        uid: str,
        *,
        tiers: Sequence[MemoryTier] | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        """List records for ``uid``, optionally filtered by tier and active status."""
        ...

    async def get_record(self, uid: str, record_id: str) -> MemoryRecord | None:
        """Fetch a single record by ``uid`` and ``record_id``."""
        ...

    async def upsert_record(self, record: MemoryRecord) -> None:
        """Insert or replace a single record."""
        ...

    async def commit_consolidation_batch(
        self,
        uid: str,
        ops: Sequence[MemoryOp],
        summary: EpisodicSummary | None = None,
    ) -> None:
        """Atomically apply post-session consolidation ops and optional episodic summary."""
        ...

    async def delete_user_records(self, uid: str) -> None:
        """Delete all stored records belonging to ``uid`` (Forget All async purge)."""
        ...


@runtime_checkable
class SummaryStore(Protocol):
    """Durable store for encrypted post-session EpisodicSummary records."""

    async def list_recent_summaries(self, uid: str, *, days: int = 7) -> list[EpisodicSummary]:
        """Return recent episodic summaries within the last ``days`` days."""
        ...

    async def save_summary(self, summary: EpisodicSummary) -> None:
        """Persist an episodic summary."""
        ...

    async def delete_user_summaries(self, uid: str) -> None:
        """Delete all episodic summaries belonging to ``uid``."""
        ...


@runtime_checkable
class VaultBlobStore(Protocol):
    """v2 forward-compatible object storage port for packed vaults and cold archives (GCS/R2)."""

    async def get_vault_blob(self, uid: str) -> tuple[bytes, int] | None:
        """Fetch encrypted ``hippocampus.vault`` bytes and its integer ``vault_version``."""
        ...

    async def put_vault_blob(self, uid: str, payload: bytes, version: int) -> None:
        """Store encrypted ``hippocampus.vault`` bytes at ``version``."""
        ...

    async def read_archive_range(self, uid: str, *, offset: int, length: int) -> bytes:
        """Perform an HTTP byte-range read against append-only ``cortex.archive``."""
        ...

    async def append_archive(self, uid: str, chunk: bytes) -> tuple[int, int]:
        """Append encrypted bytes to ``cortex.archive`` and return ``(offset, length)``."""
        ...

    async def delete_user_blobs(self, uid: str) -> None:
        """Delete all vault and cold archive objects belonging to ``uid``."""
        ...
