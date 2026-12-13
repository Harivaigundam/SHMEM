"""Ring 3 GCP Firestore adapters for RecordStore and SummaryStore."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from shmemgraph.domain.models import (
    EpisodicSummary,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemoryTier,
)

_BATCH_LIMIT = 450


def _create_default_firestore_client(project: str | None = None) -> Any:
    try:
        from google.cloud import firestore
    except ImportError as exc:  # pragma: no cover - when [gcp] extra absent
        raise ImportError(
            "Firestore adapters require google-cloud-firestore. "
            "Install with: pip install 'shmemgraph[gcp]'"
        ) from exc
    return firestore.AsyncClient(project=project)


class FirestoreRecordStore:
    """GCP Firestore AsyncClient implementation of Ring 2 RecordStore.

    Document layout: ``{root_collection}/{uid}/memory_records/{record_id}``.
    Uses 1 atomic WriteBatch per post-session consolidation (Chart 4).
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        project: str | None = None,
        root_collection: str = "users",
        subcollection: str = "memory_records",
        summaries_subcollection: str = "episodic_summaries",
    ) -> None:
        self._client = client if client is not None else _create_default_firestore_client(project)
        self._root = root_collection
        self._sub = subcollection
        self._summaries_sub = summaries_subcollection

    def _records_col(self, uid: str) -> Any:
        return self._client.collection(self._root).document(uid).collection(self._sub)

    def _summaries_col(self, uid: str) -> Any:
        return self._client.collection(self._root).document(uid).collection(self._summaries_sub)

    async def list_records(
        self,
        uid: str,
        *,
        tiers: Sequence[MemoryTier] | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        query = self._records_col(uid)
        if tiers is not None:
            tier_vals = [t.value for t in tiers]
            if len(tier_vals) == 1:
                query = query.where("tier", "==", tier_vals[0])
            else:
                query = query.where("tier", "in", tier_vals)
        if active_only:
            query = query.where("invalid_at", "==", None).where("superseded_by", "==", None)

        now = datetime.now(tz=UTC)
        results: list[MemoryRecord] = []
        async for snap in query.stream():
            data = snap.to_dict()
            if not data:
                continue
            rec = MemoryRecord.model_validate(data)
            if active_only and not rec.is_active(at=now):
                continue
            results.append(rec)
        return results

    async def get_record(self, uid: str, record_id: str) -> MemoryRecord | None:
        snap = await self._records_col(uid).document(record_id).get()
        if not snap.exists:
            return None
        data = snap.to_dict()
        return MemoryRecord.model_validate(data) if data else None

    async def upsert_record(self, record: MemoryRecord) -> None:
        doc_ref = self._records_col(record.uid).document(record.record_id)
        await doc_ref.set(record.model_dump(mode="json"))

    async def commit_consolidation_batch(
        self,
        uid: str,
        ops: Sequence[MemoryOp],
        summary: EpisodicSummary | None = None,
    ) -> None:
        """Apply all consolidation ops in 1 atomic Firestore WriteBatch."""
        now = datetime.now(tz=UTC)
        col = self._records_col(uid)
        batch = self._client.batch()
        pending_writes = 0

        async def _flush_if_needed() -> None:
            nonlocal batch, pending_writes
            if pending_writes >= _BATCH_LIMIT:
                await batch.commit()
                batch = self._client.batch()
                pending_writes = 0

        for op in ops:
            if op.op == MemoryOpType.ADD and op.record is not None:
                batch.set(col.document(op.record.record_id), op.record.model_dump(mode="json"))
                pending_writes += 1
                await _flush_if_needed()
            elif (
                op.op == MemoryOpType.UPDATE
                and op.record is not None
                and op.target_record_id is not None
            ):
                old_snap = await col.document(op.target_record_id).get()
                if old_snap.exists and (old_data := old_snap.to_dict()):
                    old_rec = MemoryRecord.model_validate(old_data)
                    superseded = old_rec.model_copy(
                        update={"superseded_by": op.record.record_id, "updated_at": now}
                    )
                    batch.set(
                        col.document(superseded.record_id), superseded.model_dump(mode="json")
                    )
                    pending_writes += 1
                batch.set(col.document(op.record.record_id), op.record.model_dump(mode="json"))
                pending_writes += 1
                await _flush_if_needed()
            elif op.op == MemoryOpType.INVALIDATE and op.target_record_id is not None:
                old_snap = await col.document(op.target_record_id).get()
                if old_snap.exists and (old_data := old_snap.to_dict()):
                    old_rec = MemoryRecord.model_validate(old_data)
                    invalidated = old_rec.model_copy(update={"invalid_at": now, "updated_at": now})
                    batch.set(
                        col.document(invalidated.record_id), invalidated.model_dump(mode="json")
                    )
                    pending_writes += 1
                    await _flush_if_needed()

        if summary is not None:
            batch.set(
                self._summaries_col(uid).document(summary.summary_id),
                summary.model_dump(mode="json"),
            )
            pending_writes += 1

        if pending_writes > 0:
            await batch.commit()

    async def delete_user_records(self, uid: str) -> None:
        col = self._records_col(uid)
        batch = self._client.batch()
        count = 0
        async for snap in col.stream():
            batch.delete(col.document(snap.id))
            count += 1
            if count >= _BATCH_LIMIT:
                await batch.commit()
                batch = self._client.batch()
                count = 0
        if count > 0:
            await batch.commit()


class FirestoreSummaryStore:
    """GCP Firestore AsyncClient implementation of Ring 2 SummaryStore."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        project: str | None = None,
        root_collection: str = "users",
        subcollection: str = "episodic_summaries",
    ) -> None:
        self._client = client if client is not None else _create_default_firestore_client(project)
        self._root = root_collection
        self._sub = subcollection

    def _col(self, uid: str) -> Any:
        return self._client.collection(self._root).document(uid).collection(self._sub)

    async def list_recent_summaries(self, uid: str, *, days: int = 7) -> list[EpisodicSummary]:
        cutoff_iso = (datetime.now(tz=UTC) - timedelta(days=days)).isoformat()
        query = self._col(uid).where("created_at", ">=", cutoff_iso)
        items: list[EpisodicSummary] = []
        async for snap in query.stream():
            data = snap.to_dict()
            if data:
                items.append(EpisodicSummary.model_validate(data))
        items.sort(key=lambda s: s.created_at, reverse=True)
        return items

    async def save_summary(self, summary: EpisodicSummary) -> None:
        await self._col(summary.uid).document(summary.summary_id).set(
            summary.model_dump(mode="json")
        )

    async def delete_user_summaries(self, uid: str) -> None:
        col = self._col(uid)
        batch = self._client.batch()
        count = 0
        async for snap in col.stream():
            batch.delete(col.document(snap.id))
            count += 1
            if count >= _BATCH_LIMIT:
                await batch.commit()
                batch = self._client.batch()
                count = 0
        if count > 0:
            await batch.commit()
