"""Shared Liskov Substitution contract assertions for storage ports.

Every RecordStore, SummaryStore, and VaultBlobStore adapter (local SQLite, GCP Firestore,
GCS/R2) must pass these exact assertions to guarantee SOLID Liskov Substitution.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from shmemgraph.application.ports import RecordStore, SummaryStore, VaultBlobStore
from shmemgraph.domain.models import (
    Durability,
    EpisodicSummary,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _make_record(
    record_id: str,
    uid: str,
    text: str,
    *,
    tier: MemoryTier = MemoryTier.LTM_DEEP,
    topic: str = "health",
    exact_kv: dict[str, str | int | float | bool | None] | None = None,
    invalid_at: datetime | None = None,
    superseded_by: str | None = None,
    valid_from: datetime | None = None,
) -> MemoryRecord:
    ts = valid_from or _utc(2026, 12, 13)
    return MemoryRecord(
        record_id=record_id,
        uid=uid,
        text=text,
        topic=topic,
        tags=[topic],
        exact_kv=exact_kv or {},
        tier=tier,
        policy=PolicyTraits(sensitivity=Sensitivity.HIGH, durability=Durability.PERMANENT),
        source=MemorySource.USER_CONFIRMED,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
        invalid_at=invalid_at,
        superseded_by=superseded_by,
    )


async def assert_record_store_contract(store: RecordStore) -> None:
    """Verify bi-temporal CRUD, tier filtering, user isolation, batch ops, and purge."""
    r_core = _make_record(
        "r_core",
        "u_alpha",
        "Allergic to Sulfamethoxazole",
        tier=MemoryTier.LTM_CORE,
        exact_kv={"drug": "Sulfamethoxazole", "year": 2018},
    )
    r_deep = _make_record(
        "r_deep",
        "u_alpha",
        "Metformin 500mg morning",
        tier=MemoryTier.LTM_DEEP,
        topic="medication",
        exact_kv={"dose_mg": 500},
    )
    r_other = _make_record("r_other", "u_beta", "Beta user private fact")

    await store.upsert_record(r_core)
    await store.upsert_record(r_deep)
    await store.upsert_record(r_other)

    # Exact fetch + exact_kv roundtrip
    fetched = await store.get_record("u_alpha", "r_core")
    assert fetched is not None
    assert fetched.exact_kv == {"drug": "Sulfamethoxazole", "year": 2018}
    # Cross-user isolation
    assert await store.get_record("u_alpha", "r_other") is None

    # Tier filter
    core_only = await store.list_records("u_alpha", tiers=[MemoryTier.LTM_CORE], active_only=True)
    assert [r.record_id for r in core_only] == ["r_core"]

    # Atomic consolidation batch: UPDATE (supersede old) + ADD + INVALIDATE
    r_med_new = _make_record(
        "r_med_new",
        "u_alpha",
        "Metformin 250mg nightly",
        tier=MemoryTier.LTM_CORE,
        topic="medication",
        exact_kv={"dose_mg": 250},
    )
    r_added = _make_record("r_added", "u_alpha", "Mysore train booked", topic="travel")
    await store.commit_consolidation_batch(
        "u_alpha",
        ops=[
            MemoryOp(op=MemoryOpType.UPDATE, target_record_id="r_deep", record=r_med_new),
            MemoryOp(op=MemoryOpType.ADD, record=r_added),
            MemoryOp(op=MemoryOpType.INVALIDATE, target_record_id="r_core"),
        ],
    )

    active_alpha = await store.list_records("u_alpha", active_only=True)
    assert sorted(r.record_id for r in active_alpha) == ["r_added", "r_med_new"]

    all_alpha = await store.list_records("u_alpha", active_only=False)
    assert len(all_alpha) == 4
    old_med = await store.get_record("u_alpha", "r_deep")
    assert old_med is not None and old_med.superseded_by == "r_med_new"
    old_core = await store.get_record("u_alpha", "r_core")
    assert old_core is not None and old_core.invalid_at is not None

    # Purge u_alpha without touching u_beta
    await store.delete_user_records("u_alpha")
    assert await store.list_records("u_alpha", active_only=False) == []
    assert len(await store.list_records("u_beta", active_only=True)) == 1


async def assert_summary_store_contract(store: SummaryStore) -> None:
    """Verify summary persistence, 7-day window filtering, isolation, and purge."""
    now = datetime.now(tz=UTC)
    s_recent = EpisodicSummary(
        summary_id="s1",
        uid="u_alpha",
        session_id="sess1",
        bullets=["Logged breakfast: idli and sambar"],
        topics=["diet"],
        created_at=now - timedelta(days=1),
    )
    s_old = EpisodicSummary(
        summary_id="s2",
        uid="u_alpha",
        session_id="sess0",
        bullets=["Old trip note"],
        topics=["travel"],
        created_at=now - timedelta(days=20),
    )
    s_beta = EpisodicSummary(
        summary_id="s3",
        uid="u_beta",
        session_id="sess_b",
        bullets=["Beta summary"],
        topics=["work"],
        created_at=now - timedelta(hours=2),
    )

    await store.save_summary(s_recent)
    await store.save_summary(s_old)
    await store.save_summary(s_beta)

    recent_alpha = await store.list_recent_summaries("u_alpha", days=7)
    assert [s.summary_id for s in recent_alpha] == ["s1"]

    await store.delete_user_summaries("u_alpha")
    assert await store.list_recent_summaries("u_alpha", days=30) == []
    assert len(await store.list_recent_summaries("u_beta", days=7)) == 1


async def assert_vault_blob_store_contract(store: VaultBlobStore) -> None:
    """Verify v2 packed vault blob versioning, append-only archive byte-range reads, and purge."""
    assert await store.get_vault_blob("u_alpha") is None

    await store.put_vault_blob("u_alpha", b"VAULT_V1_BYTES", version=1)
    loaded = await store.get_vault_blob("u_alpha")
    assert loaded == (b"VAULT_V1_BYTES", 1)

    off1, len1 = await store.append_archive("u_alpha", b"CHUNK_ONE_")
    off2, len2 = await store.append_archive("u_alpha", b"CHUNK_TWO!")
    assert (off1, len1) == (0, 10)
    assert (off2, len2) == (10, 10)

    assert await store.read_archive_range("u_alpha", offset=off1, length=len1) == b"CHUNK_ONE_"
    assert await store.read_archive_range("u_alpha", offset=off2, length=len2) == b"CHUNK_TWO!"

    await store.delete_user_blobs("u_alpha")
    assert await store.get_vault_blob("u_alpha") is None
