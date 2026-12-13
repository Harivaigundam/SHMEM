"""Ring 3 local SQLite storage adapters & local filesystem v2 VaultBlobStore."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from shmemgraph.domain.models import (
    EpisodicSummary,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemoryTier,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memory_records (
    uid TEXT NOT NULL,
    record_id TEXT NOT NULL,
    tier TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    invalid_at TEXT,
    superseded_by TEXT,
    expires_at TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (uid, record_id)
);
CREATE INDEX IF NOT EXISTS idx_records_uid_tier ON memory_records (uid, tier);

CREATE TABLE IF NOT EXISTS episodic_summaries (
    uid TEXT NOT NULL,
    summary_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (uid, summary_id)
);
CREATE INDEX IF NOT EXISTS idx_summaries_uid_created ON episodic_summaries (uid, created_at);
"""


def _open_sqlite(db_path: str | Path) -> sqlite3.Connection:
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(_SCHEMA_SQL)
    conn.commit()
    return conn


class SQLiteRecordStore:
    """Local SQLite implementation of the Ring 2 RecordStore port."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._conn = _open_sqlite(db_path)

    def close(self) -> None:
        self._conn.close()

    async def list_records(
        self,
        uid: str,
        *,
        tiers: Sequence[MemoryTier] | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        sql = "SELECT payload_json FROM memory_records WHERE uid = ?"
        params: list[str] = [uid]
        if tiers is not None:
            placeholders = ",".join("?" for _ in tiers)
            sql += f" AND tier IN ({placeholders})"
            params.extend(t.value for t in tiers)
        if active_only:
            sql += " AND invalid_at IS NULL AND superseded_by IS NULL"

        rows = self._conn.execute(sql, params).fetchall()
        now = datetime.now(tz=UTC)
        results: list[MemoryRecord] = []
        for (payload,) in rows:
            rec = MemoryRecord.model_validate_json(payload)
            if active_only and not rec.is_active(at=now):
                continue
            results.append(rec)
        return results

    async def get_record(self, uid: str, record_id: str) -> MemoryRecord | None:
        row = self._conn.execute(
            "SELECT payload_json FROM memory_records WHERE uid = ? AND record_id = ?",
            (uid, record_id),
        ).fetchone()
        if row is None:
            return None
        return MemoryRecord.model_validate_json(row[0])

    async def upsert_record(self, record: MemoryRecord) -> None:
        with self._conn:
            self._upsert_in_tx(record)

    async def commit_consolidation_batch(
        self,
        uid: str,
        ops: Sequence[MemoryOp],
        summary: EpisodicSummary | None = None,
    ) -> None:
        now = datetime.now(tz=UTC)
        with self._conn:
            for op in ops:
                if op.op == MemoryOpType.ADD and op.record is not None:
                    self._upsert_in_tx(op.record)
                elif (
                    op.op == MemoryOpType.UPDATE
                    and op.record is not None
                    and op.target_record_id is not None
                ):
                    row = self._conn.execute(
                        "SELECT payload_json FROM memory_records WHERE uid = ? AND record_id = ?",
                        (uid, op.target_record_id),
                    ).fetchone()
                    if row is not None:
                        old = MemoryRecord.model_validate_json(row[0])
                        updated_old = old.model_copy(
                            update={"superseded_by": op.record.record_id, "updated_at": now}
                        )
                        self._upsert_in_tx(updated_old)
                    self._upsert_in_tx(op.record)
                elif op.op == MemoryOpType.INVALIDATE and op.target_record_id is not None:
                    row = self._conn.execute(
                        "SELECT payload_json FROM memory_records WHERE uid = ? AND record_id = ?",
                        (uid, op.target_record_id),
                    ).fetchone()
                    if row is not None:
                        old = MemoryRecord.model_validate_json(row[0])
                        invalidated = old.model_copy(update={"invalid_at": now, "updated_at": now})
                        self._upsert_in_tx(invalidated)

            if summary is not None:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO episodic_summaries
                        (uid, summary_id, created_at, payload_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        summary.uid,
                        summary.summary_id,
                        summary.created_at.isoformat(),
                        summary.model_dump_json(),
                    ),
                )

    async def delete_user_records(self, uid: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM memory_records WHERE uid = ?", (uid,))

    def _upsert_in_tx(self, record: MemoryRecord) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO memory_records
                (uid, record_id, tier, valid_from, invalid_at, superseded_by, expires_at,
                 payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.uid,
                record.record_id,
                record.tier.value,
                record.valid_from.isoformat(),
                record.invalid_at.isoformat() if record.invalid_at else None,
                record.superseded_by,
                record.expires_at.isoformat() if record.expires_at else None,
                record.model_dump_json(),
            ),
        )


class SQLiteSummaryStore:
    """Local SQLite implementation of the Ring 2 SummaryStore port."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._conn = _open_sqlite(db_path)

    def close(self) -> None:
        self._conn.close()

    async def list_recent_summaries(self, uid: str, *, days: int = 7) -> list[EpisodicSummary]:
        cutoff = (datetime.now(tz=UTC) - timedelta(days=days)).isoformat()
        rows = self._conn.execute(
            """
            SELECT payload_json FROM episodic_summaries
            WHERE uid = ? AND created_at >= ?
            ORDER BY created_at DESC
            """,
            (uid, cutoff),
        ).fetchall()
        return [EpisodicSummary.model_validate_json(row[0]) for row in rows]

    async def save_summary(self, summary: EpisodicSummary) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO episodic_summaries
                    (uid, summary_id, created_at, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    summary.uid,
                    summary.summary_id,
                    summary.created_at.isoformat(),
                    summary.model_dump_json(),
                ),
            )

    async def delete_user_summaries(self, uid: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM episodic_summaries WHERE uid = ?", (uid,))


class LocalVaultBlobStore:
    """Local filesystem implementation of the v2 VaultBlobStore port."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def _user_dir(self, uid: str) -> Path:
        safe_uid = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in uid)
        path = self._root / safe_uid
        path.mkdir(parents=True, exist_ok=True)
        return path

    async def get_vault_blob(self, uid: str) -> tuple[bytes, int] | None:
        udir = self._user_dir(uid)
        blob_path = udir / "hippocampus.vault"
        ver_path = udir / "hippocampus.version"
        if not blob_path.is_file() or not ver_path.is_file():
            return None
        return blob_path.read_bytes(), int(ver_path.read_text(encoding="utf-8").strip())

    async def put_vault_blob(self, uid: str, payload: bytes, version: int) -> None:
        udir = self._user_dir(uid)
        (udir / "hippocampus.vault").write_bytes(payload)
        (udir / "hippocampus.version").write_text(str(version), encoding="utf-8")

    async def read_archive_range(self, uid: str, *, offset: int, length: int) -> bytes:
        archive = self._user_dir(uid) / "cortex.archive"
        if not archive.is_file():
            return b""
        with archive.open("rb") as fh:
            fh.seek(offset)
            return fh.read(length)

    async def append_archive(self, uid: str, chunk: bytes) -> tuple[int, int]:
        archive = self._user_dir(uid) / "cortex.archive"
        with archive.open("ab") as fh:
            offset = fh.tell()
            fh.write(chunk)
        return offset, len(chunk)

    async def delete_user_blobs(self, uid: str) -> None:
        udir = self._user_dir(uid)
        for name in ("hippocampus.vault", "hippocampus.version", "cortex.archive"):
            p = udir / name
            if p.is_file():
                p.unlink()
