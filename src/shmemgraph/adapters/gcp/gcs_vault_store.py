"""Ring 3 GCP Cloud Storage v2 VaultBlobStore (packed vaults + HTTP Byte-Range archive)."""

from __future__ import annotations

import asyncio
from typing import Any


class GCSVaultBlobStore:
    """GCP Cloud Storage implementation of the v2 VaultBlobStore port.

    - ``users/{uid}/hippocampus.vault`` stores the packed encrypted Tier-2 vault
      with ``vault_version`` in object custom metadata.
    - ``users/{uid}/cortex.archive`` supports low-cost 1 KB HTTP ``Range`` reads.
    """

    def __init__(
        self,
        *,
        bucket: Any | None = None,
        bucket_name: str | None = None,
        project: str | None = None,
        prefix: str = "users",
    ) -> None:
        if bucket is None:  # pragma: no cover - real GCS SDK lazy import
            if not bucket_name:
                raise ValueError("GCSVaultBlobStore requires either 'bucket' or 'bucket_name'.")
            try:
                from google.cloud import storage
            except ImportError as exc:
                raise ImportError(
                    "GCSVaultBlobStore requires google-cloud-storage. "
                    "Install with: pip install 'shmemgraph[gcp]'"
                ) from exc
            bucket = storage.Client(project=project).bucket(bucket_name)

        self._bucket = bucket
        self._prefix = prefix.strip("/")

    def _vault_path(self, uid: str) -> str:
        return f"{self._prefix}/{uid}/hippocampus.vault"

    def _archive_path(self, uid: str) -> str:
        return f"{self._prefix}/{uid}/cortex.archive"

    async def get_vault_blob(self, uid: str) -> tuple[bytes, int] | None:
        def _sync() -> tuple[bytes, int] | None:
            blob = self._bucket.blob(self._vault_path(uid))
            if not blob.exists():
                return None
            blob.reload()
            meta = blob.metadata or {}
            version = int(meta.get("vault_version", "0"))
            return bytes(blob.download_as_bytes()), version

        return await asyncio.to_thread(_sync)

    async def put_vault_blob(self, uid: str, payload: bytes, version: int) -> None:
        def _sync() -> None:
            blob = self._bucket.blob(self._vault_path(uid))
            blob.metadata = {"vault_version": str(version)}
            blob.upload_from_string(payload, content_type="application/octet-stream")

        await asyncio.to_thread(_sync)

    async def read_archive_range(self, uid: str, *, offset: int, length: int) -> bytes:
        def _sync() -> bytes:
            if length <= 0:
                return b""
            blob = self._bucket.blob(self._archive_path(uid))
            if not blob.exists():
                return b""
            return bytes(blob.download_as_bytes(start=offset, end=offset + length - 1))

        return await asyncio.to_thread(_sync)

    async def append_archive(self, uid: str, chunk: bytes) -> tuple[int, int]:
        def _sync() -> tuple[int, int]:
            blob = self._bucket.blob(self._archive_path(uid))
            existing = bytes(blob.download_as_bytes()) if blob.exists() else b""
            offset = len(existing)
            blob.upload_from_string(existing + chunk, content_type="application/octet-stream")
            return offset, len(chunk)

        return await asyncio.to_thread(_sync)

    async def delete_user_blobs(self, uid: str) -> None:
        def _sync() -> None:
            for path in (self._vault_path(uid), self._archive_path(uid)):
                blob = self._bucket.blob(path)
                if blob.exists():
                    blob.delete()

        await asyncio.to_thread(_sync)
