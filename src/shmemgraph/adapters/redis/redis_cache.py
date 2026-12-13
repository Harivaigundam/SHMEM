"""Ring 3 Redis adapters (CoreCache + 150ms breaker, zstd CheckpointCache, Pub/Sub Bus)."""

from __future__ import annotations

import asyncio
import zlib
from collections.abc import AsyncIterator
from typing import Any

from shmemgraph.application.ports import CoreSnapshot, InvalidationEvent, StmCheckpoint

_MAGIC_ZSTD = b"ZSTD:"
_MAGIC_ZLIB = b"ZLIB:"


def _compress_payload(raw: bytes) -> bytes:
    try:
        import zstandard as zstd

        return _MAGIC_ZSTD + bytes(zstd.ZstdCompressor(level=3).compress(raw))
    except ImportError:
        return _MAGIC_ZLIB + zlib.compress(raw, level=6)


def _decompress_payload(data: bytes) -> bytes:
    if data.startswith(_MAGIC_ZSTD):
        import zstandard as zstd

        return bytes(zstd.ZstdDecompressor().decompress(data[len(_MAGIC_ZSTD) :]))
    if data.startswith(_MAGIC_ZLIB):
        return zlib.decompress(data[len(_MAGIC_ZLIB) :])
    return data


def _create_default_redis_client(url: str) -> Any:
    try:
        import redis.asyncio as aioredis
    except ImportError as exc:  # pragma: no cover - when [redis] extra absent
        raise ImportError(
            "Redis adapters require redis. Install with: pip install 'shmemgraph[redis]'"
        ) from exc
    return aioredis.from_url(url, decode_responses=False)


class RedisCoreCache:
    """Redis CoreCache with 150 ms circuit breaker & atomic MULTI/EXEC publish (Chart 6)."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        url: str = "redis://localhost:6379/0",
        circuit_breaker_ms: int = 150,
    ) -> None:
        self._client = client if client is not None else _create_default_redis_client(url)
        self._timeout_s = circuit_breaker_ms / 1000.0

    @staticmethod
    def _ctx_key(uid: str) -> str:
        return f"user:{uid}:core_ctx"

    @staticmethod
    def _ver_key(uid: str) -> str:
        return f"user:{uid}:ctx_version"

    async def get_core(self, uid: str) -> CoreSnapshot | None:
        """MGET core_ctx & ctx_version with 150 ms circuit breaker; returns None on error."""
        try:
            vals = await asyncio.wait_for(
                self._client.mget(self._ctx_key(uid), self._ver_key(uid)),
                timeout=self._timeout_s,
            )
        except (TimeoutError, Exception):
            return None

        raw_ctx, raw_ver = vals[0], vals[1]
        if raw_ctx is None:
            return None
        core_text = raw_ctx.decode("utf-8") if isinstance(raw_ctx, bytes) else str(raw_ctx)
        version = int(raw_ver) if raw_ver is not None else 0
        return CoreSnapshot(core_text=core_text, ctx_version=version)

    async def publish_core(
        self,
        uid: str,
        core_text: str,
        *,
        ttl_seconds: int = 86400,
    ) -> int:
        """Atomically INCR ctx_version and SETEX core_ctx in a single MULTI/EXEC pipeline."""
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.incr(self._ver_key(uid))
            pipe.setex(self._ctx_key(uid), ttl_seconds, core_text.encode("utf-8"))
            results = await pipe.execute()
        return int(results[0])

    async def delete_core(self, uid: str) -> None:
        await self._client.delete(self._ctx_key(uid), self._ver_key(uid))


class RedisCheckpointCache:
    """Redis live STM checkpoint cache using zstd (or zlib fallback) compression."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        url: str = "redis://localhost:6379/0",
        circuit_breaker_ms: int = 150,
    ) -> None:
        self._client = client if client is not None else _create_default_redis_client(url)
        self._timeout_s = circuit_breaker_ms / 1000.0

    @staticmethod
    def _ckpt_key(session_id: str) -> str:
        return f"session:{session_id}:stm_ckpt"

    async def save_stm_ckpt(
        self,
        checkpoint: StmCheckpoint,
        *,
        ttl_seconds: int = 900,
    ) -> None:
        compressed = _compress_payload(checkpoint.model_dump_json().encode("utf-8"))
        await asyncio.wait_for(
            self._client.setex(self._ckpt_key(checkpoint.session_id), ttl_seconds, compressed),
            timeout=self._timeout_s,
        )

    async def get_stm_ckpt(self, session_id: str) -> StmCheckpoint | None:
        try:
            raw = await asyncio.wait_for(
                self._client.get(self._ckpt_key(session_id)),
                timeout=self._timeout_s,
            )
        except (TimeoutError, Exception):
            return None
        if raw is None:
            return None
        data = raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
        return StmCheckpoint.model_validate_json(_decompress_payload(data))

    async def delete_stm_ckpt(self, session_id: str) -> None:
        await self._client.delete(self._ckpt_key(session_id))


class RedisInvalidationBus:
    """Redis Pub/Sub implementation of InvalidationBus for live Chart 5 [MEM_OVERRIDE]."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        url: str = "redis://localhost:6379/0",
        channel_prefix: str = "shmemgraph:inv",
    ) -> None:
        self._client = client if client is not None else _create_default_redis_client(url)
        self._prefix = channel_prefix

    def _channel(self, uid: str) -> str:
        return f"{self._prefix}:{uid}"

    async def publish_invalidation(self, event: InvalidationEvent) -> None:
        await self._client.publish(
            self._channel(event.uid),
            event.model_dump_json().encode("utf-8"),
        )

    async def subscribe_invalidations(self, uid: str) -> AsyncIterator[InvalidationEvent]:
        pubsub = self._client.pubsub()
        channel = self._channel(uid)
        await pubsub.subscribe(channel)
        try:
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                raw = message.get("data")
                if raw is None:
                    continue
                payload = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                yield InvalidationEvent.model_validate_json(payload)
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.close()
