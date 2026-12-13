"""Ring 3 local in-memory cache and Pub/Sub invalidation bus adapters."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from shmemgraph.application.ports import CoreSnapshot, InvalidationEvent, StmCheckpoint


class InMemoryCoreCache:
    """In-memory implementation of CoreCache with atomic ctx_version increments & TTL."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[CoreSnapshot, float]] = {}
        self._versions: dict[str, int] = {}

    async def get_core(self, uid: str) -> CoreSnapshot | None:
        item = self._entries.get(uid)
        if item is None:
            return None
        snap, expires_at = item
        if time.monotonic() >= expires_at:
            self._entries.pop(uid, None)
            return None
        return snap

    async def publish_core(
        self,
        uid: str,
        core_text: str,
        *,
        ttl_seconds: int = 86400,
    ) -> int:
        next_ver = self._versions.get(uid, 0) + 1
        self._versions[uid] = next_ver
        snap = CoreSnapshot(core_text=core_text, ctx_version=next_ver)
        self._entries[uid] = (snap, time.monotonic() + ttl_seconds)
        return next_ver

    async def delete_core(self, uid: str) -> None:
        self._entries.pop(uid, None)


class InMemoryCheckpointCache:
    """In-memory implementation of CheckpointCache with TTL expiration."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[StmCheckpoint, float]] = {}

    async def save_stm_ckpt(
        self,
        checkpoint: StmCheckpoint,
        *,
        ttl_seconds: int = 900,
    ) -> None:
        self._entries[checkpoint.session_id] = (checkpoint, time.monotonic() + ttl_seconds)

    async def get_stm_ckpt(self, session_id: str) -> StmCheckpoint | None:
        item = self._entries.get(session_id)
        if item is None:
            return None
        ckpt, expires_at = item
        if time.monotonic() >= expires_at:
            self._entries.pop(session_id, None)
            return None
        return ckpt

    async def delete_stm_ckpt(self, session_id: str) -> None:
        self._entries.pop(session_id, None)


class InMemoryInvalidationBus:
    """In-memory Pub/Sub implementation of InvalidationBus scoped per user uid."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[InvalidationEvent]]] = {}

    async def publish_invalidation(self, event: InvalidationEvent) -> None:
        for queue in list(self._subscribers.get(event.uid, ())):
            queue.put_nowait(event)

    async def subscribe_invalidations(self, uid: str) -> AsyncIterator[InvalidationEvent]:
        queue: asyncio.Queue[InvalidationEvent] = asyncio.Queue()
        self._subscribers.setdefault(uid, []).append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            subs = self._subscribers.get(uid)
            if subs and queue in subs:
                subs.remove(queue)
                if not subs:
                    self._subscribers.pop(uid, None)
