"""Shared Liskov Substitution contract assertions for cache & invalidation ports."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from shmemgraph.application.ports import (
    CheckpointCache,
    CoreCache,
    InvalidationBus,
    InvalidationEvent,
    StmCheckpoint,
)
from shmemgraph.domain.models import MemoryRecord, OverrideOp


async def assert_core_cache_contract(cache: CoreCache) -> None:
    """Verify atomic ctx_version increment, core snapshot read, and eviction."""
    assert await cache.get_core("u_cache") is None

    v1 = await cache.publish_core("u_cache", "CORE_V1", ttl_seconds=60)
    assert v1 >= 1
    snap1 = await cache.get_core("u_cache")
    assert snap1 is not None
    assert snap1.core_text == "CORE_V1"
    assert snap1.ctx_version == v1

    v2 = await cache.publish_core("u_cache", "CORE_V2", ttl_seconds=60)
    assert v2 == v1 + 1
    snap2 = await cache.get_core("u_cache")
    assert snap2 is not None
    assert snap2.core_text == "CORE_V2"

    await cache.delete_core("u_cache")
    assert await cache.get_core("u_cache") is None


async def assert_checkpoint_cache_contract(cache: CheckpointCache) -> None:
    """Verify live STM checkpoint roundtrip and deletion."""
    now = datetime(2026, 12, 13, tzinfo=UTC)
    rec = MemoryRecord(
        record_id="stm_1",
        uid="u_ckpt",
        text="Ate idli and sambar",
        topic="diet",
        tags=["diet"],
        created_at=now,
        updated_at=now,
        valid_from=now,
    )
    ckpt = StmCheckpoint(
        session_id="sess_ckpt",
        uid="u_ckpt",
        last_turns=["I ate idli"],
        stm_records=[rec],
        injected_ids=["m1", "m2"],
        updated_at_ms=1765612800000,
    )

    assert await cache.get_stm_ckpt("sess_ckpt") is None
    await cache.save_stm_ckpt(ckpt, ttl_seconds=60)

    loaded = await cache.get_stm_ckpt("sess_ckpt")
    assert loaded is not None
    assert loaded.session_id == "sess_ckpt"
    assert loaded.injected_ids == ["m1", "m2"]
    assert loaded.stm_records[0].record_id == "stm_1"

    await cache.delete_stm_ckpt("sess_ckpt")
    assert await cache.get_stm_ckpt("sess_ckpt") is None


async def assert_invalidation_bus_contract(bus: InvalidationBus) -> None:
    """Verify live Pub/Sub fanout scoped strictly to target uid."""
    received: list[InvalidationEvent] = []
    ready = asyncio.Event()

    async def _consumer() -> None:
        ready.set()
        async for evt in bus.subscribe_invalidations("u_bus"):
            received.append(evt)
            if len(received) == 1:
                return

    task = asyncio.create_task(_consumer())
    await ready.wait()
    await asyncio.sleep(0.01)

    # Event for another user must NOT leak to u_bus
    await bus.publish_invalidation(
        InvalidationEvent(uid="u_other", ctx_version=1, op=OverrideOp.DELETE, record_id="x")
    )
    # Event for u_bus MUST arrive
    target_evt = InvalidationEvent(
        uid="u_bus", ctx_version=2, op=OverrideOp.DELETE, record_id="mem_1"
    )
    await bus.publish_invalidation(target_evt)

    await asyncio.wait_for(task, timeout=1.0)
    assert received == [target_evt]
