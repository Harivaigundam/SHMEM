# VisionMate GCP Integration Guide (Ring 4)

This guide shows how a GCP-hosted FastAPI backend (such as VisionMate) wires `shmemgraph` in **Ring 4** with zero leakage of storage, KMS, Redis, ONNX, or Gemini SDK details into the application core.

## 1. Install Extras

```bash
pip install "shmemgraph[yaml,gcp,redis,onnx,gemini]"
```

## 2. FastAPI Lifespan Startup (Shared ONNX Singleton + GCP Adapters)

Call `get_shared_onnx_embedder()` once during FastAPI lifespan startup so the quantized `Xenova/all-MiniLM-L6-v2` model is loaded **once per container (~35 MB RAM)** and warmed before the first user WebSocket connects.

```python
from contextlib import asynccontextmanager
import os
from fastapi import FastAPI
from google.cloud import firestore, kms
import redis.asyncio as aioredis

from shmemgraph import MemoryConfig, ShmemGraphBuilder, ShmemGraphEngine
from shmemgraph.adapters.gcp import (
    CloudKMSEncryptor,
    FirestoreRecordStore,
    FirestoreSummaryStore,
    FirestoreWrappedDEKStore,
)
from shmemgraph.adapters.gemini import GeminiSinglePassLLM
from shmemgraph.adapters.onnx import get_shared_onnx_embedder
from shmemgraph.adapters.redis import (
    RedisCheckpointCache,
    RedisCoreCache,
    RedisInvalidationBus,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = MemoryConfig.from_yaml("agent_config/memory.yaml")

    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    kms_key_name = os.environ["CLOUD_KMS_KEY_NAME"]

    fs_client = firestore.AsyncClient()
    kms_client = kms.KeyManagementServiceClient()
    redis_client = aioredis.from_url(redis_url, decode_responses=False)

    # Shared process-wide ONNX worker (warmup happens once at boot)
    embedder = get_shared_onnx_embedder()
    embedder.warmup()

    engine: ShmemGraphEngine = (
        ShmemGraphBuilder(cfg)
        .with_record_store(FirestoreRecordStore(client=fs_client))
        .with_summary_store(FirestoreSummaryStore(client=fs_client))
        .with_core_cache(RedisCoreCache(client=redis_client))
        .with_checkpoint_cache(RedisCheckpointCache(client=redis_client))
        .with_invalidation_bus(RedisInvalidationBus(client=redis_client))
        .with_encryptor(
            CloudKMSEncryptor(
                kms_key_name=kms_key_name,
                dek_store=FirestoreWrappedDEKStore(client=fs_client),
                kms_client=kms_client,
            )
        )
        .with_embedder(embedder)
        .with_llm(GeminiSinglePassLLM(model=cfg.sleep_consolidation.model))
        .build()
    )
    app.state.memory_engine = engine
    try:
        yield
    finally:
        await redis_client.aclose()
```

## 3. Live WebSocket Handler (`stream.py`)

`open_session(...)` runs Graph 1a (`< 30 ms` warm Redis hit, `150 ms` circuit breaker), locks the immutable `system_instruction` prefix, spawns Graph 1b deep hydration in the background, and guarantees DEK zero-fill + RAM wipe in `finally:`.

```python
from shmemgraph import TurnEvent
from shmemgraph.adapters.gemini import GeminiLiveContextSink


async def handle_live_ws(ws, gemini_live_session, uid: str, session_id: str, engine: ShmemGraphEngine):
    sink = GeminiLiveContextSink(session=gemini_live_session)
    async with engine.open_session(uid=uid, session_id=session_id, live_sink=sink) as runtime:
        # 1. Pass sink.system_instruction ONCE as Gemini Live system_instruction on setup
        # 2. On each finalized STT user utterance (NEVER await recall/capture on audio path):
        async for transcript_event in ws_utterances(ws):
            runtime.push_turn(
                TurnEvent(
                    session_id=session_id,
                    uid=uid,
                    turn_id=transcript_event.turn_id,
                    user_text=transcript_event.text,
                    is_final=transcript_event.is_final,
                    timestamp_ms=transcript_event.timestamp_ms,
                )
            )
            # Optional: push 1 Hz downscaled JPEG frames (~25-30 KB) into the 5-slot ring buffer
            if transcript_event.jpeg_bytes:
                runtime.push_keyframe(
                    timestamp_ms=transcript_event.timestamp_ms,
                    jpeg_bytes=transcript_event.jpeg_bytes,
                )
    # Exiting `async with` automatically wipes DEK & RAM; run Graph 4 Sleep Consolidation asynchronously:
    # await engine.consolidate_session(uid=uid, session_id=session_id, transcript=..., stm_records=...)
```

## 4. CRUD & Forget All API (`personal.py`, Chart 5)

All user-facing edits flow through `engine.mutate_memory(...)` and `engine.forget_all(...)` to enforce Rank-1 `USER_MANUAL` precedence, `PolicyEnforcer` safety/privacy rules, atomic Redis Core recompile, and real-time `[MEM_OVERRIDE]` Pub/Sub invalidation:

```python
from fastapi import APIRouter, Request
from shmemgraph.domain.models import OverrideOp

router = APIRouter(prefix="/v1/memory")


@router.post("/{uid}/records")
async def create_memory(uid: str, body: dict, request: Request):
    res = await request.app.state.memory_engine.mutate_memory(
        uid=uid,
        op=OverrideOp.POST,
        text=body["text"],
        topic=body["topic"],
        tags=body["tags"],
        exact_kv=body.get("exact_kv"),
    )
    return res.state.result_record


@router.patch("/{uid}/records/{record_id}")
async def patch_memory(uid: str, record_id: str, body: dict, request: Request):
    res = await request.app.state.memory_engine.mutate_memory(
        uid=uid,
        op=OverrideOp.PATCH,
        record_id=record_id,
        text=body["text"],
    )
    return res.state.result_record


@router.delete("/{uid}/records/{record_id}")
async def delete_memory(uid: str, record_id: str, request: Request):
    await request.app.state.memory_engine.mutate_memory(
        uid=uid,
        op=OverrideOp.DELETE,
        record_id=record_id,
    )
    return {"status": "deleted"}


@router.delete("/{uid}")
async def forget_all(uid: str, request: Request):
    # O(1) Cloud KMS wrapped-DEK destruction (<20 ms) + Redis wipe + async Firestore sweep
    await request.app.state.memory_engine.forget_all(uid)
    return {"status": "erased"}
```
