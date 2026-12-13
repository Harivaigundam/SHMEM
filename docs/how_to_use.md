# How to Use `shmemgraph`

`shmemgraph` is a Clean Architecture, graph-driven multimodal memory library for real-time AI agents (Gemini Live + GCP, with zero-cloud local adapters for development and testing).

---

## 1. Installation

The core package depends **only on `pydantic>=2.0,<3.0`**. Install only the extras you need:

```bash
# 1) Local development & testing (SQLite + in-memory cache + local AES-256-GCM + YAML)
pip install "shmemgraph[yaml,local]"

# 2) Add local quantized int8 ONNX embeddings (MiniLM-L6, ~6 ms p95)
pip install "shmemgraph[yaml,local,onnx]"

# 3) Full production GCP stack (Firestore + Cloud KMS + GCS + Redis + ONNX + Gemini Live)
pip install "shmemgraph[yaml,gcp,redis,onnx,gemini]"

# 4) Optional LangGraph node bridge
pip install "shmemgraph[langgraph]"
```

### Installing directly from GitHub or a local checkout

```bash
# Directly from GitHub (pin a tag like @v0.1.0 for production):
pip install "shmemgraph[yaml,gcp,redis,onnx,gemini] @ git+https://github.com/Harivaigundam/SHMEM.git@main"

# Editable install while developing alongside another repo (e.g., VisionMate):
pip install -e "C:\mem_lib[yaml,local,onnx]"

# Build a wheel (.whl) for Docker / GCP Artifact Registry:
uv build
```

---

## 2. Core Concepts at a Glance

`shmemgraph` organizes memory into **4 tiers** and **6 async graphs**:

| Flow | Purpose | Target Latency |
|---|---|---|
| **Graph 1a (`hydrate_core`)** | Loads bounded `LTM Core` ($\le 2400$ chars) from Redis (`150 ms` breaker) or cold-compiles from store and locks the immutable `system_instruction` once before first audio | `< 30 ms` warm |
| **Graph 1b (`hydrate_deep`)** | Loads active LTM/STM into the per-session `InRAMMicroIndex` (`<= 1.5 MB` RAM) + restores reconnect checkpoint in parallel with audio | Background |
| **Graph 2 (`recall`)** | Non-blocking Shadow Brain hybrid recall (BM25 + `int8` SIMD cosine, `150 ms` hard deadline, Turn-Epoch watermark) injecting `[MEM]` with `turn_complete=False` | `~7–13 ms` p95 |
| **Graph 3 (`capture`)** | Cue-gated live STM extraction with 1-frame deictic JPEG fallback (`KeyframeRingBuffer`) and dirty-triggered STM checkpointing | Background |
| **Graph 4 (`consolidate`)** | Post-session sleep consolidation (`ADD`/`UPDATE`/`INVALIDATE`/`NOOP`), Rank-1 `USER_MANUAL` protection, selective `NORMAL`-only embedding, AAD encryption, Core recompile | Post-session |
| **Graph 5 (`mutate` / `forget_all`)** | Chart 5 manual CRUD (`POST`/`PATCH`/`DELETE`) with live `[MEM_OVERRIDE]` Pub/Sub sync, and O(1) cryptographic erasure (`Forget All`) | `< 20 ms` DEK wipe |

---

## 3. Quickstart: Local Zero-Cloud End-to-End Example

Run a complete memory lifecycle (CRUD -> Live Session -> Recall -> Capture -> Sleep Consolidation -> Forget All) locally with **zero cloud accounts**:

```python
import asyncio
from shmemgraph import (
    MemoryConfig,
    OverrideOp,
    ShmemGraphBuilder,
    TurnEvent,
)
from shmemgraph.adapters.local import (
    HashEmbedder,
    InMemoryCheckpointCache,
    InMemoryCoreCache,
    InMemoryInvalidationBus,
    LocalAESEncryptor,
    MockSinglePassLLM,
    SQLiteRecordStore,
    SQLiteSummaryStore,
)


class PrintLiveSink:
    """Minimal LiveContextSink implementation for local demos/tests."""

    def __init__(self) -> None:
        self.system_instruction: str | None = None
        self.injections: list[str] = []

    async def lock_system_instruction(self, system_instruction: str) -> None:
        self.system_instruction = system_instruction

    async def inject_silent_context(self, content: str) -> None:
        self.injections.append(content)
        print(f"[SILENT INJECT]\n{content}\n")


async def main() -> None:
    cfg = MemoryConfig()
    record_store = SQLiteRecordStore("memory.db")
    summary_store = SQLiteSummaryStore("memory.db")

    engine = (
        ShmemGraphBuilder(cfg)
        .with_record_store(record_store)
        .with_summary_store(summary_store)
        .with_core_cache(InMemoryCoreCache())
        .with_checkpoint_cache(InMemoryCheckpointCache())
        .with_invalidation_bus(InMemoryInvalidationBus())
        .with_encryptor(LocalAESEncryptor())
        .with_embedder(HashEmbedder(dimensions=64))
        .with_llm(MockSinglePassLLM())
        .build()
    )

    try:
        uid = "user_42"

        # 1. Manual Chart 5 CRUD (Rank-1 USER_MANUAL authority)
        created = await engine.mutate_memory(
            uid=uid,
            op=OverrideOp.POST,
            text="Allergic to Sulfamethoxazole — avoid sulfa antibiotics",
            topic="drug_allergy",
            tags=["health", "allergy"],
            exact_kv={"drug": "Sulfamethoxazole"},
            safety_critical=True,
            pinned=True,
        )
        record_id = created.state.result_record.record_id

        # 2. Open a Live Session (runs Graph 1a before yield, Graph 1b in background)
        sink = PrintLiveSink()
        async with engine.open_session(uid=uid, session_id="sess_1", live_sink=sink) as rt:
            print("LOCKED SYSTEM INSTRUCTION:\n", sink.system_instruction)

            # Wait for background Graph 1b hydration (optional; live audio doesn't wait)
            await rt.wait_deep_hydrated()

            # Push downscaled camera keyframes (5-second ephemeral RAM ring buffer)
            rt.push_keyframe(timestamp_ms=1000, jpeg_bytes=b"\xff\xd8\xff...")

            # Push finalized user/assistant turn (non-blocking, 0 ms voice latency)
            rt.push_turn(
                TurnEvent(
                    session_id="sess_1",
                    uid=uid,
                    turn_id=1,
                    user_text="Can I safely take Sulfamethoxazole?",
                    assistant_text="",
                    is_final=True,
                    timestamp_ms=1200,
                )
            )
            await asyncio.sleep(0.1)  # allow background Shadow Brain worker to run

        # Exiting `async with` automatically stops workers, zero-fills DEK, and wipes RAM.

        # 3. Post-Session Sleep Consolidation (Graph 4)
        await engine.consolidate_session(
            uid=uid,
            session_id="sess_1",
            transcript="User asked about Sulfamethoxazole and confirmed dosage reminder.",
            stm_records=[],
        )

        # 4. Patch or Delete a single record
        await engine.mutate_memory(
            uid=uid,
            op=OverrideOp.PATCH,
            record_id=record_id,
            text="Severe allergy to Sulfamethoxazole (verified by physician)",
        )

        # 5. Forget All (O(1) cryptographic DEK erasure + cache & record wipe)
        await engine.forget_all(uid)
    finally:
        record_store.close()
        summary_store.close()


asyncio.run(main())
```

---

## 4. Configuration (`agent_config/memory.yaml`)

Load configuration from YAML with automatic `${ENV_VAR:default}` substitution:

```python
from shmemgraph import MemoryConfig

cfg = MemoryConfig.from_yaml("agent_config/memory.yaml")
```

Key sections in `agent_config/memory.yaml`:
- **`backends`**: choose `sqlite|firestore`, `in_memory|redis`, `local_aes|cloud_kms`, `hash_mock|onnx_minilm_l6` via env vars.
- **`policy_guardrails`**:
  - `force_high_sensitivity_tags`: fail-closed list (`health`, `medical`, `allergy`, `medication`, `finance`, `legal`, `identity`) automatically forced to `Sensitivity.HIGH` (never vector-embedded).
  - `safety_critical_min_confidence` (`0.90`): low-confidence safety facts are flagged `needs_review=True` and blocked from auto-pinning to `LTM_CORE`.
- **`core_budget`**: `max_chars: 2400`, `rolling_7d_digest_max_chars: 150`.
- **`retrieval`**: `max_in_ram_records: 1000`, `hybrid_weights` (`vector: 0.65`, `bm25: 0.35`), `recall_deadline_ms: 150`.
- **`multimodal`**: `keyframe_ring_buffer_seconds: 5`, `redis_circuit_breaker_ms: 150`.
- **`sleep_consolidation`**: `exact_stm_window_days: 14`, `model: "gemini-2.5-flash-lite"`.

---

## 5. Production Wiring (GCP + Redis + ONNX + Gemini Live)

For full FastAPI startup, WebSocket `stream.py`, and REST CRUD `personal.py` templates, see [`docs/visionmate_gcp_integration.md`](visionmate_gcp_integration.md).

Summary of production adapters:
- **Persistence (`shmemgraph.adapters.gcp`)**: `FirestoreRecordStore`, `FirestoreSummaryStore`, `GCSVaultBlobStore` (v2 cold archive).
- **Security (`shmemgraph.adapters.gcp`)**: `CloudKMSEncryptor` + `FirestoreWrappedDEKStore` (1 Cloud KMS wrap/unwrap per user + local AES-256-GCM + O(1) `destroy_user_dek`).
- **Cache & Live Pub/Sub (`shmemgraph.adapters.redis`)**: `RedisCoreCache` (150 ms circuit breaker + atomic `MULTI/EXEC`), `RedisCheckpointCache` (`zstandard`), `RedisInvalidationBus`.
- **Embeddings (`shmemgraph.adapters.onnx`)**: `get_shared_onnx_embedder()` — process-wide singleton loaded once at server startup (`embedder.warmup()`), micro-batched quantized `Xenova/all-MiniLM-L6-v2`.
- **LLM & Live Sink (`shmemgraph.adapters.gemini`)**: `GeminiSinglePassLLM` + `GeminiLiveContextSink` (enforces immutable `system_instruction` and `turn_complete=False`).

---

## 6. Optional LangGraph Integration

Wrap `ShmemGraphEngine` workflows as async nodes for any `langgraph.graph.StateGraph`:

```python
from shmemgraph.adapters.langgraph import build_langgraph_memory_nodes

nodes = build_langgraph_memory_nodes(engine)
# Exposes async callables:
# - nodes["consolidate"] -> {"uid", "session_id", "transcript", "stm_records"}
# - nodes["mutate"]      -> {"uid", "op", "record_id", "text", "topic", "tags", ...}
# - nodes["forget_all"]  -> {"uid"}
```

---

## 7. Plugging In Custom Backends (Clean Architecture)

To add a new database, cache, KMS, embedder, or LLM (e.g., Postgres, AWS KMS, OpenAI):
1. Implement the matching `Protocol` in `shmemgraph.application.ports` (`RecordStore`, `SummaryStore`, `CoreCache`, `CheckpointCache`, `InvalidationBus`, `EnvelopeEncryptor`, `Embedder`, `SinglePassMemoryLLM`, or `LiveContextSink`).
2. Pass your adapter to `ShmemGraphBuilder(cfg).with_<port>(your_adapter).build()`.
3. Validate Liskov substitutability by running the shared contract suites in `tests/contracts/` (`store_contract.py`, `cache_contract.py`, `security_contract.py`).

---

## 8. Running Tests Locally (Contributors)

Always invoke `pytest` from the project's `.venv`:

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check src tests scripts
.\.venv\Scripts\mypy.exe src
```
