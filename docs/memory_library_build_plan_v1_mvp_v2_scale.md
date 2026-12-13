# Memory Library Build Plan (`SHmemgraph`)

`SHmemgraph` (package `shmemgraph`) is the standalone, Clean Architecture, LangGraph-style Python memory library built for VisionMate.
Architecture reference: `visionmate_memory_library_end_to_end_architecture_development_guide.md`.

## 1. Phase 0 Decisions (Locked)

* **Package Name:** `SHmemgraph` (Python package `shmemgraph` under `src/shmemgraph/`, classes `ShmemGraphEngine`, `ShmemGraphBuilder`). Replaces bare `shmem` to avoid collisions with POSIX shared memory packages (`pshmem`, `shmem4py`, `nvidia-nvshmem-cu12`) and avoids existing PyPI LLM memory packages (`memograph`). *Confirm final PyPI availability before publishing.*

* **Graph Runtime:** Built-in lightweight async graph runner in Ring 2 (keeps core `pydantic`-only with zero framework lock-in). Optional LangGraph adapter provided via `[langgraph]` extra.

* **Release Scope Split (v1 vs. v2):**

  * **v1 (Server-Side MVP — up to ~20k concurrent users):** Server-side WebSocket integration (`stream.py`), Firestore `RecordStore`, Redis `CoreCache`/`CheckpointCache`/`InvalidationBus`, Cloud KMS per-user DEK, local `InRAMMicroIndex`, and single-pass Gemini consolidation.

  * **v2 (1M Concurrent Users — Split-Plane + 10-Year Cold Archive):** Ephemeral Gemini Live tokens with server-locked `LTM Core`, on-device encrypted `hippocampus.vault` + `stm_journal.bin`, and R2/GCS `cortex.archive` HTTP Byte-Range reads.

  * **Forward-Compatibility Rule:** Ring 2 includes the `VaultBlobStore` port placeholder in Phase 3 so v2 plugs in without refactoring core services.

* **Missed Recall Deadline Policy:** **Drop** the late memory for Turn $N$; **defer** to Turn $N+1$ *only* if the user's next turn matches the same topic/domain hash.

## 2. Why a Graph Model

* Every memory flow (`hydrate_core`, `hydrate_deep`, `recall`, `capture`, `consolidate`, `mutate`) is a directed sequence of steps with explicit branches (cache hit/miss, fast vs. 1-frame vision fallback, confidence gating, tombstone checks).

* Each node is a small, testable unit over a typed state object. All side effects pass strictly through segregated Ring 2 `Protocol` ports, allowing millisecond unit tests without cloud services.

* Checkpoints (`session:{sid}:stm_ckpt`) act as the session checkpointer so cross-server reconnects resume cleanly without re-injecting memories.

* Checkpoints are written **only when a new STM fact is created OR on a 30-second timer**—never per node and never on casual chatter turns.

## 2a. Latency Rules

These rules apply to every graph. Proposed targets in Section 2b must be confirmed by the Phase 4 benchmark before becoming permanent CI gates.

1. **Benchmark with the real embedder in Phase 4.** Phase 4 uses the real `LocalONNXEmbedder` (MiniLM-L6 `int8`) on a 1,000-record realistic fixture. `HashEmbedder` is strictly functional and never used as latency evidence.

2. **Warm the ONNX session once at worker startup.** Load and run a dummy inference once per worker process (shared singleton), **never** per user WebSocket connect.

3. **Time every node.** The graph runner records wall-clock duration per node (p50/p95) into an execution trace on every run.

4. **Isolate recall behind a hard deadline.** `recall` runs on its own background `asyncio.Task` with a **150 ms** hard deadline (after debounce). The voice lane never awaits recall.

5. **Never mutate `system_instruction` mid-session.** `hydrate_core` completes before `init_session` so prompt prefix caching stays hot; mid-call updates and Chart 5 edits flow exclusively through silent `send_client_content(..., turn_complete=False)`.

## 2b. Latency Budget (Proposed)

Injections must land inside the ~400–600 ms window before VAD silence. The 200 ms ASR stability debounce consumes part of that window.

| Stage | Proposed Budget (p95) | Measured In | Notes |
| ----- | ----- | ----- | ----- |
| Stability gate debounce | 200 ms | Phase 5 | Inside injection window; excluded from recall deadline |
| Query embedding (ONNX MiniLM `int8`, warm singleton — single-stream) | $\le 10\text{ ms}$ | Phase 4 (**Measured: 6.10 ms p95**) | Confirmed via `scripts/benchmark_phase4_gate.py` (1,000 queries) |
| Query embedding + cascade (burst: 25 / 50 parallel queries, 2-vCPU parity) | $\le 75\text{ ms}$ / $\le 125\text{ ms}$ | Phase 4 (**Measured: 68.14 ms / 111.06 ms p95**) | Revised explicitly per Failure Policy: 2-worker CPU saturation (~2.3 ms amortized/query), well inside the 150 ms recall deadline |
| Cascade search (1,000 records, excluding embedding) | $\le 3\text{ ms}$ | Phase 4 (**Measured: 2.19 ms p95**) | Stage 1 O(1) tag map $\to$ Stage 2 compact BM25 $\to$ Stage 3 L2-tiled `int8` SIMD |
| Recall core (embedding + cascade, single-stream) | $\le 13\text{ ms}$ | Phase 4 (**Measured: 7.37 ms p95**) | Sum of single-stream embedding + cascade |
| Precedence filter, tombstone check & `[MEM]` pack | $\le 1\text{ ms}$ | Phase 5 | Pure Ring 1/2 logic |
| Silent injection send (`turn_complete=False`) | $\le 5\text{ ms}$ | Phase 5 | `LiveContextSink.inject_silent_context` |
| **Recall deadline (after debounce)** | $\le 150\text{ ms}$ | Phase 5 | Hard cap; drop on Turn $N$ (defer to $N+1$ only if topic matches) |
| `hydrate_core` — cache hit | $\le 2\text{ ms}$ | Phase 7 | Blocking before `init_session`; Redis `MGET` (150 ms circuit breaker) |
| `hydrate_core` — cache miss | $\le 60\text{ ms}$ | Phase 7 | Blocking during WebSocket handshake (Firestore + 1 KMS DEK unwrap + compile) so `system_instruction` is locked before first audio |
| `hydrate_deep` (LTM Deep + reconnect checkpoint) | Parallel with first audio | Phase 7 | Background task after `init_session`; never delays first audio |
| STM checkpoint write | Off recall path | Phase 5 | Async Redis `SETEX` on new STM fact or 30 s timer only |

**Per-turn recall total (after debounce):** target $\le 20\text{ ms}$ p95, hard deadline $150\text{ ms}$.

## 3. Graphs (Complete Flows & Branches)

| Flow (Guide Chart) | Graph | Nodes & Branches |
| ----- | ----- | ----- |
| **1a. Connect Core** | `hydrate_core` | `check_cache` $\to$ **hit:** `lock_prompt`; **miss / 150 ms timeout:** `load_core_records` $\to$ `unwrap_dek_decrypt` $\to$ `compile_core` $\to$ `publish_core` $\to$ `lock_prompt` *(blocking before `init_session`)* |
| **1b. Connect Deep & Reconnect** | `hydrate_deep` | `load_deep_records` + *(if reconnect)* `restore_stm_ckpt` $\to$ `hydrate_in_ram_index` *(runs parallel with first audio)* |
| **2. Shadow Brain Recall** | `recall` | `stability_gate` $\to$ `cascade_search` $\to$ `precedence_tombstone_filter` $\to$ `epoch_check` $\to$ `inject_silent` *(or drop/defer on deadline miss)* |
| **3. Live STM & Multimodal** | `capture` | `cue_gate` $\to$ `deictic_router` (**fast:** text-only / **fallback:** +1 ring-buffer JPEG) $\to$ `extract_stm` $\to$ `policy_enforcer` (**medical** $< 0.90$**:** tag `needs_review`) $\to$ `ram_upsert_with_supersede` $\to$ `conditional_checkpoint` *(on STM write or 30 s timer)* |
| **4. Post-Session Consolidate** | `consolidate` | `wipe_session_ram` *(guaranteed in `finally:`)* $\to$ `load_bundle` $\to$ `single_pass_diff` *(protects Rank 1 `user_manual`)* $\to$ `policy_and_salience` $\to$ `selective_embed` $\to$ `encrypt_batch` $\to$ `commit_batch` $\to$ `recompile_core` |
| **5. Chart 5 CRUD & Live Sync** | `mutate` | `validate` $\to$ **Forget All:** `destroy_dek_and_purge` **|** **POST/PATCH/DELETE:** `policy_enforcer` $\to$ `persist_and_tombstone` $\to$ `recompile_core` $\to$ `publish_core_and_invalidation` $\to$ *(if active call)* `shadow_brain_apply_override` (`[MEM_OVERRIDE]`) |

## 4. Process (Inside-Out TDD Phases)

Each phase must pass its gate before the next begins. Per phase: write gate tests first, implement, run gate, review.

| Phase | Scope | Gate |
| ----- | ----- | ----- |
| **0. Decisions** | Name (`SHmemgraph` / `shmemgraph`), built-in runner, v1/v2 scope split, Python & Gemini SDK versions | Decisions recorded in this doc |
| **1. Scaffold** | `pyproject.toml` (core: `pydantic>=2.0`; extras: `gcp`, `redis`, `onnx`, `gemini`, `langgraph`, `dev`) | `pytest` runs cleanly with zero optional SDKs installed |
| **2. Ring 1 Domain** | `models.py` (open `topic`/`tags`, `exact_kv`, bi-temporal fields), `policies.py` (Salience formula, 5-level Precedence Ranker), `grounding.py` (`[MEM]` / `[MEM_OVERRIDE]`) | 100% unit coverage on salience math, precedence conflicts, and tombstone suppression |
| **3. Ring 2 Ports & Policy** | Segregated `Protocol` ports (including `VaultBlobStore` v2 placeholder), `config.py` (`memory.yaml` loader), `policy_enforcer.py` | Unit tests prove LLM `sensitivity="normal"` with tag `allergy` upgrades to `high`, and `safety_critical` $< 0.90$ sets `needs_review` |
| **4. Ring 2 Indexing, CRUD & ONNX** | `micro_index.py` (compact `slots`/parallel arrays—no Pydantic objects inside index), `hippocampal.py`, `ring_buffer.py`, `core_compiler.py`, `crud_service.py`, **and `adapters/onnx/` (`LocalONNXEmbedder` in `ThreadPoolExecutor`)** | **Real Latency & RAM Gate (details below):** cascade search p95 $\le 3\text{ ms}$, concurrent query embedding p95 $\le 10\text{ ms}$, per-session RAM $\le 1.5\text{ MB}$ (`tracemalloc` + RSS) |
| **5. Ring 2 Graphs & Services** | Built-in graph runner with per-node timing trace, all 6 graphs, `shadow_brain.py` (deadline-isolated recall + live `[MEM_OVERRIDE]` consumer), `consolidator.py`, `engine.py` (`SessionRuntime`) | Zero blocking on voice lane; 150 ms recall deadline enforced; per-node trace emitted; checkpoints only on STM write / 30 s; DEK zero-filled & RAM empty after `async with` exit |
| **6. Ring 3 Local Adapters & Eval** | `adapters/local/` (`SQLiteStore`, `InMemoryCache`, `LocalAESEncryptor`, `HashEmbedder`, `MockSinglePassLLM`); `tests/contracts/` Liskov suite; 20-transcript synthetic eval | All contract tests pass; zero hallucinated dates or dosages; `HashEmbedder` marked functional-only |
| **7. Ring 3 Prod & VisionMate** | `adapters/gcp/` (Firestore + 1 DEK/user KMS), `adapters/redis/` (150 ms circuit breaker + Pub/Sub), `adapters/gemini/`; wire into VisionMate `stream.py` and `personal.py` | End-to-end live Gemini 3.8 call with 0 ms audio regression; ONNX warmed once at startup; live Chart 5 `[MEM_OVERRIDE]` works mid-call without breaking prefix cache; Redis timeout degrades cleanly to `RecordStore` |

### Phase 4 Latency, RAM & Concurrency Gate (In Detail)

* **Fixture:** 1,000 realistic records with varied text lengths, open `tags`, `exact_kv`, and `int8[384]` embeddings, plus a populated 5-frame `KeyframeRingBuffer`.

* **Single-Stream Benchmark:** Warm the real ONNX MiniLM singleton once, run 1,000+ queries, and record p50, p95, and p99 for embedding, each cascade stage, and total.

* **Concurrency Benchmark:** Run 25–50 simultaneous queries through `ThreadPoolExecutor` on a 2-vCPU limit to measure real GIL/CPU contention.

* **RAM Measurement:** Measure per-session `InRAMMicroIndex` + `KeyframeRingBuffer` footprint using `tracemalloc` and process RSS delta; must stay $\le 1.5\text{ MB}$.

* **Failure Policy:** If any target misses, record the exact stage breakdown and revise Section 2b explicitly before proceeding—never silently relax a gate.

* **Recorded Phase 4 Gate Results (`scripts/benchmark_phase4_gate.py`, Python 3.12.12, `onnxruntime 1.32.0`, `Xenova/all-MiniLM-L6-v2` quantized `int8`, `max_workers=2`, `intra_op_num_threads=1`, `max_batch_size=8`):**
  * **Per-session RAM (`InRAMMicroIndex` 1,000 records + 5×30 KB `KeyframeRingBuffer`):** `1.435 MB` (`1,504,476 bytes`, `tracemalloc`) — **PASS** ($\le 1.5\text{ MB}$).
  * **Single-stream (1,000 queries):**
    * Embedding: `p50=4.53 ms`, `p95=6.10 ms`, `p99=6.99 ms` — **PASS** ($\le 10\text{ ms}$).
    * Cascade search: `p50=1.10 ms`, `p95=2.19 ms`, `p99=2.60 ms` — **PASS** ($\le 3\text{ ms}$).
    * Recall core (embed + cascade): `p50=5.76 ms`, `p95=7.37 ms`, `p99=8.20 ms` — **PASS** ($\le 13\text{ ms}$).
  * **Burst Concurrency (2-vCPU parity, zero-wait micro-batching):**
    * 25 parallel queries (`wall=70.0 ms`): `p50=42.11 ms`, `p95=68.14 ms`, `p99=69.25 ms` (well inside 150 ms recall deadline; Section 2b revised explicitly to separate single-stream vs 2-vCPU burst).
    * 50 parallel queries (`wall=116.1 ms`): `p50=69.06 ms`, `p95=111.06 ms`, `p99=114.39 ms` (well inside 150 ms recall deadline).

## 5. Remaining Open Items

* Confirm `shmemgraph` availability on PyPI and GitHub before initial repo creation.

* Pin exact Python version (recommended: Python 3.12+) and `google-genai` SDK version for Gemini 3.8 Live.

* Confirm Section 2b latency targets via the Phase 4 benchmark.

* Confirm the 400–600 ms pre-VAD injection window against VisionMate's live Gemini VAD silence configuration.