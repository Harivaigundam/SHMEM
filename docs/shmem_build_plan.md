# SHMEM Build Plan *(Superseded)*

> **Note:** Superseded by `docs/memory_library_build_plan_v1_mvp_v2_scale.md` (locked package name: `SHmemgraph` / `shmemgraph`). Kept for historical reference.

SHMEM is the VisionMate memory library, built as a LangGraph-style Python library. Architecture reference: `visionmate_memory_library_end_to_end_architecture_development_guide.md`.

---

## 1. Decisions

- **Name:** `shmem` (package `src/shmem/`, classes `ShmemEngine`, `ShmemEngineBuilder`). Check PyPI and GitHub for `shmem` before publishing; OpenSHMEM is an existing parallel-programming library with that name.
- **Graph runtime:** Small built-in graph runner in Ring 2 (core stays `pydantic`-only). Optional LangGraph adapter in an extra. *Final choice pending.*

---

## 2. Why a Graph Model

- Each memory flow (connect, recall, capture, consolidate, CRUD) is a sequence of steps with branches (cache hit or miss, fast or fallback path, precedence checks). A graph makes those branches explicit and testable.
- Each node is a small pure function over a typed state object. Side effects go only through ports (Protocols), so nodes can be unit-tested without cloud services.
- Checkpoints (Redis `session:{sid}:stm_ckpt`) act as the graph checkpointer, so a reconnect resumes where the session left off.
- Checkpoints are written **per turn** and on the 30 s timer, **not per node**. Per-node writes would add a Redis round-trip to every step on the recall path.

---

## 2a. Latency Rules

These rules apply to every graph. The targets in section 2b are **proposed** and must be confirmed by the Phase 4 benchmark before they become gates.

1. **Benchmark with the real embedder early.** The Phase 4 gate uses the ONNX MiniLM model and a realistic data size. `HashEmbedder` results are never used as latency evidence.
2. **Time every node.** The graph runner records wall-clock duration per node (p50 and p95) into a trace. Every graph run emits this trace, so slow steps are visible without a profiler.
3. **Recall runs on its own task with a deadline.** If the recall graph misses its deadline, the memory is dropped for that turn or deferred to the next turn. The voice path never awaits recall.
4. **Checkpoint per turn, not per node.** See section 2.
5. **Warm the ONNX session at connect.** The model is loaded and run once with a dummy input during connect, so the first real query does not pay the load cost.

---

## 2b. Latency Budget (Proposed)

Injection must land inside the window of roughly 400–600 ms before VAD silence. The 200 ms stability debounce uses part of that window.

| Stage | Proposed Budget (p95) | Measured In | Notes |
|---|---|---|---|
| Stability gate debounce | 200 ms | Phase 5 | Already inside the injection window; not counted against the recall deadline |
| Query embedding (ONNX MiniLM, warm) | ≤ 10 ms | Phase 4 | Benchmark on CPU; target to be confirmed |
| Cascade search (1,000 records, excluding embedding) | ≤ 3 ms | Phase 4 | Stages 1–3 (tag map, BM25, int8 dot product); query embedding is measured separately above |
| Recall core (embedding + cascade) | ≤ 13 ms | Phase 4 | Sum of the two rows above |
| Precedence filter and pack | ≤ 1 ms | Phase 5 | Pure logic |
| Silent injection send | ≤ 5 ms | Phase 5 | `send_client_content` call |
| **Recall deadline** (after debounce) | **≤ 150 ms** | Phase 5 | Hard cap; past this, drop or defer per rule 3 |
| Connect hydrate, cache hit | ≤ 2 ms | Phase 7 | Redis `MGET` |
| Connect hydrate, cache miss | Not on voice path; parallel with first audio | Phase 7 | Firestore read + KMS + compile |
| Checkpoint write | Not on recall path | Phase 5 | Per turn or 30 s timer |

**Per-turn recall total (after debounce):** target ≤ 20 ms p95, with a hard deadline of 150 ms.

---

## 3. Graphs

| Flow (Guide Chart) | Graph | Nodes (with branches) |
|---|---|---|
| 1. Connect | `hydrate_core` | `check_cache` → hit: `lock_prompt`; miss: `load_records` → `decrypt` → `compile_core` → `publish` → `lock_prompt` |
| 2. Shadow Brain | `recall` | `stability_gate` → `cascade_search` → `precedence_filter` → `inject_silent` |
| 3. STM write | `capture` | `cue_gate` → `deictic_router` (fast or fallback) → `extract` → `policy` → `ram_upsert` → `checkpoint` |
| 4. Consolidation | `consolidate` | `load_bundle` → `diff` → `policy` → `salience_embed` → `encrypt` → `commit` → `recompile_core` |
| 5. CRUD | `mutate` | `validate` → `persist_tombstone` → `recompile_core` → `publish_invalidation` |

---

## 4. Process (Inside-Out Phases)

Each phase must pass its gate before the next begins. Per phase: write gate tests first (TDD), implement, run gate, review.

| Phase | Scope | Gate |
|---|---|---|
| 0. Decisions | Name, graph runtime, Python version, Gemini SDK | Decisions recorded in this doc |
| 1. Scaffold | `pyproject.toml` (core: `pydantic>=2.0`; extras: `gcp`, `redis`, `onnx`, `gemini`, `dev`) | `pytest` runs with no SDKs installed |
| 2. Ring 1 Domain | `models.py`, `policies.py` (salience, 5-level precedence), `grounding.py` | 100% unit coverage on salience math, precedence, tombstone suppression |
| 3. Ring 2 Ports & Policy | Protocols, `config.py` (`memory.yaml` loader), `policy_enforcer.py` | `sensitivity="normal"` with tag `allergy` is upgraded to `high` |
| 4. Ring 2 Indexing & CRUD | `micro_index.py`, `hippocampal.py`, `ring_buffer.py`, `core_compiler.py`, `crud_service.py`; **latency gate** (see below) | Benchmark with the real ONNX MiniLM embedder and a realistic data size (1,000 records). Cascade search p95 ≤ 3 ms (excluding embedding), query embedding p95 ≤ 10 ms, RAM < 0.6 MB (per section 2b). Results recorded in this doc |
| 5. Ring 2 Graphs & Services | Graph runner with per-node timing trace, five graphs, `shadow_brain.py` (recall on its own task with deadline), `consolidator.py`, `engine.py` (`SessionRuntime`) | No blocking on live lane; recall deadline enforced (drop or defer on miss); per-node trace emitted; checkpoints per turn only; RAM empty after `async with` exits |
| 6. Ring 3 Local Adapters | SQLite store, in-memory cache, local AES, hash embedder, mock LLM; `tests/contracts/`; 20-transcript eval | All contract tests pass; zero hallucinated dates or dosages. **Hash embedder results are functional only, not latency evidence** |
| 7. Ring 3 Prod & VisionMate | GCP, Redis (150 ms circuit breaker), ONNX (session warmed at connect), Gemini adapters; wire into `stream.py` and `personal.py` | End-to-end Gemini call with no audio regression; injection lands inside the window on the p95 run; Redis timeout degrades to `RecordStore` |

**Phase 4 latency gate, in detail:**
- Build a 1,000-record fixture with realistic text lengths and tag distribution.
- Load the real ONNX MiniLM model once, then run 1,000+ queries.
- Report p50, p95, and p99 for query embedding, each cascade stage, and the total.
- Gate fails if cascade search p95 exceeds 3 ms or query embedding p95 exceeds 10 ms. If it fails, record the stage breakdown and revisit the budget in section 2b before continuing. Do not silently relax the target.

---

## 5. Open Items

- Final graph runtime choice (own runner vs. LangGraph dependency).
- Name availability check for `shmem`.
- Confirm Python version and Gemini SDK version.
- Confirm the latency targets in section 2b with the Phase 4 benchmark. The numbers are proposals until then.
- Confirm the injection window (400–600 ms before VAD silence) against the Gemini Live VAD settings.
- Decide the policy for a missed recall deadline: drop the memory or defer it to the next turn. Defer only if the memory is still relevant.
