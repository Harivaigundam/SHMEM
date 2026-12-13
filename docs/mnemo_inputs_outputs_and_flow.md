# SHmemgraph (VisionMate Memory Library): Inputs, Outputs & Flow

Summary of the architecture described in `visionmate_memory_library_end_to_end_architecture_development_guide.md`.

`shmemgraph` is a standalone, Clean Architecture Python memory library for **Gemini Live (3.8+)**, targeting **0 ms perceived latency** and **10+ year recall**.

---

## 1. Inputs

### Session Connect / Auth
- `uid`, `session_id`, `auth_token`, `device_locale`

### Live Multimodal Stream (During Active Call)
- **Transcripts (`TurnEvent`):** `turn_id`, `partial_text` / `user_text`, `assistant_text` (Gemini Live `output_transcription`), `timestamp_ms`
- **Video keyframes:** downscaled JPEGs (<= 512 px, ~30 KB each) pushed into a 5-second ephemeral RAM `KeyframeRingBuffer`

### Manual User CRUD (REST API, Chart 5)
- `POST / PATCH / DELETE /api/v1/me/memory/{id}` and `DELETE /me/memory` (Forget All)
- Payload fields: `uid`, `record_id`, `text`, `topic`, `tags`, `exact_kv`, `sensitivity`, `pinned`

### Post-Session / Nightly Batch
- `full_transcript` (<= 9,000 chars), `stm_records[]`, `candidate_ltm[]`, `active_tags[]`

### Configuration
- `agent_config/memory.yaml` plus environment variable overrides (backends, `seed_tags`, `force_high_sensitivity_tags`, budgets, thresholds, TTLs)

---

## 2. Outputs

### To Gemini Live (LLM Context)
- **Immutable `system_instruction`** locked once at connect: LTM Core (<= 2,400 chars: pinned truths, allergies, active meds, profile, 150-char rolling 7-day digest) plus the grounding contract
- **Silent mid-turn deltas** via `send_client_content(..., turn_complete=False)`:
  - `[MEM turn=N domain=...]` blocks (<= 250 chars) with dated, precedence-ranked facts and explicit `MISSING` markers
  - `[MEM_OVERRIDE authority=user op=PATCH id=...]` blocks when a user edits or deletes a fact mid-call

### To Control Plane / Client (Split-Plane Mode)
- `(ephemeral_token, signed_vault_url, vault_version)`

### Storage & Caches (4-Tier Memory)

| Tier | Contents | Where |
|---|---|---|
| **Tier 0** Exact STM | Live session facts + 14-day lossless journal | Session RAM, encrypted `stm_journal.bin`, Redis checkpoint `session:{sid}:stm_ckpt` (15-min TTL) |
| **Tier 1** LTM Core | Pinned truths + 7-day digest | Redis `user:{uid}:core_ctx` + `ctx_version` (24h TTL), locked into `system_instruction` |
| **Tier 2** 10-Year Hippocampal Vault | Posting lists, 15-word gists, `exact_kv`, tombstones, overrides, byte-range pointers | Encrypted `hippocampus.vault` (~500 KB), synced by `vault_version` |
| **Tier 3** 10-Year Cold Cortex Archive | Deep narrative prose | Append-only `cortex.archive` (20-50 MB) in R2/GCS, read via HTTP `Range` |

### Structured Records
- `MemoryRecord` / `MemoryOp` with open `topic` and `tags`, lossless `exact_kv`, policy traits (`sensitivity`, `durability`, `safety_critical`), salience score `S`, and `int8[384]` embeddings (only for `normal` sensitivity; `high` is envelope-encrypted and never embedded)

### To Live Sessions (Invalidation Bus)
- 200-byte events `{uid, ctx_version, op, record_id, updated_record}` pushed to active sessions on manual edits

---

## 3. End-to-End Flow

### Step 1: Session Connect, LTM Core Hydration (Chart 1)
1. Client connects; `CoreCache.get_core(uid)` checks Redis (150 ms circuit breaker).
2. On a miss, load `LTM_CORE` records from `RecordStore`, fetch the user's DEK (one KMS call per user), decrypt locally, compile the Core and 7-day digest, and cache in Redis.
3. Lock `core_text` and the grounding contract into `system_instruction` once, preserving prompt prefix caching.
4. Hydrate the in-RAM index (`InRAMIndex` / `hippocampus.vault`).

### Step 2: Live Call, Predictive Retrieval "Shadow Brain" (Chart 2)
1. Partial transcripts go into a non-blocking `asyncio.Queue`.
2. **Stability gate:** 200 ms debounce, >= 2 domain tokens, relative time parsing (`"last week"` -> `7d`).
3. **3-stage cascade (< 3 ms):** O(1) tag/entity intersection -> BM25 -> `int8` vector search.
4. **Precision and precedence gate:** `score >= 0.72`, apply `tombstone_set` and `override_map`, skip already-injected IDs, verify `active_turn_id`.
5. **Precedence ladder:** Manual edit > Live STM > 14-day STM journal > LTM Core > Hippocampal Vault / Cold Archive.
6. **Silent injection:** `send_client_content(..., turn_complete=False)` roughly 400-600 ms before VAD silence, with an optional async 1 KB `Range` read from `cortex.archive`.

### Step 3: Live Call, STM Write and Deictic Fusion (Chart 3)
1. Turns and keyframes enqueue non-blockingly (drop-oldest, 5 s RAM ring buffer).
2. **Cue-word gate** skips ~80% of casual chatter at zero LLM cost.
3. **Deictic fusion router:**
   - Fast path (~85%): wait ~1.5 s for Gemini's `output_transcription` naming the object; text-only extraction.
   - Fallback (~15%): if the reply is vague, send one timestamp-matched JPEG to the sidecar LLM.
4. **Single-pass extraction** produces open `topic`/`tags`, `exact_kv`, and policy traits.
5. **Policy enforcement:** `PolicyEnforcer` forces `sensitivity="high"` for protected YAML tags and gates `safety_critical` facts at confidence >= 0.90.
6. Upsert into RAM immediately; checkpoint to Redis every 30 s or on new STM facts.

### Step 4: Manual Edits and Forget All (Chart 5)
1. `POST` / `PATCH` / `DELETE` writes to `RecordStore` and the vault delta log (`override_map` / `tombstone_set`). The 50 MB archive is never rewritten.
2. Recompile LTM Core; atomically update Redis (`INCR ctx_version` + `SETEX`).
3. Publish a 200-byte invalidation event; active calls patch RAM and inject `[MEM_OVERRIDE]`.
4. `DELETE /me/memory` (Forget All) destroys the user's KMS DEK (O(1) cryptographic erasure, < 20 ms), then deletes storage objects asynchronously.

### Step 5: Disconnect and Nightly Sleep Consolidation (Chart 4)
1. `SessionRuntime.__aexit__()` zero-fills the DEK and wipes RAM buffers immediately.
2. `SleepConsolidator` runs a single-pass LLM diff (`ADD` / `UPDATE` / `INVALIDATE` / `NOOP`) plus episodic summary.
3. Compute salience `S in [0, 1]`. Manual edits and safety-critical facts lock at `S = 1.0`. Records older than 14 days with `S < 0.65` compact into trend nodes, preserving `exact_kv`.
4. Embed `NORMAL` facts; envelope-encrypt `HIGH` facts and summaries.
5. Commit in one atomic batch, append to `cortex.archive`, and trigger LTM Core recompilation.

---

## 4. Salience Formula

$$S = \min\left(1.0,\; 0.35 \cdot A + 0.30 \cdot K + 0.20 \cdot N + 0.15 \cdot \frac{\ln(1 + R)}{3}\right)$$

- **A (Authority):** 1.0 manual edit or pin, 0.85 user-confirmed spoken fact, 0.50 inferred
- **K (Stakes):** 1.0 safety-critical or medical, 0.70 relationships, work, or milestones, 0.25 routine
- **N (Novelty):** 1.0 state change, 0.20 repeated routine
- **R (Recall count):** reconsolidation boost on each recall
