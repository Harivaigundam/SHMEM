# SHmemgraph (`shmemgraph`)

Clean Architecture, graph-driven multimodal memory library for real-time AI agents (Gemini Live + GCP).

## Architecture & Build Plan

- Master architecture blueprint: `visionmate_memory_library_end_to_end_architecture_development_guide.md`
- Phased build plan (v1 GCP MVP -> v2 1M-user Split-Plane): `docs/memory_library_build_plan_v1_mvp_v2_scale.md`
- Inputs, outputs & flow summary: `docs/mnemo_inputs_outputs_and_flow.md`

## Core Design

- **Zero optional SDK lock-in in core:** Core depends only on `pydantic>=2.0`.
- **Clean Architecture rings:**
  - `src/shmemgraph/domain/` — Ring 1 pure models, salience/precedence math, grounding formatters (zero I/O)
  - `src/shmemgraph/application/` — Ring 2 segregated Protocol ports, lightweight async graph runner, in-RAM indexing, services
  - `src/shmemgraph/adapters/` — Ring 3 pluggable adapters (`local`, `gcp`, `redis`, `onnx`, `gemini`, `langgraph`)
- **GCP-first v1 MVP:** Firestore, Cloud KMS (1 DEK/user), Redis, ONNX MiniLM `int8`, Gemini Live (`google-genai`).

## Development (Phase 1+)

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pytest
```
