"""Ring 2 Public Facade: ShmemGraphEngine, ShmemGraphBuilder & SessionRuntime."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Mapping, Sequence
from datetime import datetime
from types import TracebackType

from shmemgraph.application.config import MemoryConfig
from shmemgraph.application.graph import (
    ExecutionTrace,
    GraphExecution,
    HydrateCoreState,
    HydrateDeepState,
    MutateState,
    build_hydrate_core_graph,
    build_hydrate_deep_graph,
    build_mutate_graph,
)
from shmemgraph.application.indexing import HippocampalIndex, InRAMMicroIndex, KeyframeRingBuffer
from shmemgraph.application.ports import (
    CheckpointCache,
    CoreCache,
    Embedder,
    EnvelopeEncryptor,
    InvalidationBus,
    LiveContextSink,
    RecordStore,
    SinglePassMemoryLLM,
    SummaryStore,
    VaultBlobStore,
)
from shmemgraph.application.services import (
    ConsolidateState,
    CoreCompiler,
    CrudService,
    PolicyEnforcer,
    ShadowBrain,
    SleepConsolidator,
)
from shmemgraph.domain.models import (
    Durability,
    ExactKVValue,
    MemoryRecord,
    OverrideOp,
    Sensitivity,
    TurnEvent,
)


class SessionRuntime:
    """Async context manager governing a live session with guaranteed DEK & RAM wipe."""

    def __init__(
        self,
        *,
        uid: str,
        session_id: str,
        config: MemoryConfig,
        record_store: RecordStore,
        summary_store: SummaryStore,
        core_cache: CoreCache,
        checkpoint_cache: CheckpointCache,
        invalidation_bus: InvalidationBus,
        encryptor: EnvelopeEncryptor,
        embedder: Embedder,
        llm: SinglePassMemoryLLM,
        policy_enforcer: PolicyEnforcer,
        core_compiler: CoreCompiler,
        live_sink: LiveContextSink,
        is_reconnect: bool = False,
    ) -> None:
        self._uid = uid
        self._session_id = session_id
        self._config = config
        self._records = record_store
        self._summaries = summary_store
        self._core_cache = core_cache
        self._ckpt_cache = checkpoint_cache
        self._bus = invalidation_bus
        self._encryptor = encryptor
        self._embedder = embedder
        self._llm = llm
        self._enforcer = policy_enforcer
        self._compiler = core_compiler
        self._sink = live_sink
        self._is_reconnect = is_reconnect

        self._index = InRAMMicroIndex(
            dimensions=embedder.dimensions,
            max_records=config.retrieval.max_in_ram_records,
            vector_weight=config.retrieval.hybrid_weights.vector,
            bm25_weight=config.retrieval.hybrid_weights.bm25,
        )
        self._ring_buffer = KeyframeRingBuffer(
            window_seconds=config.multimodal.keyframe_ring_buffer_seconds,
            max_frames=config.multimodal.keyframe_ring_buffer_seconds,
        )
        self._shadow_brain = ShadowBrain(
            uid=uid,
            session_id=session_id,
            config=config,
            index=self._index,
            ring_buffer=self._ring_buffer,
            embedder=embedder,
            llm=llm,
            policy_enforcer=policy_enforcer,
            live_sink=live_sink,
            checkpoint_cache=checkpoint_cache,
        )

        self._dek: bytearray | None = None
        self._hydrate_core_trace: ExecutionTrace | None = None
        self._hydrate_deep_trace: ExecutionTrace | None = None
        self._deep_task: asyncio.Task[None] | None = None
        self._invalidation_task: asyncio.Task[None] | None = None

    @property
    def index(self) -> InRAMMicroIndex:
        return self._index

    @property
    def ring_buffer(self) -> KeyframeRingBuffer:
        return self._ring_buffer

    @property
    def shadow_brain(self) -> ShadowBrain:
        return self._shadow_brain

    @property
    def hydrate_core_trace(self) -> ExecutionTrace | None:
        return self._hydrate_core_trace

    @property
    def hydrate_deep_trace(self) -> ExecutionTrace | None:
        return self._hydrate_deep_trace

    def push_turn(self, event: TurnEvent) -> None:
        """Non-blocking Lane-1 enqueue (0 ms voice impact)."""
        self._shadow_brain.push_turn_nowait(event)

    def push_keyframe(self, *, timestamp_ms: int, jpeg_bytes: bytes) -> None:
        """Push a downscaled JPEG into the 5-second ephemeral RAM ring buffer."""
        self._ring_buffer.push(timestamp_ms=timestamp_ms, jpeg_bytes=jpeg_bytes)

    async def wait_deep_hydrated(self) -> None:
        """Await background Graph 1b hydration (useful for tests & diagnostics)."""
        if self._deep_task is not None:
            await self._deep_task

    async def __aenter__(self) -> SessionRuntime:
        # Graph 1a (hydrate_core): MUST finish before first audio so system_instruction is locked.
        core_graph = build_hydrate_core_graph(
            config=self._config,
            core_cache=self._core_cache,
            record_store=self._records,
            summary_store=self._summaries,
            encryptor=self._encryptor,
            core_compiler=self._compiler,
            live_sink=self._sink,
        )
        core_exec = await core_graph.ainvoke(HydrateCoreState(uid=self._uid))
        self._hydrate_core_trace = core_exec.trace
        self._dek = core_exec.state.dek

        # Graph 1b (hydrate_deep): runs parallel with first audio.
        self._deep_task = asyncio.create_task(self._run_hydrate_deep())
        self._shadow_brain.start()
        self._invalidation_task = asyncio.create_task(self._listen_invalidations())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        # Guaranteed finally: cancel background tasks, zero-fill DEK, wipe all RAM buffers.
        try:
            await self._shadow_brain.stop()
            for task in (self._deep_task, self._invalidation_task):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
        finally:
            self.wipe()

    def wipe(self) -> None:
        """Zero-fill DEK bytearray in place and clear all session RAM buffers."""
        if self._dek is not None:
            for i in range(len(self._dek)):
                self._dek[i] = 0
            self._dek = None
        self._index.wipe()
        self._ring_buffer.wipe()
        self._shadow_brain.wipe()

    async def _run_hydrate_deep(self) -> None:
        deep_graph = build_hydrate_deep_graph(
            record_store=self._records,
            checkpoint_cache=self._ckpt_cache,
            embedder=self._embedder,
            policy_enforcer=self._enforcer,
            index=self._index,
        )
        deep_exec = await deep_graph.ainvoke(
            HydrateDeepState(
                uid=self._uid,
                session_id=self._session_id,
                is_reconnect=self._is_reconnect,
            )
        )
        self._hydrate_deep_trace = deep_exec.trace
        if deep_exec.state.checkpoint is not None:
            self._shadow_brain.restore_checkpoint(deep_exec.state.checkpoint)

    async def _listen_invalidations(self) -> None:
        async for evt in self._bus.subscribe_invalidations(self._uid):
            await self._shadow_brain.apply_live_invalidation(evt)


class ShmemGraphEngine:
    """Top-level facade wiring all 6 SHmemgraph memory flows."""

    def __init__(
        self,
        *,
        config: MemoryConfig,
        record_store: RecordStore,
        summary_store: SummaryStore,
        core_cache: CoreCache,
        checkpoint_cache: CheckpointCache,
        invalidation_bus: InvalidationBus,
        encryptor: EnvelopeEncryptor,
        embedder: Embedder,
        llm: SinglePassMemoryLLM,
        vault_blob_store: VaultBlobStore | None = None,
    ) -> None:
        self._config = config
        self._records = record_store
        self._summaries = summary_store
        self._core_cache = core_cache
        self._ckpt_cache = checkpoint_cache
        self._bus = invalidation_bus
        self._encryptor = encryptor
        self._embedder = embedder
        self._llm = llm
        self._vault_blobs = vault_blob_store

        self._enforcer = PolicyEnforcer(config.policy_guardrails)
        self._compiler = CoreCompiler(config.core_budget)
        self._crud = CrudService(
            record_store=record_store,
            summary_store=summary_store,
            core_cache=core_cache,
            invalidation_bus=invalidation_bus,
            encryptor=encryptor,
            policy_enforcer=self._enforcer,
            core_compiler=self._compiler,
            vault_blob_store=vault_blob_store,
        )
        self._consolidator = SleepConsolidator(
            config=config,
            record_store=record_store,
            summary_store=summary_store,
            core_cache=core_cache,
            encryptor=encryptor,
            embedder=embedder,
            llm=llm,
            policy_enforcer=self._enforcer,
            core_compiler=self._compiler,
        )
        self._mutate_graph = build_mutate_graph(crud_service=self._crud)

    @property
    def config(self) -> MemoryConfig:
        return self._config

    @property
    def crud(self) -> CrudService:
        return self._crud

    def open_session(
        self,
        *,
        uid: str,
        session_id: str,
        live_sink: LiveContextSink,
        is_reconnect: bool = False,
    ) -> SessionRuntime:
        """Return an async context manager for a live multimodal session."""
        return SessionRuntime(
            uid=uid,
            session_id=session_id,
            config=self._config,
            record_store=self._records,
            summary_store=self._summaries,
            core_cache=self._core_cache,
            checkpoint_cache=self._ckpt_cache,
            invalidation_bus=self._bus,
            encryptor=self._encryptor,
            embedder=self._embedder,
            llm=self._llm,
            policy_enforcer=self._enforcer,
            core_compiler=self._compiler,
            live_sink=live_sink,
            is_reconnect=is_reconnect,
        )

    async def consolidate_session(
        self,
        *,
        uid: str,
        session_id: str,
        transcript: str,
        stm_records: Sequence[MemoryRecord],
        now: datetime | None = None,
    ) -> GraphExecution[ConsolidateState]:
        """Run Graph 4 (post-session Sleep Consolidation)."""
        return await self._consolidator.consolidate_session(
            uid=uid,
            session_id=session_id,
            transcript=transcript,
            stm_records=stm_records,
            now=now,
        )

    async def mutate_memory(
        self,
        *,
        uid: str,
        op: OverrideOp,
        record_id: str | None = None,
        text: str | None = None,
        topic: str | None = None,
        tags: Sequence[str] | None = None,
        exact_kv: Mapping[str, ExactKVValue] | None = None,
        sensitivity: Sensitivity | None = None,
        durability: Durability | None = None,
        safety_critical: bool | None = None,
        pinned: bool | None = None,
        hippocampal: HippocampalIndex | None = None,
        now: datetime | None = None,
    ) -> GraphExecution[MutateState]:
        """Run Graph 5 (Chart 5 manual POST/PATCH/DELETE + live sync)."""
        return await self._mutate_graph.ainvoke(
            MutateState(
                uid=uid,
                op=op,
                record_id=record_id,
                text=text,
                topic=topic,
                tags=tags,
                exact_kv=exact_kv,
                sensitivity=sensitivity,
                durability=durability,
                safety_critical=safety_critical,
                pinned=pinned,
                hippocampal=hippocampal,
                now=now,
            )
        )

    async def forget_all(
        self,
        uid: str,
        *,
        hippocampal: HippocampalIndex | None = None,
    ) -> GraphExecution[MutateState]:
        """Run Graph 5 Forget All branch (O(1) cryptographic erasure + purge)."""
        return await self._mutate_graph.ainvoke(
            MutateState(uid=uid, forget_all=True, hippocampal=hippocampal)
        )


class ShmemGraphBuilder:
    """Dependency-Inversion builder assembling ShmemGraphEngine from injected Ring 2 ports."""

    def __init__(self, config: MemoryConfig | None = None) -> None:
        self._config = config or MemoryConfig()
        self._record_store: RecordStore | None = None
        self._summary_store: SummaryStore | None = None
        self._core_cache: CoreCache | None = None
        self._checkpoint_cache: CheckpointCache | None = None
        self._invalidation_bus: InvalidationBus | None = None
        self._encryptor: EnvelopeEncryptor | None = None
        self._embedder: Embedder | None = None
        self._llm: SinglePassMemoryLLM | None = None
        self._vault_blob_store: VaultBlobStore | None = None

    def with_record_store(self, store: RecordStore) -> ShmemGraphBuilder:
        self._record_store = store
        return self

    def with_summary_store(self, store: SummaryStore) -> ShmemGraphBuilder:
        self._summary_store = store
        return self

    def with_core_cache(self, cache: CoreCache) -> ShmemGraphBuilder:
        self._core_cache = cache
        return self

    def with_checkpoint_cache(self, cache: CheckpointCache) -> ShmemGraphBuilder:
        self._checkpoint_cache = cache
        return self

    def with_invalidation_bus(self, bus: InvalidationBus) -> ShmemGraphBuilder:
        self._invalidation_bus = bus
        return self

    def with_encryptor(self, encryptor: EnvelopeEncryptor) -> ShmemGraphBuilder:
        self._encryptor = encryptor
        return self

    def with_embedder(self, embedder: Embedder) -> ShmemGraphBuilder:
        self._embedder = embedder
        return self

    def with_llm(self, llm: SinglePassMemoryLLM) -> ShmemGraphBuilder:
        self._llm = llm
        return self

    def with_vault_blob_store(self, store: VaultBlobStore) -> ShmemGraphBuilder:
        self._vault_blob_store = store
        return self

    def build(self) -> ShmemGraphEngine:
        required: dict[str, object | None] = {
            "record_store": self._record_store,
            "summary_store": self._summary_store,
            "core_cache": self._core_cache,
            "checkpoint_cache": self._checkpoint_cache,
            "invalidation_bus": self._invalidation_bus,
            "encryptor": self._encryptor,
            "embedder": self._embedder,
            "llm": self._llm,
        }
        missing = [name for name, val in required.items() if val is None]
        if missing:
            raise ValueError(f"ShmemGraphBuilder missing required ports: {', '.join(missing)}")

        assert self._record_store is not None
        assert self._summary_store is not None
        assert self._core_cache is not None
        assert self._checkpoint_cache is not None
        assert self._invalidation_bus is not None
        assert self._encryptor is not None
        assert self._embedder is not None
        assert self._llm is not None

        return ShmemGraphEngine(
            config=self._config,
            record_store=self._record_store,
            summary_store=self._summary_store,
            core_cache=self._core_cache,
            checkpoint_cache=self._checkpoint_cache,
            invalidation_bus=self._invalidation_bus,
            encryptor=self._encryptor,
            embedder=self._embedder,
            llm=self._llm,
            vault_blob_store=self._vault_blob_store,
        )
