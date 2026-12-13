"""Ring 2 declarative flow graph builders for Graphs 1a, 1b, and 5."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from shmemgraph.application.config import MemoryConfig
from shmemgraph.application.graph.runner import END, CompiledGraph, StateGraph
from shmemgraph.application.indexing import HippocampalIndex, InRAMMicroIndex
from shmemgraph.application.ports import (
    CheckpointCache,
    CoreCache,
    Embedder,
    EnvelopeEncryptor,
    LiveContextSink,
    RecordStore,
    StmCheckpoint,
    SummaryStore,
)
from shmemgraph.application.services.core_compiler import CoreCompiler
from shmemgraph.application.services.crud_service import CrudService
from shmemgraph.application.services.policy_enforcer import PolicyEnforcer
from shmemgraph.domain.models import (
    Durability,
    ExactKVValue,
    MemoryRecord,
    MemoryTier,
    OverrideOp,
    Sensitivity,
)


@dataclass
class HydrateCoreState:
    """State for Graph 1a (hydrate_core — blocking before init_session)."""

    uid: str
    cache_hit: bool = False
    core_text: str = ""
    ctx_version: int = 0
    core_records: list[MemoryRecord] = field(default_factory=list)
    dek: bytearray | None = None
    system_instruction: str = ""


@dataclass
class HydrateDeepState:
    """State for Graph 1b (hydrate_deep — parallel with first audio)."""

    uid: str
    session_id: str
    is_reconnect: bool = False
    deep_records: list[MemoryRecord] = field(default_factory=list)
    checkpoint: StmCheckpoint | None = None
    hydrated_count: int = 0


@dataclass
class MutateState:
    """State for Graph 5 (mutate — Chart 5 REST CRUD & Forget All)."""

    uid: str
    op: OverrideOp | None = None
    forget_all: bool = False
    record_id: str | None = None
    text: str | None = None
    topic: str | None = None
    tags: Sequence[str] | None = None
    exact_kv: Mapping[str, ExactKVValue] | None = None
    sensitivity: Sensitivity | None = None
    durability: Durability | None = None
    safety_critical: bool | None = None
    pinned: bool | None = None
    hippocampal: HippocampalIndex | None = None
    now: datetime | None = None
    result_record: MemoryRecord | None = None


def build_hydrate_core_graph(
    *,
    config: MemoryConfig,
    core_cache: CoreCache,
    record_store: RecordStore,
    summary_store: SummaryStore,
    encryptor: EnvelopeEncryptor,
    core_compiler: CoreCompiler,
    live_sink: LiveContextSink,
) -> CompiledGraph[HydrateCoreState]:
    """Build Graph 1a: check_cache (150 ms breaker) -> miss fallback -> lock_prompt."""
    g: StateGraph[HydrateCoreState] = StateGraph("hydrate_core")
    breaker_s = config.multimodal.redis_circuit_breaker_ms / 1000.0

    async def check_cache(s: HydrateCoreState) -> HydrateCoreState:
        try:
            snap = await asyncio.wait_for(core_cache.get_core(s.uid), timeout=breaker_s)
        except (TimeoutError, Exception):
            snap = None
        if snap is not None:
            s.cache_hit = True
            s.core_text = snap.core_text
            s.ctx_version = snap.ctx_version
        return s

    async def load_core_records(s: HydrateCoreState) -> HydrateCoreState:
        s.core_records = await record_store.list_records(
            s.uid, tiers=[MemoryTier.LTM_CORE], active_only=True
        )
        return s

    async def unwrap_dek_decrypt(s: HydrateCoreState) -> HydrateCoreState:
        # 1 KMS unwrap per user (held in SessionRuntime & guaranteed zero-filled on __aexit__).
        s.dek = await encryptor.get_or_create_user_dek(s.uid)
        return s

    async def compile_core(s: HydrateCoreState) -> HydrateCoreState:
        recent_summaries = await summary_store.list_recent_summaries(s.uid, days=7)
        s.core_text = core_compiler.compile_core(s.core_records, recent_summaries)
        return s

    async def publish_core(s: HydrateCoreState) -> HydrateCoreState:
        with contextlib.suppress(TimeoutError, Exception):
            s.ctx_version = await asyncio.wait_for(
                core_cache.publish_core(s.uid, s.core_text),
                timeout=breaker_s,
            )
        return s

    async def lock_prompt(s: HydrateCoreState) -> HydrateCoreState:
        s.system_instruction = core_compiler.build_system_instruction(s.core_text)
        await live_sink.lock_system_instruction(s.system_instruction)
        return s

    g.add_node("check_cache", check_cache)
    g.add_node("load_core_records", load_core_records)
    g.add_node("unwrap_dek_decrypt", unwrap_dek_decrypt)
    g.add_node("compile_core", compile_core)
    g.add_node("publish_core", publish_core)
    g.add_node("lock_prompt", lock_prompt)
    g.set_entry_point("check_cache")
    g.add_conditional_edges(
        "check_cache",
        lambda s: "hit" if s.cache_hit else "miss",
        {"hit": "lock_prompt", "miss": "load_core_records"},
    )
    g.add_edge("load_core_records", "unwrap_dek_decrypt")
    g.add_edge("unwrap_dek_decrypt", "compile_core")
    g.add_edge("compile_core", "publish_core")
    g.add_edge("publish_core", "lock_prompt")
    g.add_edge("lock_prompt", END)
    return g.compile()


def build_hydrate_deep_graph(
    *,
    record_store: RecordStore,
    checkpoint_cache: CheckpointCache,
    embedder: Embedder,
    policy_enforcer: PolicyEnforcer,
    index: InRAMMicroIndex,
) -> CompiledGraph[HydrateDeepState]:
    """Build Graph 1b: load_deep_records -> (optional restore_stm_ckpt) -> hydrate_in_ram_index."""
    g: StateGraph[HydrateDeepState] = StateGraph("hydrate_deep")

    async def load_deep_records(s: HydrateDeepState) -> HydrateDeepState:
        s.deep_records = await record_store.list_records(
            s.uid,
            tiers=[MemoryTier.LTM_DEEP, MemoryTier.STM_JOURNAL],
            active_only=True,
        )
        return s

    async def restore_stm_ckpt(s: HydrateDeepState) -> HydrateDeepState:
        s.checkpoint = await checkpoint_cache.get_stm_ckpt(s.session_id)
        return s

    async def hydrate_in_ram_index(s: HydrateDeepState) -> HydrateDeepState:
        normal_recs = [r for r in s.deep_records if policy_enforcer.can_embed(r)]
        vec_map: dict[str, bytes] = {}
        if normal_recs:
            vecs = await embedder.encode_int8([r.text for r in normal_recs])
            vec_map = {r.record_id: v for r, v in zip(normal_recs, vecs, strict=True)}
        index.hydrate([(r, vec_map.get(r.record_id)) for r in s.deep_records])
        s.hydrated_count = index.size
        return s

    g.add_node("load_deep_records", load_deep_records)
    g.add_node("restore_stm_ckpt", restore_stm_ckpt)
    g.add_node("hydrate_in_ram_index", hydrate_in_ram_index)
    g.set_entry_point("load_deep_records")
    g.add_conditional_edges(
        "load_deep_records",
        lambda s: "reconnect" if s.is_reconnect else "fresh",
        {"reconnect": "restore_stm_ckpt", "fresh": "hydrate_in_ram_index"},
    )
    g.add_edge("restore_stm_ckpt", "hydrate_in_ram_index")
    g.add_edge("hydrate_in_ram_index", END)
    return g.compile()


def build_mutate_graph(*, crud_service: CrudService) -> CompiledGraph[MutateState]:
    """Build Graph 5: validate -> Forget All | POST/PATCH/DELETE via CrudService."""
    g: StateGraph[MutateState] = StateGraph("mutate")

    async def validate(s: MutateState) -> MutateState:
        if not s.uid:
            raise ValueError("MutateState requires non-empty uid.")
        if not s.forget_all and s.op is None:
            raise ValueError("MutateState requires op when forget_all is False.")
        return s

    async def destroy_dek_and_purge(s: MutateState) -> MutateState:
        await crud_service.forget_all(s.uid, hippocampal=s.hippocampal)
        return s

    async def apply_crud_mutation(s: MutateState) -> MutateState:
        if s.op == OverrideOp.POST:
            if not s.text or not s.topic or not s.tags:
                raise ValueError("POST mutation requires text, topic, and tags.")
            s.result_record = await crud_service.create_memory(
                uid=s.uid,
                text=s.text,
                topic=s.topic,
                tags=s.tags,
                exact_kv=s.exact_kv,
                sensitivity=s.sensitivity or Sensitivity.NORMAL,
                durability=s.durability or Durability.EVOLVING,
                safety_critical=bool(s.safety_critical),
                pinned=bool(s.pinned),
                record_id=s.record_id,
                hippocampal=s.hippocampal,
                now=s.now,
            )
        elif s.op == OverrideOp.PATCH:
            if not s.record_id:
                raise ValueError("PATCH mutation requires record_id.")
            s.result_record = await crud_service.patch_memory(
                uid=s.uid,
                record_id=s.record_id,
                text=s.text,
                topic=s.topic,
                tags=s.tags,
                exact_kv=s.exact_kv,
                sensitivity=s.sensitivity,
                durability=s.durability,
                safety_critical=s.safety_critical,
                pinned=s.pinned,
                hippocampal=s.hippocampal,
                now=s.now,
            )
        elif s.op == OverrideOp.DELETE:
            if not s.record_id:
                raise ValueError("DELETE mutation requires record_id.")
            await crud_service.delete_memory(
                uid=s.uid,
                record_id=s.record_id,
                hippocampal=s.hippocampal,
                now=s.now,
            )
        return s

    g.add_node("validate", validate)
    g.add_node("destroy_dek_and_purge", destroy_dek_and_purge)
    g.add_node("apply_crud_mutation", apply_crud_mutation)
    g.set_entry_point("validate")
    g.add_conditional_edges(
        "validate",
        lambda s: "forget_all" if s.forget_all else "crud",
        {"forget_all": "destroy_dek_and_purge", "crud": "apply_crud_mutation"},
    )
    g.add_edge("destroy_dek_and_purge", END)
    g.add_edge("apply_crud_mutation", END)
    return g.compile()
