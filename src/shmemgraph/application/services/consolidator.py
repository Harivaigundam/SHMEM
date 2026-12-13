"""Ring 2 SleepConsolidator: Graph 4 post-session & nightly Sleep Consolidation."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from shmemgraph.application.config import MemoryConfig
from shmemgraph.application.graph.runner import (
    END,
    CompiledGraph,
    GraphExecution,
    StateGraph,
)
from shmemgraph.application.ports import (
    ConsolidationResult,
    CoreCache,
    Embedder,
    EncryptedPayload,
    EnvelopeEncryptor,
    RecordStore,
    SinglePassMemoryLLM,
    SummaryStore,
)
from shmemgraph.application.services.core_compiler import CoreCompiler
from shmemgraph.application.services.policy_enforcer import PolicyEnforcer
from shmemgraph.domain.models import (
    EpisodicSummary,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    Sensitivity,
)
from shmemgraph.domain.policies import DomainStakes, SalienceInputs, SalienceScorer


@dataclass
class ConsolidateState:
    """Mutable typed state passed through Graph 4 (consolidate)."""

    uid: str
    session_id: str
    transcript: str
    stm_records: list[MemoryRecord]
    now: datetime
    candidate_ltm: list[MemoryRecord] = field(default_factory=list)
    active_tags: list[str] = field(default_factory=list)
    raw_result: ConsolidationResult | None = None
    validated_ops: list[MemoryOp] = field(default_factory=list)
    embeddings: dict[str, bytes] = field(default_factory=dict)
    encrypted_facts: dict[str, EncryptedPayload] = field(default_factory=dict)
    summary: EpisodicSummary | None = None
    encrypted_summary: EncryptedPayload | None = None
    ctx_version: int = 0


class SleepConsolidator:
    """Executes Graph 4: single-pass diff protecting Rank-1 USER_MANUAL, salience & commit."""

    def __init__(
        self,
        *,
        config: MemoryConfig,
        record_store: RecordStore,
        summary_store: SummaryStore,
        core_cache: CoreCache,
        encryptor: EnvelopeEncryptor,
        embedder: Embedder,
        llm: SinglePassMemoryLLM,
        policy_enforcer: PolicyEnforcer,
        core_compiler: CoreCompiler,
    ) -> None:
        self._config = config
        self._records = record_store
        self._summaries = summary_store
        self._core_cache = core_cache
        self._encryptor = encryptor
        self._embedder = embedder
        self._llm = llm
        self._enforcer = policy_enforcer
        self._compiler = core_compiler
        self._salience = SalienceScorer()
        self._graph = self._build_graph()

    async def consolidate_session(
        self,
        *,
        uid: str,
        session_id: str,
        transcript: str,
        stm_records: Sequence[MemoryRecord],
        now: datetime | None = None,
    ) -> GraphExecution[ConsolidateState]:
        """Run Graph 4 (consolidate) end-to-end and return state + per-node trace."""
        ts = now.astimezone(UTC) if now is not None else datetime.now(tz=UTC)
        max_chars = self._config.sleep_consolidation.max_transcript_chars
        bounded_transcript = transcript[:max_chars]
        state = ConsolidateState(
            uid=uid,
            session_id=session_id,
            transcript=bounded_transcript,
            stm_records=list(stm_records),
            now=ts,
        )
        return await self._graph.ainvoke(state)

    def _build_graph(self) -> CompiledGraph[ConsolidateState]:
        g: StateGraph[ConsolidateState] = StateGraph("consolidate")

        async def load_bundle(s: ConsolidateState) -> ConsolidateState:
            s.candidate_ltm = await self._records.list_records(s.uid, active_only=True)
            tag_set: set[str] = set(self._config.taxonomy.seed_tags)
            for rec in s.candidate_ltm:
                tag_set.update(rec.tags)
            for rec in s.stm_records:
                tag_set.update(rec.tags)
            s.active_tags = sorted(tag_set)
            return s

        async def single_pass_diff(s: ConsolidateState) -> ConsolidateState:
            s.raw_result = await self._llm.consolidate_session(
                uid=s.uid,
                session_id=s.session_id,
                transcript=s.transcript,
                stm_records=s.stm_records,
                candidate_ltm=s.candidate_ltm,
                active_tags=s.active_tags,
            )
            return s

        async def policy_and_salience(s: ConsolidateState) -> ConsolidateState:
            assert s.raw_result is not None
            manual_ids = {
                r.record_id for r in s.candidate_ltm if r.source == MemorySource.USER_MANUAL
            }
            validated: list[MemoryOp] = []
            for op in s.raw_result.ops:
                if op.op == MemoryOpType.NOOP:
                    continue
                # Hard protection: automated consolidation NEVER mutates Rank-1 USER_MANUAL facts.
                if (
                    op.op in (MemoryOpType.UPDATE, MemoryOpType.INVALIDATE)
                    and op.target_record_id in manual_ids
                ):
                    continue

                if op.record is not None:
                    enforced = self._enforcer.enforce(op.record)
                    stakes = (
                        DomainStakes.HIGH
                        if enforced.policy.safety_critical
                        or enforced.policy.sensitivity == Sensitivity.HIGH
                        else DomainStakes.MEDIUM
                    )
                    sal = self._salience.score(
                        SalienceInputs(
                            source=enforced.source,
                            stakes=stakes,
                            is_state_change=True,
                            recall_count=enforced.recall_count,
                            pinned=enforced.pinned,
                            safety_critical=enforced.policy.safety_critical,
                            needs_review=enforced.policy.needs_review,
                        )
                    )
                    scored_rec = enforced.model_copy(update={"salience": sal})
                    validated.append(op.model_copy(update={"record": scored_rec}))
                else:
                    validated.append(op)

            s.validated_ops = validated
            if s.raw_result.summary_bullets:
                s.summary = EpisodicSummary(
                    summary_id=f"sum_{uuid.uuid4().hex[:12]}",
                    uid=s.uid,
                    session_id=s.session_id,
                    bullets=s.raw_result.summary_bullets[:6],
                    topics=s.raw_result.topics,
                    created_at=s.now,
                    sensitivity=Sensitivity.HIGH,
                )
            return s

        async def selective_embed(s: ConsolidateState) -> ConsolidateState:
            # Strictly embed NORMAL sensitivity records only; HIGH is never embedded!
            to_embed: list[MemoryRecord] = [
                op.record
                for op in s.validated_ops
                if op.record is not None and self._enforcer.can_embed(op.record)
            ]
            if to_embed:
                vecs = await self._embedder.encode_int8([r.text for r in to_embed])
                s.embeddings = {
                    rec.record_id: vec for rec, vec in zip(to_embed, vecs, strict=True)
                }
            return s

        async def encrypt_batch(s: ConsolidateState) -> ConsolidateState:
            high_records = [
                op.record
                for op in s.validated_ops
                if op.record is not None and self._enforcer.requires_encryption(op.record)
            ]
            if not high_records and s.summary is None:
                return s

            dek = await self._encryptor.get_or_create_user_dek(s.uid)
            try:
                for rec in high_records:
                    s.encrypted_facts[rec.record_id] = self._encryptor.encrypt_text(
                        rec.text,
                        dek=dek,
                        aad=f"fact:{s.uid}",
                    )
                if s.summary is not None:
                    s.encrypted_summary = self._encryptor.encrypt_text(
                        "\n".join(s.summary.bullets),
                        dek=dek,
                        aad=f"summary:{s.uid}",
                    )
            finally:
                for i in range(len(dek)):
                    dek[i] = 0
            return s

        async def commit_batch(s: ConsolidateState) -> ConsolidateState:
            await self._records.commit_consolidation_batch(
                s.uid,
                s.validated_ops,
                summary=s.summary,
            )
            if s.summary is not None:
                await self._summaries.save_summary(s.summary)
            return s

        async def recompile_core(s: ConsolidateState) -> ConsolidateState:
            core_records = await self._records.list_records(
                s.uid, tiers=[MemoryTier.LTM_CORE], active_only=True
            )
            recent_summaries = await self._summaries.list_recent_summaries(s.uid, days=7)
            core_text = self._compiler.compile_core(
                core_records, recent_summaries, now=s.now
            )
            s.ctx_version = await self._core_cache.publish_core(s.uid, core_text)
            return s

        g.add_node("load_bundle", load_bundle)
        g.add_node("single_pass_diff", single_pass_diff)
        g.add_node("policy_and_salience", policy_and_salience)
        g.add_node("selective_embed", selective_embed)
        g.add_node("encrypt_batch", encrypt_batch)
        g.add_node("commit_batch", commit_batch)
        g.add_node("recompile_core", recompile_core)
        g.set_entry_point("load_bundle")
        g.add_edge("load_bundle", "single_pass_diff")
        g.add_edge("single_pass_diff", "policy_and_salience")
        g.add_edge("policy_and_salience", "selective_embed")
        g.add_edge("selective_embed", "encrypt_batch")
        g.add_edge("encrypt_batch", "commit_batch")
        g.add_edge("commit_batch", "recompile_core")
        g.add_edge("recompile_core", END)
        return g.compile()
