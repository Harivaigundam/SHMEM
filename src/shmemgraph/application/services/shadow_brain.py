"""Ring 2 ShadowBrain: deadline-isolated recall, Deictic Fusion capture & live overrides."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import re
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime

from shmemgraph.application.config import MemoryConfig
from shmemgraph.application.graph.runner import END, CompiledGraph, ExecutionTrace, StateGraph
from shmemgraph.application.indexing import InRAMMicroIndex, KeyframeRingBuffer, SearchResult
from shmemgraph.application.ports import (
    CheckpointCache,
    Embedder,
    InvalidationEvent,
    LiveContextSink,
    SinglePassMemoryLLM,
    StmCheckpoint,
)
from shmemgraph.application.services.policy_enforcer import PolicyEnforcer
from shmemgraph.domain.grounding import format_mem_block, format_mem_override_block
from shmemgraph.domain.models import (
    MemoryRecord,
    OverrideOp,
    TurnEvent,
)
from shmemgraph.domain.policies import PrecedenceRanker

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "can", "did", "do", "for", "from",
        "had", "has", "have", "he", "her", "here", "hi", "how", "i", "in", "is", "it",
        "just", "me", "my", "of", "ok", "okay", "on", "or", "please", "she", "so",
        "tell", "that", "the", "there", "these", "they", "this", "to", "was", "we",
        "what", "when", "where", "which", "who", "will", "with", "you", "your",
    }
)
_CUE_WORDS: tuple[str, ...] = (
    "remember",
    "allergic",
    "allergy",
    "switched",
    "dosage",
    "dose",
    "metformin",
    "tablet",
    "pill",
    "ate ",
    "eating",
    "breakfast",
    "lunch",
    "dinner",
    "moved",
    "booked",
    "appointment",
    "avoid",
    "started taking",
    "stopped taking",
    "diagnosed",
    "prefer",
    "note that",
)
_DEICTIC_CUES: tuple[str, ...] = (
    "this",
    "that",
    "these",
    "those",
    "looking at",
    "holding",
    "in front of me",
)
_VAGUE_ASSISTANT_REPLIES: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "okay noted",
        "ok noted",
        "noted",
        "got it",
        "sure",
        "alright",
        "understood",
        "will do",
        "sounds good",
    }
)


def _domain_tokens(text: str) -> list[str]:
    return [
        tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 3 and tok not in _STOPWORDS
    ]


def _topic_hash(text: str) -> str:
    tokens = sorted(set(_domain_tokens(text)))[:4]
    if not tokens:
        return ""
    return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()[:12]


class DeicticFusionRouter:
    """Routes deictic multimodal turns: ~85% text-only fast path, ~15% 1-frame JPEG fallback."""

    def is_deictic(self, user_text: str) -> bool:
        low = user_text.lower()
        return any(cue in low for cue in _DEICTIC_CUES)

    def is_assistant_vague(self, assistant_text: str) -> bool:
        cleaned = " ".join(_TOKEN_RE.findall(assistant_text.lower()))
        if not cleaned or cleaned in _VAGUE_ASSISTANT_REPLIES:
            return True
        return len(_domain_tokens(assistant_text)) < 2

    def select_keyframe(
        self,
        *,
        user_text: str,
        assistant_text: str,
        turn_ts_ms: int,
        ring_buffer: KeyframeRingBuffer,
    ) -> bytes | None:
        """Return 1 matched JPEG only for deictic turns where Gemini's reply was vague."""
        if not self.is_deictic(user_text):
            return None
        if not self.is_assistant_vague(assistant_text):
            return None
        frame = ring_buffer.nearest_frame(target_ts_ms=turn_ts_ms)
        return frame.jpeg_bytes if frame is not None else None


@dataclass
class RecallState:
    """Mutable typed state passed through Graph 2 (recall)."""

    event: TurnEvent
    stable: bool = False
    query_text: str = ""
    topic_hash: str = ""
    raw_hits: list[SearchResult] = field(default_factory=list)
    winning_records: list[MemoryRecord] = field(default_factory=list)
    epoch_valid: bool = False
    mem_block: str = ""
    injected: bool = False


@dataclass
class CaptureState:
    """Mutable typed state passed through Graph 3 (capture)."""

    event: TurnEvent
    passed_cue_gate: bool = False
    keyframe_jpeg: bytes | None = None
    extracted: list[MemoryRecord] = field(default_factory=list)
    enforced: list[MemoryRecord] = field(default_factory=list)
    wrote_stm: bool = False
    checkpointed: bool = False


class ShadowBrain:
    """Async predictive reader (Graph 2), Deictic Fusion writer (Graph 3) & live override sink."""

    def __init__(
        self,
        *,
        uid: str,
        session_id: str,
        config: MemoryConfig,
        index: InRAMMicroIndex,
        ring_buffer: KeyframeRingBuffer,
        embedder: Embedder,
        llm: SinglePassMemoryLLM,
        policy_enforcer: PolicyEnforcer,
        live_sink: LiveContextSink,
        checkpoint_cache: CheckpointCache,
        queue_maxsize: int = 64,
    ) -> None:
        self._uid = uid
        self._session_id = session_id
        self._config = config
        self._index = index
        self._ring_buffer = ring_buffer
        self._embedder = embedder
        self._llm = llm
        self._enforcer = policy_enforcer
        self._sink = live_sink
        self._ckpt_cache = checkpoint_cache
        self._ranker = PrecedenceRanker()
        self._deictic = DeicticFusionRouter()

        self._queue: asyncio.Queue[TurnEvent] = asyncio.Queue(maxsize=queue_maxsize)
        self._active_turn_id: int = 0
        self._injected_ids: set[str] = set()
        self._tombstone_ids: set[str] = set()
        self._override_map: dict[str, MemoryRecord] = {}
        self._stm_records: list[MemoryRecord] = []
        self._recent_turns: deque[str] = deque(maxlen=6)
        self._active_tags: set[str] = set(config.taxonomy.seed_tags)

        self._last_ckpt_monotonic: float = time.monotonic()
        self._deferred_topic_hash: str | None = None
        self._deferred_block: str | None = None
        self._last_recall_trace: ExecutionTrace | None = None
        self._last_capture_trace: ExecutionTrace | None = None
        self._worker_task: asyncio.Task[None] | None = None

        self._recall_graph = self._build_recall_graph()
        self._capture_graph = self._build_capture_graph()

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    @property
    def injected_ids(self) -> frozenset[str]:
        return frozenset(self._injected_ids)

    @property
    def stm_records(self) -> list[MemoryRecord]:
        return list(self._stm_records)

    @property
    def last_recall_trace(self) -> ExecutionTrace | None:
        return self._last_recall_trace

    @property
    def last_capture_trace(self) -> ExecutionTrace | None:
        return self._last_capture_trace

    def set_active_turn(self, turn_id: int) -> None:
        """Advance the Turn-Epoch watermark so late injections from older turns are rejected."""
        if turn_id > self._active_turn_id:
            self._active_turn_id = turn_id

    def restore_checkpoint(self, ckpt: StmCheckpoint) -> None:
        """Restore live STM records, turns, and injected_ids on cross-server reconnect."""
        self._injected_ids.update(ckpt.injected_ids)
        self._recent_turns.extend(ckpt.last_turns[-6:])
        for rec in ckpt.stm_records:
            self._stm_records.append(rec)
            self._active_tags.update(rec.tags)
            self._index.upsert(rec, vector=None)

    def push_turn_nowait(self, event: TurnEvent) -> None:
        """Non-blocking Lane-1 enqueue (drop-oldest on overflow -> 0 ms voice impact)."""
        self.set_active_turn(event.turn_id)
        if self._queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
        self._queue.put_nowait(event)

    def start(self) -> None:
        """Start the background asyncio consumer loop."""
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        """Cancel and cleanly await the background consumer loop."""
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
        self._worker_task = None

    def wipe(self) -> None:
        """Clear all session-scoped in-RAM state on disconnect."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover
                break
        self._injected_ids.clear()
        self._tombstone_ids.clear()
        self._override_map.clear()
        self._stm_records.clear()
        self._recent_turns.clear()
        self._deferred_topic_hash = None
        self._deferred_block = None

    async def _worker_loop(self) -> None:
        while True:
            event = await self._queue.get()
            if event.is_final:
                await self.run_capture(event)
            else:
                await self.run_recall(event)

    async def run_recall(self, event: TurnEvent) -> ExecutionTrace:
        """Run Graph 2 (recall) isolated behind the hard recall_deadline_ms (150 ms)."""
        debounce_ms = self._config.retrieval.asr_stability_debounce_ms
        if debounce_ms > 0:
            await asyncio.sleep(debounce_ms / 1000.0)

        state = RecallState(event=event)
        execution = await self._recall_graph.ainvoke(
            state,
            deadline_ms=self._config.retrieval.recall_deadline_ms,
        )
        self._last_recall_trace = execution.trace

        # Missed-deadline policy: drop on Turn N; defer to Turn N+1 only if topic matches.
        if execution.trace.timed_out:
            if execution.state.mem_block and execution.state.topic_hash:
                self._deferred_topic_hash = execution.state.topic_hash
                self._deferred_block = execution.state.mem_block
            return execution.trace

        return execution.trace

    async def run_capture(self, event: TurnEvent) -> ExecutionTrace:
        """Run Graph 3 (capture) off the live audio critical path."""
        if event.user_text:
            self._recent_turns.append(event.user_text)
        execution = await self._capture_graph.ainvoke(CaptureState(event=event))
        self._last_capture_trace = execution.trace
        return execution.trace

    async def apply_live_invalidation(self, event: InvalidationEvent) -> None:
        """Patch RAM index and silently inject [MEM_OVERRIDE] on Chart 5 live edits."""
        if event.uid != self._uid:
            return
        if event.op == OverrideOp.DELETE:
            self._tombstone_ids.add(event.record_id)
            self._index.apply_tombstone(event.record_id)
            override_block = format_mem_override_block(
                op=OverrideOp.DELETE,
                record_id=event.record_id,
            )
        elif event.op == OverrideOp.PATCH and event.updated_record is not None:
            vec: bytes | None = None
            if self._enforcer.can_embed(event.updated_record):
                vec = (await self._embedder.encode_int8([event.updated_record.text]))[0]
            self._override_map[event.record_id] = event.updated_record
            self._index.apply_override(event.record_id, event.updated_record, vector=vec)
            override_block = format_mem_override_block(
                op=OverrideOp.PATCH,
                record_id=event.record_id,
                text=event.updated_record.text,
                exact_kv=event.updated_record.exact_kv,
            )
        elif event.op == OverrideOp.POST and event.updated_record is not None:
            vec = None
            if self._enforcer.can_embed(event.updated_record):
                vec = (await self._embedder.encode_int8([event.updated_record.text]))[0]
            self._index.upsert(event.updated_record, vector=vec)
            override_block = format_mem_override_block(
                op=OverrideOp.POST,
                record_id=event.record_id,
                text=event.updated_record.text,
                exact_kv=event.updated_record.exact_kv,
            )
        else:  # pragma: no cover - defensive guard
            return

        await self._sink.inject_silent_context(override_block)

    # ------------------------------------------------------------------
    # Graph 2: Shadow Brain Recall
    # ------------------------------------------------------------------

    def _build_recall_graph(self) -> CompiledGraph[RecallState]:
        g: StateGraph[RecallState] = StateGraph("recall")

        async def stability_gate(s: RecallState) -> RecallState:
            text = (s.event.partial_text or s.event.user_text).strip()
            tokens = _domain_tokens(text)
            if len(tokens) < self._config.retrieval.min_domain_tokens:
                s.stable = False
                return s
            s.stable = True
            s.query_text = text
            s.topic_hash = _topic_hash(text)
            # Check if a deferred memory from Turn N-1 matches Turn N's topic hash.
            if (
                self._deferred_block is not None
                and self._deferred_topic_hash == s.topic_hash
                and s.event.turn_id >= self._active_turn_id
            ):
                await self._sink.inject_silent_context(self._deferred_block)
                self._deferred_block = None
                self._deferred_topic_hash = None
            return s

        async def cascade_search(s: RecallState) -> RecallState:
            q_vec = (await self._embedder.encode_int8([s.query_text]))[0]
            s.raw_hits = self._index.search(
                query_text=s.query_text,
                query_vector=q_vec,
                top_k=max(5, self._config.retrieval.max_injections_per_turn * 3),
            )
            return s

        async def precedence_tombstone_filter(s: RecallState) -> RecallState:
            min_score = self._config.retrieval.min_injection_score
            candidates: list[MemoryRecord] = []
            for hit in s.raw_hits:
                if hit.score < min_score or hit.record_id in self._injected_ids:
                    continue
                ts = datetime.fromtimestamp(hit.valid_from_ts, tz=UTC)
                candidates.append(
                    MemoryRecord(
                        record_id=hit.record_id,
                        uid=self._uid,
                        text=hit.text,
                        topic=hit.topic,
                        tags=list(hit.tags),
                        exact_kv=hit.exact_kv,
                        tier=hit.tier,
                        source=hit.source,
                        salience=hit.salience,
                        created_at=ts,
                        updated_at=ts,
                        valid_from=ts,
                    )
                )

            resolved = self._ranker.resolve(
                candidates,
                tombstone_ids=frozenset(self._tombstone_ids),
                override_map=self._override_map,
            )
            s.winning_records = resolved[: self._config.retrieval.max_injections_per_turn]
            if s.winning_records:
                domain = s.winning_records[0].topic
                s.mem_block = format_mem_block(
                    turn_id=s.event.turn_id,
                    domain=domain,
                    records=s.winning_records,
                    max_chars=self._config.retrieval.max_injected_chars_per_turn,
                )
            return s

        async def epoch_check(s: RecallState) -> RecallState:
            s.epoch_valid = bool(s.mem_block) and s.event.turn_id >= self._active_turn_id
            return s

        async def inject_silent(s: RecallState) -> RecallState:
            await self._sink.inject_silent_context(s.mem_block)
            for rec in s.winning_records:
                self._injected_ids.add(rec.record_id)
            s.injected = True
            return s

        g.add_node("stability_gate", stability_gate)
        g.add_node("cascade_search", cascade_search)
        g.add_node("precedence_tombstone_filter", precedence_tombstone_filter)
        g.add_node("epoch_check", epoch_check)
        g.add_node("inject_silent", inject_silent)
        g.set_entry_point("stability_gate")
        g.add_conditional_edges(
            "stability_gate",
            lambda s: "search" if s.stable else "drop",
            {"search": "cascade_search", "drop": END},
        )
        g.add_edge("cascade_search", "precedence_tombstone_filter")
        g.add_edge("precedence_tombstone_filter", "epoch_check")
        g.add_conditional_edges(
            "epoch_check",
            lambda s: "inject" if s.epoch_valid else "drop",
            {"inject": "inject_silent", "drop": END},
        )
        g.add_edge("inject_silent", END)
        return g.compile()

    # ------------------------------------------------------------------
    # Graph 3: Live STM & Multimodal Deictic Fusion
    # ------------------------------------------------------------------

    def _build_capture_graph(self) -> CompiledGraph[CaptureState]:
        g: StateGraph[CaptureState] = StateGraph("capture")

        async def cue_gate(s: CaptureState) -> CaptureState:
            combined = f"{s.event.user_text} {s.event.assistant_text}".lower()
            has_cue = any(cue in combined for cue in _CUE_WORDS)
            has_deictic = self._deictic.is_deictic(s.event.user_text)
            s.passed_cue_gate = has_cue or has_deictic
            return s

        async def deictic_router(s: CaptureState) -> CaptureState:
            s.keyframe_jpeg = self._deictic.select_keyframe(
                user_text=s.event.user_text,
                assistant_text=s.event.assistant_text,
                turn_ts_ms=s.event.timestamp_ms,
                ring_buffer=self._ring_buffer,
            )
            return s

        async def extract_stm(s: CaptureState) -> CaptureState:
            s.extracted = await self._llm.extract_stm(
                uid=self._uid,
                user_text=s.event.user_text,
                assistant_text=s.event.assistant_text,
                active_tags=sorted(self._active_tags),
                keyframe_jpeg=s.keyframe_jpeg,
            )
            return s

        async def policy_enforcer(s: CaptureState) -> CaptureState:
            s.enforced = [self._enforcer.enforce(rec) for rec in s.extracted]
            return s

        async def ram_upsert_with_supersede(s: CaptureState) -> CaptureState:
            for rec in s.enforced:
                vec: bytes | None = None
                if self._enforcer.can_embed(rec):
                    vec = (await self._embedder.encode_int8([rec.text]))[0]
                self._index.upsert(rec, vector=vec)
                self._stm_records.append(rec)
                self._active_tags.update(rec.tags)
                s.wrote_stm = True
            return s

        async def conditional_checkpoint(s: CaptureState) -> CaptureState:
            now_mono = time.monotonic()
            timer_elapsed = (
                now_mono - self._last_ckpt_monotonic
                >= self._config.multimodal.stm_checkpoint_interval_seconds
            )
            # Checkpointing discipline: ONLY on new STM write OR 30 s timer!
            if s.wrote_stm or (timer_elapsed and self._stm_records):
                ckpt = StmCheckpoint(
                    session_id=self._session_id,
                    uid=self._uid,
                    last_turns=list(self._recent_turns),
                    stm_records=list(self._stm_records),
                    injected_ids=sorted(self._injected_ids),
                    updated_at_ms=s.event.timestamp_ms,
                )
                try:
                    await self._ckpt_cache.save_stm_ckpt(ckpt)
                    self._last_ckpt_monotonic = now_mono
                    s.checkpointed = True
                except Exception:  # pragma: no cover - Lane 1 ignores Redis failure
                    pass
            return s

        g.add_node("cue_gate", cue_gate)
        g.add_node("deictic_router", deictic_router)
        g.add_node("extract_stm", extract_stm)
        g.add_node("policy_enforcer", policy_enforcer)
        g.add_node("ram_upsert_with_supersede", ram_upsert_with_supersede)
        g.add_node("conditional_checkpoint", conditional_checkpoint)
        g.set_entry_point("cue_gate")
        g.add_conditional_edges(
            "cue_gate",
            lambda s: "route" if s.passed_cue_gate else "skip",
            {"route": "deictic_router", "skip": END},
        )
        g.add_edge("deictic_router", "extract_stm")
        g.add_edge("extract_stm", "policy_enforcer")
        g.add_edge("policy_enforcer", "ram_upsert_with_supersede")
        g.add_edge("ram_upsert_with_supersede", "conditional_checkpoint")
        g.add_edge("conditional_checkpoint", END)
        return g.compile()
