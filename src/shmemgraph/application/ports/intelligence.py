"""Ring 2 intelligence ports (Embedder and SinglePassMemoryLLM)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from shmemgraph.domain.models import MemoryOp, MemoryRecord


class ConsolidationResult(BaseModel):
    """Structured output of a single-pass post-session consolidation diff."""

    model_config = ConfigDict(frozen=True)

    ops: list[MemoryOp] = Field(default_factory=list)
    summary_bullets: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)


@runtime_checkable
class Embedder(Protocol):
    """Quantized int8 text embedder (shared warm singleton in production)."""

    @property
    def dimensions(self) -> int:
        """Vector dimensionality (e.g., 384 for MiniLM-L6)."""
        ...

    def warmup(self) -> None:
        """Load model and execute a dummy inference once per worker process."""
        ...

    async def encode_int8(self, texts: Sequence[str]) -> list[bytes]:
        """Encode ``texts`` into L2-normalized signed int8 vectors serialized as ``bytes``."""
        ...


@runtime_checkable
class SinglePassMemoryLLM(Protocol):
    """Single-pass LLM handling open-taxonomy extraction and consolidation diffs."""

    async def extract_stm(
        self,
        *,
        uid: str,
        user_text: str,
        assistant_text: str,
        active_tags: Sequence[str],
        keyframe_jpeg: bytes | None = None,
    ) -> list[MemoryRecord]:
        """Extract structured STM MemoryRecords (optional 1-frame deictic JPEG fallback)."""
        ...

    async def consolidate_session(
        self,
        *,
        uid: str,
        session_id: str,
        transcript: str,
        stm_records: Sequence[MemoryRecord],
        candidate_ltm: Sequence[MemoryRecord],
        active_tags: Sequence[str],
    ) -> ConsolidationResult:
        """Run a single-pass consolidation diff (ADD/UPDATE/INVALIDATE/NOOP + episodic summary)."""
        ...
