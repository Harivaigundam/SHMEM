"""Ring 1: Pure domain models, salience/precedence math, and grounding formatters (zero I/O)."""

from shmemgraph.domain.grounding import (
    GROUNDING_CONTRACT,
    format_mem_block,
    format_mem_override_block,
)
from shmemgraph.domain.models import (
    ByteRangePointer,
    Durability,
    EpisodicSummary,
    ExactKVValue,
    MemoryEngram,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    OverrideOp,
    PolicyTraits,
    Sensitivity,
    TurnEvent,
    normalize_snake_case,
)
from shmemgraph.domain.policies import (
    DomainStakes,
    PrecedenceRanker,
    SalienceInputs,
    SalienceScorer,
)

__all__ = [
    "GROUNDING_CONTRACT",
    "ByteRangePointer",
    "DomainStakes",
    "Durability",
    "EpisodicSummary",
    "ExactKVValue",
    "MemoryEngram",
    "MemoryOp",
    "MemoryOpType",
    "MemoryRecord",
    "MemorySource",
    "MemoryTier",
    "OverrideOp",
    "PolicyTraits",
    "PrecedenceRanker",
    "SalienceInputs",
    "SalienceScorer",
    "Sensitivity",
    "TurnEvent",
    "format_mem_block",
    "format_mem_override_block",
    "normalize_snake_case",
]
