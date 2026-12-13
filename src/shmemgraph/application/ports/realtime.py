"""Ring 2 real-time context injection port (Gemini Live prefix-safe sink)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LiveContextSink(Protocol):
    """Realtime sink for locking immutable system_instruction and silent mid-turn deltas."""

    async def lock_system_instruction(self, system_instruction: str) -> None:
        """Lock ``LTM Core`` + grounding contract once before first audio (prefix cache safe)."""
        ...

    async def inject_silent_context(self, content: str) -> None:
        """Inject ``[MEM]`` or ``[MEM_OVERRIDE]`` silently with ``turn_complete=False``."""
        ...
