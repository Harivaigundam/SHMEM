"""Ring 3 Gemini Live LiveContextSink adapter (immutable prefix + non-disruptive injection)."""

from __future__ import annotations

from typing import Any


class GeminiLiveContextSink:
    """Gemini Multimodal Live WebSocket adapter implementing Ring 2 LiveContextSink.

    Enforces two critical KV-cache & audio-stability invariants:
    1. ``lock_system_instruction`` may only be called ONCE per session (preserves
       prompt prefix caching — never mutates mid-session).
    2. ``inject_silent_context`` ALWAYS sends ``turn_complete=False`` so injected ``[MEM]``
       and ``[MEM_OVERRIDE]`` blocks never interrupt live audio generation or VAD.
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        self._locked_instruction: str | None = None

    @property
    def system_instruction(self) -> str | None:
        return self._locked_instruction

    async def lock_system_instruction(self, system_instruction: str) -> None:
        if self._locked_instruction is not None:
            raise RuntimeError(
                "system_instruction is immutable after session startup to preserve "
                "Gemini Live prefix KV-caching; use inject_silent_context() for [MEM_OVERRIDE]."
            )
        self._locked_instruction = system_instruction

    async def inject_silent_context(self, content: str) -> None:
        await self._session.send_client_content(
            turns={"role": "user", "parts": [{"text": content}]},
            turn_complete=False,
        )
