"""Ring 2 ephemeral 5-second KeyframeRingBuffer for multimodal deictic fallback."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Keyframe:
    """Timestamped downscaled JPEG frame held transiently in RAM."""

    timestamp_ms: int
    jpeg_bytes: bytes


class KeyframeRingBuffer:
    """Bounded 5-second RAM ring buffer (~150 KB cap), wiped on session disconnect."""

    __slots__ = ("_frames", "_max_frames", "_window_ms")

    def __init__(self, *, window_seconds: int = 5, max_frames: int = 5) -> None:
        self._window_ms = window_seconds * 1000
        self._max_frames = max_frames
        self._frames: deque[Keyframe] = deque()

    def __len__(self) -> int:
        return len(self._frames)

    def push(self, *, timestamp_ms: int, jpeg_bytes: bytes) -> None:
        """Append a frame and evict any frames older than the sliding window or capacity."""
        self._frames.append(Keyframe(timestamp_ms=timestamp_ms, jpeg_bytes=jpeg_bytes))
        cutoff = timestamp_ms - self._window_ms
        while self._frames and (
            self._frames[0].timestamp_ms < cutoff or len(self._frames) > self._max_frames
        ):
            self._frames.popleft()

    def nearest_frame(
        self,
        *,
        target_ts_ms: int,
        max_delta_ms: int = 2500,
    ) -> Keyframe | None:
        """Return the frame closest to ``target_ts_ms`` within ``max_delta_ms``, or ``None``."""
        if not self._frames:
            return None
        best = min(self._frames, key=lambda f: abs(f.timestamp_ms - target_ts_ms))
        if abs(best.timestamp_ms - target_ts_ms) > max_delta_ms:
            return None
        return best

    def memory_bytes(self) -> int:
        """Return total raw JPEG bytes currently retained in RAM."""
        return sum(len(f.jpeg_bytes) for f in self._frames)

    def wipe(self) -> None:
        """Immediately release all buffered frames on disconnect."""
        self._frames.clear()
