"""Ring 3 HashEmbedder — STRICTLY FUNCTIONAL-ONLY (never used as latency evidence)."""

from __future__ import annotations

import array
import hashlib
import math
import re
from collections.abc import Sequence
from typing import Final

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic feature-hashing int8 embedder for unit & contract tests ONLY.

    WARNING: ``FUNCTIONAL_ONLY = True``. Never cite HashEmbedder timings as latency
    evidence; all latency benchmarks must run against ``LocalONNXEmbedder``.
    """

    FUNCTIONAL_ONLY: Final[bool] = True

    def __init__(self, *, dimensions: int = 384) -> None:
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def warmup(self) -> None:
        return None

    async def encode_int8(self, texts: Sequence[str]) -> list[bytes]:
        return [self._hash_one(text) for text in texts]

    def _hash_one(self, text: str) -> bytes:
        dim = self._dimensions
        buckets = [0.0] * dim
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            buckets[idx] += sign

        norm = math.sqrt(sum(v * v for v in buckets))
        if norm <= 1e-9:
            return bytes(dim)
        arr = array.array("b", [max(-127, min(127, round((v / norm) * 127.0))) for v in buckets])
        return arr.tobytes()
