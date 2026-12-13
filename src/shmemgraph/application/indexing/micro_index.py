"""Ring 2 compact InRAMMicroIndex (3-stage cascade: tag map -> BM25 -> int8 vector).

Designed for <= 1.5 MB per-session RAM and <= 3 ms p95 search across 1,000 records:
- Stores ZERO Pydantic models inside the index (uses __slots__ entries + parallel arrays).
- Stores int8 embeddings in a single contiguous bytearray slab (384 KB for 1,000 x 384).
- Stores BM25 inverted postings in compact array('H') doc_id + array('B') tf pairs
  (~3 bytes/posting instead of ~72 bytes/posting for nested Python dicts).
- Uses an optional lazy NumPy SIMD fast path with argpartition top-K narrowing when
  available, falling back cleanly to pure-Python stdlib arithmetic otherwise.
"""

from __future__ import annotations

import array
import math
import re
import sys
import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from shmemgraph.domain.models import (
    ExactKVValue,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    normalize_snake_case,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure-Python fallback when [onnx] not installed
    _np = None  # type: ignore[assignment]

_TILE_ROWS = 256
_TLS = threading.local()


def _get_tile_buffer(dim: int) -> Any:
    """Return a reusable thread-local L2-cache float32 tile (0 bytes per-session RAM)."""
    buf: Any = getattr(_TLS, "tile_buf", None)
    if buf is None or buf.shape != (_TILE_ROWS, dim):
        buf = _np.empty((_TILE_ROWS, dim), dtype=_np.float32)
        _TLS.tile_buf = buf
    return buf


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class _CompactSlot:
    """Memory-lean __slots__ entry (no Pydantic BaseModel overhead in RAM)."""

    __slots__ = (
        "active",
        "confidence",
        "exact_kv",
        "has_vector",
        "record_id",
        "salience",
        "sensitivity",
        "source",
        "tags",
        "text",
        "tier",
        "topic",
        "valid_from_ts",
    )

    def __init__(self, record: MemoryRecord, *, has_vector: bool) -> None:
        self.record_id: str = record.record_id
        self.text: str = record.text
        self.topic: str = sys.intern(record.topic)
        self.tags: tuple[str, ...] = tuple(sys.intern(t) for t in record.tags)
        self.exact_kv: tuple[tuple[str, ExactKVValue], ...] = tuple(
            (sys.intern(k), v) for k, v in record.exact_kv.items()
        )
        self.tier: str = sys.intern(record.tier.value)
        self.source: str = sys.intern(record.source.value)
        self.sensitivity: str = sys.intern(record.policy.sensitivity.value)
        self.salience: float = record.salience
        self.confidence: float = record.confidence
        self.valid_from_ts: float = record.valid_from.timestamp()
        self.has_vector: bool = has_vector
        self.active: bool = True


class _PostingList:
    """Compact parallel-array posting list (2-byte doc slot + 1-byte saturated tf)."""

    __slots__ = ("doc_ids", "tfs")

    def __init__(self) -> None:
        self.doc_ids = array.array("H")
        self.tfs = array.array("B")

    def __len__(self) -> int:
        return len(self.doc_ids)

    def add(self, slot_idx: int, tf: int) -> None:
        self.doc_ids.append(slot_idx)
        self.tfs.append(min(255, tf))

    def remove(self, slot_idx: int) -> None:
        doc_ids = self.doc_ids
        for pos, existing in enumerate(doc_ids):
            if existing == slot_idx:
                last = len(doc_ids) - 1
                if pos != last:
                    doc_ids[pos] = doc_ids[last]
                    self.tfs[pos] = self.tfs[last]
                doc_ids.pop()
                self.tfs.pop()
                return


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Compact ranked hit returned by InRAMMicroIndex.search()."""

    record_id: str
    text: str
    topic: str
    tags: tuple[str, ...]
    exact_kv: dict[str, ExactKVValue]
    tier: MemoryTier
    source: MemorySource
    score: float
    bm25_score: float
    vector_score: float
    salience: float
    valid_from_ts: float


class InRAMMicroIndex:
    """Ephemeral per-session 3-stage hybrid search index (O(1) tags -> BM25 -> int8 vector)."""

    __slots__ = (
        "_active_count",
        "_bm25_b",
        "_bm25_k1",
        "_bm25_weight",
        "_dimensions",
        "_doc_lens",
        "_free_slots",
        "_id_to_slot",
        "_max_records",
        "_slots",
        "_tag_postings",
        "_token_postings",
        "_tombstones",
        "_topic_postings",
        "_total_tokens",
        "_vector_mask",
        "_vector_slab",
        "_vector_weight",
    )

    def __init__(
        self,
        *,
        dimensions: int = 384,
        max_records: int = 1000,
        vector_weight: float = 0.65,
        bm25_weight: float = 0.35,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self._dimensions = dimensions
        self._max_records = max_records
        self._vector_weight = vector_weight
        self._bm25_weight = bm25_weight
        self._bm25_k1 = bm25_k1
        self._bm25_b = bm25_b

        self._slots: list[_CompactSlot | None] = []
        self._free_slots: list[int] = []
        self._id_to_slot: dict[str, int] = {}
        self._tombstones: set[str] = set()

        # Contiguous int8 vector slab + 1-byte active-vector mask.
        self._vector_slab = bytearray()
        self._vector_mask = bytearray()
        self._doc_lens = array.array("H")

        # Inverted posting lists.
        self._tag_postings: dict[str, set[int]] = {}
        self._topic_postings: dict[str, set[int]] = {}
        self._token_postings: dict[str, _PostingList] = {}

        self._active_count: int = 0
        self._total_tokens: int = 0

    @property
    def size(self) -> int:
        """Number of active indexed records."""
        return self._active_count

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def hydrate(self, items: Iterable[tuple[MemoryRecord, bytes | None]]) -> None:
        """Bulk-load decrypted records and optional int8 vectors into RAM."""
        for record, vector in items:
            if record.is_active():
                self.upsert(record, vector=vector)

    def upsert(self, record: MemoryRecord, *, vector: bytes | None = None) -> None:
        """Insert or replace a record in RAM; immediately deactivates any superseded record."""
        if vector is not None and len(vector) != self._dimensions:
            raise ValueError(
                f"Expected int8 vector length {self._dimensions}, got {len(vector)}."
            )

        if record.supersedes is not None:
            self._deactivate_id(record.supersedes)

        self._tombstones.discard(record.record_id)

        existing_idx = self._id_to_slot.get(record.record_id)
        if existing_idx is not None:
            self._remove_slot_postings(existing_idx)
            slot_idx = existing_idx
        else:
            slot_idx = self._allocate_slot()

        has_vec = vector is not None
        entry = _CompactSlot(record, has_vector=has_vec)
        self._slots[slot_idx] = entry
        self._id_to_slot[record.record_id] = slot_idx
        self._active_count += 1

        # Write contiguous vector bytes + mask.
        offset = slot_idx * self._dimensions
        if vector is not None:
            self._vector_slab[offset : offset + self._dimensions] = vector
            self._vector_mask[slot_idx] = 1
        else:
            self._vector_slab[offset : offset + self._dimensions] = bytes(self._dimensions)
            self._vector_mask[slot_idx] = 0

        # Stage 1 postings (tags & topic).
        self._topic_postings.setdefault(entry.topic, set()).add(slot_idx)
        for tag in entry.tags:
            self._tag_postings.setdefault(tag, set()).add(slot_idx)

        # Stage 2 compact BM25 postings (text + topic + tags + exact_kv values).
        tokens = self._extract_entry_tokens(entry)
        doc_len = min(65535, len(tokens))
        self._doc_lens[slot_idx] = doc_len
        self._total_tokens += doc_len

        for tok, tf in Counter(tokens).items():
            itok = sys.intern(tok)
            plist = self._token_postings.get(itok)
            if plist is None:
                plist = _PostingList()
                self._token_postings[itok] = plist
            plist.add(slot_idx, tf)

    def apply_override(
        self,
        old_record_id: str,
        new_record: MemoryRecord,
        *,
        vector: bytes | None = None,
    ) -> None:
        """Apply a live Chart 5 PATCH override in RAM."""
        self._deactivate_id(old_record_id)
        self.upsert(new_record, vector=vector)

    def apply_tombstone(self, record_id: str) -> None:
        """Suppress a deleted record immediately in RAM (Chart 5 DELETE)."""
        self._tombstones.add(record_id)
        self._deactivate_id(record_id)

    def wipe(self) -> None:
        """Zero vector slab and release all RAM buffers immediately on session disconnect."""
        for i in range(len(self._vector_slab)):
            self._vector_slab[i] = 0
        self._vector_slab.clear()
        self._vector_mask.clear()
        self._slots.clear()
        self._free_slots.clear()
        self._id_to_slot.clear()
        self._tombstones.clear()
        self._doc_lens = array.array("H")
        self._tag_postings.clear()
        self._topic_postings.clear()
        self._token_postings.clear()
        self._active_count = 0
        self._total_tokens = 0

    def search(
        self,
        *,
        query_text: str,
        query_vector: bytes | None = None,
        query_tags: Sequence[str] | None = None,
        query_topic: str | None = None,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Run the 3-stage cascade: O(1) tag/topic map -> BM25 -> int8 vector hybrid rank."""
        if self._active_count == 0 or top_k <= 0:
            return []
        if query_vector is not None and len(query_vector) != self._dimensions:
            raise ValueError(
                f"Expected query vector length {self._dimensions}, got {len(query_vector)}."
            )

        # Stage 1: O(1) tag/topic posting candidate set (optional narrowing).
        stage1_candidates: set[int] | None = None
        if query_topic:
            norm_topic = normalize_snake_case(query_topic)
            stage1_candidates = set(self._topic_postings.get(norm_topic, set()))
        if query_tags:
            tag_union: set[int] = set()
            for raw_tag in query_tags:
                norm_tag = normalize_snake_case(raw_tag)
                tag_union.update(self._tag_postings.get(norm_tag, set()))
            stage1_candidates = (
                tag_union if stage1_candidates is None else (stage1_candidates & tag_union)
            )

        # Stage 2: BM25 scoring over compact inverted postings.
        q_tokens = _tokenize(query_text)
        bm25_scores: dict[int, float] = {}
        if q_tokens:
            avg_dl = (self._total_tokens / self._active_count) if self._active_count > 0 else 1.0
            n_docs = max(self._active_count, 10)
            k1 = self._bm25_k1
            b = self._bm25_b
            k1_base = k1 * (1.0 - b)
            k1_b_inv_avg = (k1 * b) / avg_dl
            k1_plus_1 = k1 + 1.0
            doc_lens = self._doc_lens
            scores_get = bm25_scores.get
            for tok in set(q_tokens):
                plist = self._token_postings.get(tok)
                if plist is None:
                    continue
                df = len(plist)
                idf_scaled = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0) * k1_plus_1
                if stage1_candidates is None:
                    for slot_idx, tf in zip(plist.doc_ids, plist.tfs, strict=True):
                        denom = tf + k1_base + k1_b_inv_avg * doc_lens[slot_idx]
                        delta = (idf_scaled * tf) / denom
                        bm25_scores[slot_idx] = scores_get(slot_idx, 0.0) + delta
                else:
                    for slot_idx, tf in zip(plist.doc_ids, plist.tfs, strict=True):
                        if slot_idx not in stage1_candidates:
                            continue
                        denom = tf + k1_base + k1_b_inv_avg * doc_lens[slot_idx]
                        delta = (idf_scaled * tf) / denom
                        bm25_scores[slot_idx] = scores_get(slot_idx, 0.0) + delta

        # Stage 3: int8 cosine dot product with fast top-K candidate pruning.
        vec_scores: dict[int, float] = {}
        if query_vector is not None:
            vec_scores = self._score_vectors(
                stage1_candidates=stage1_candidates,
                bm25_ids=bm25_scores,
                query_vector=query_vector,
                top_k=max(32, top_k * 4),
            )

        # Final candidate pool is strictly the small union of BM25 hits and top-K vector hits.
        if stage1_candidates is not None:
            candidate_pool: Iterable[int] = stage1_candidates
        else:
            candidate_pool = set(bm25_scores.keys()) | set(vec_scores.keys())

        scored: list[tuple[float, int, float, float]] = []
        slots = self._slots
        tombstones = self._tombstones
        vw = self._vector_weight
        bw = self._bm25_weight

        for idx in candidate_pool:
            slot = slots[idx]
            if slot is None or not slot.active or slot.record_id in tombstones:
                continue
            raw_bm25 = bm25_scores.get(idx, 0.0)
            bm25_norm = raw_bm25 / (raw_bm25 + 1.5) if raw_bm25 > 0.0 else 0.0
            vec_sim = vec_scores.get(idx, 0.0)

            if query_vector is not None and slot.has_vector:
                hybrid = vw * vec_sim + bw * bm25_norm
            else:
                # High-sensitivity non-embedded records or BM25-only queries score on BM25.
                hybrid = bm25_norm

            if hybrid > 0.0:
                scored.append((hybrid, idx, bm25_norm, vec_sim))

        if not scored:
            return []

        scored.sort(key=lambda item: (-item[0], -self._get_slot(item[1]).salience))
        results: list[SearchResult] = []
        for hybrid, idx, bm25_norm, vec_sim in scored[:top_k]:
            slot = self._get_slot(idx)
            results.append(
                SearchResult(
                    record_id=slot.record_id,
                    text=slot.text,
                    topic=slot.topic,
                    tags=slot.tags,
                    exact_kv=dict(slot.exact_kv),
                    tier=MemoryTier(slot.tier),
                    source=MemorySource(slot.source),
                    score=hybrid,
                    bm25_score=bm25_norm,
                    vector_score=vec_sim,
                    salience=slot.salience,
                    valid_from_ts=slot.valid_from_ts,
                )
            )
        return results

    def _get_slot(self, idx: int) -> _CompactSlot:
        slot = self._slots[idx]
        assert slot is not None
        return slot

    def _score_vectors(
        self,
        *,
        stage1_candidates: set[int] | None,
        bm25_ids: dict[int, float],
        query_vector: bytes,
        top_k: int,
    ) -> dict[int, float]:
        scale = 127.0 * 127.0
        if _np is not None:
            return self._score_vectors_numpy(
                stage1_candidates=stage1_candidates,
                bm25_ids=bm25_ids,
                query_vector=query_vector,
                top_k=top_k,
                scale=scale,
            )
        return self._score_vectors_python(
            stage1_candidates=stage1_candidates,
            query_vector=query_vector,
            scale=scale,
        )

    def _score_vectors_numpy(
        self,
        *,
        stage1_candidates: set[int] | None,
        bm25_ids: dict[int, float],
        query_vector: bytes,
        top_k: int,
        scale: float,
    ) -> dict[int, float]:
        np_mod: Any = _np
        n_total = len(self._slots)
        if n_total == 0:
            return {}
        matrix = np_mod.frombuffer(self._vector_slab, dtype=np_mod.int8).reshape(
            n_total, self._dimensions
        )
        q_f32 = np_mod.frombuffer(query_vector, dtype=np_mod.int8).astype(np_mod.float32)

        if stage1_candidates is not None:
            if not stage1_candidates:
                return {}
            idx_list = [i for i in stage1_candidates if self._vector_mask[i]]
            if not idx_list:
                return {}
            idx_arr = np_mod.array(idx_list, dtype=np_mod.intp)
            dots = (matrix[idx_arr].astype(np_mod.float32) @ q_f32) / scale
            return {
                idx: float(val) if val > 0.0 else 0.0
                for idx, val in zip(idx_list, dots.tolist(), strict=True)
            }

        # Full-slab L2-cache-tiled SIMD matmul (zero 1.5 MB per-query temp allocation).
        mask = np_mod.frombuffer(self._vector_mask, dtype=np_mod.uint8)
        dots = np_mod.empty(n_total, dtype=np_mod.float32)
        tile_buf = _get_tile_buffer(self._dimensions)
        for start in range(0, n_total, _TILE_ROWS):
            end = min(n_total, start + _TILE_ROWS)
            tile = tile_buf[: end - start]
            np_mod.copyto(tile, matrix[start:end])
            np_mod.matmul(tile, q_f32, out=dots[start:end])
        dots /= scale
        dots = np_mod.where(mask > 0, dots, -1.0)

        if n_total > top_k:
            top_indices = np_mod.argpartition(dots, -top_k)[-top_k:].tolist()
        else:
            top_indices = list(range(n_total))

        needed = set(top_indices)
        for bid in bm25_ids:
            if self._vector_mask[bid]:
                needed.add(bid)

        scores: dict[int, float] = {}
        for idx in needed:
            val = float(dots[idx])
            if val > 0.0:
                scores[idx] = min(1.0, val)
        return scores

    def _score_vectors_python(
        self,
        *,
        stage1_candidates: set[int] | None,
        query_vector: bytes,
        scale: float,
    ) -> dict[int, float]:
        q_arr = array.array("b")
        q_arr.frombytes(query_vector)
        dim = self._dimensions
        indices = (
            stage1_candidates
            if stage1_candidates is not None
            else range(len(self._slots))
        )
        scores: dict[int, float] = {}
        for idx in indices:
            if not self._vector_mask[idx]:
                continue
            start = idx * dim
            v_arr = array.array("b")
            v_arr.frombytes(self._vector_slab[start : start + dim])
            dot = sum(a * b for a, b in zip(v_arr, q_arr, strict=True))
            if dot > 0:
                scores[idx] = min(1.0, dot / scale)
        return scores

    def _allocate_slot(self) -> int:
        if self._free_slots:
            return self._free_slots.pop()
        if len(self._slots) < self._max_records:
            idx = len(self._slots)
            self._slots.append(None)
            self._doc_lens.append(0)
            self._vector_mask.append(0)
            self._vector_slab.extend(bytes(self._dimensions))
            return idx
        # Evict lowest-salience / oldest active slot to respect max_records cap.
        victim_idx = min(
            (i for i, s in enumerate(self._slots) if s is not None and s.active),
            key=lambda i: (self._get_slot(i).salience, self._get_slot(i).valid_from_ts),
        )
        victim = self._get_slot(victim_idx)
        self._id_to_slot.pop(victim.record_id, None)
        self._remove_slot_postings(victim_idx)
        return victim_idx

    def _deactivate_id(self, record_id: str) -> None:
        slot_idx = self._id_to_slot.pop(record_id, None)
        if slot_idx is None:
            return
        self._remove_slot_postings(slot_idx)
        self._slots[slot_idx] = None
        self._vector_mask[slot_idx] = 0
        self._free_slots.append(slot_idx)

    def _remove_slot_postings(self, slot_idx: int) -> None:
        slot = self._slots[slot_idx]
        if slot is None or not slot.active:
            return
        slot.active = False
        self._active_count -= 1
        self._total_tokens -= self._doc_lens[slot_idx]
        self._doc_lens[slot_idx] = 0
        self._vector_mask[slot_idx] = 0

        topic_set = self._topic_postings.get(slot.topic)
        if topic_set is not None:
            topic_set.discard(slot_idx)
            if not topic_set:
                del self._topic_postings[slot.topic]

        for tag in slot.tags:
            tag_set = self._tag_postings.get(tag)
            if tag_set is not None:
                tag_set.discard(slot_idx)
                if not tag_set:
                    del self._tag_postings[tag]

        # Re-tokenize only on removal/eviction (0 bytes extra RAM per active slot).
        for tok in set(self._extract_entry_tokens(slot)):
            plist = self._token_postings.get(tok)
            if plist is not None:
                plist.remove(slot_idx)
                if len(plist) == 0:
                    del self._token_postings[tok]

    @staticmethod
    def _extract_entry_tokens(entry: _CompactSlot) -> list[str]:
        kv_tokens = " ".join(f"{k} {v}" for k, v in entry.exact_kv if v is not None)
        searchable = f"{entry.text} {entry.topic} {' '.join(entry.tags)} {kv_tokens}"
        return _tokenize(searchable)
