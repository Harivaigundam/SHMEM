"""Ring 2 Tier-2 HippocampalIndex (associative posting lists + tombstones + overrides)."""

from __future__ import annotations

import json
import zlib
from collections.abc import Sequence

from shmemgraph.domain.models import MemoryEngram, normalize_snake_case


class HippocampalIndex:
    """Bio-inspired 10-year associative index with LSM-tree tombstones and overrides."""

    __slots__ = (
        "_engrams",
        "_override_map",
        "_tag_postings",
        "_tombstone_set",
        "_topic_postings",
    )

    def __init__(self) -> None:
        self._engrams: dict[str, MemoryEngram] = {}
        self._tag_postings: dict[str, set[str]] = {}
        self._topic_postings: dict[str, set[str]] = {}
        self._tombstone_set: set[str] = set()
        self._override_map: dict[str, MemoryEngram] = {}

    @property
    def tombstone_ids(self) -> frozenset[str]:
        return frozenset(self._tombstone_set)

    @property
    def override_map(self) -> dict[str, MemoryEngram]:
        return dict(self._override_map)

    def put(self, engram: MemoryEngram) -> None:
        """Insert or update an engram and update its O(1) tag/topic posting lists."""
        self._tombstone_set.discard(engram.record_id)
        self._engrams[engram.record_id] = engram
        self._index_postings(engram)

    def record_override(self, old_record_id: str, new_engram: MemoryEngram) -> None:
        """Apply an LSM-tree PATCH override without rewriting cold archives."""
        self._override_map[old_record_id] = new_engram
        self._engrams[new_engram.record_id] = new_engram
        self._tombstone_set.discard(new_engram.record_id)
        self._index_postings(new_engram)

    def record_tombstone(self, record_id: str) -> None:
        """Apply an LSM-tree DELETE tombstone without rewriting cold archives."""
        self._tombstone_set.add(record_id)
        self._engrams.pop(record_id, None)
        # Also remove any override pointing to this deleted record.
        for old_id, ovr in list(self._override_map.items()):
            if old_id == record_id or ovr.record_id == record_id:
                self._tombstone_set.add(old_id)
                self._tombstone_set.add(ovr.record_id)

    def intersect(
        self,
        *,
        tags: Sequence[str] | None = None,
        topic: str | None = None,
    ) -> list[MemoryEngram]:
        """O(1) associative posting list intersection applying overrides & tombstones."""
        sets: list[set[str]] = []
        if topic:
            norm_topic = normalize_snake_case(topic)
            sets.append(set(self._topic_postings.get(norm_topic, set())))
        if tags:
            for raw_tag in tags:
                norm_tag = normalize_snake_case(raw_tag)
                sets.append(set(self._tag_postings.get(norm_tag, set())))

        candidate_ids = set(self._engrams.keys()) if not sets else set.intersection(*sets)

        resolved: dict[str, MemoryEngram] = {}
        for rec_id in candidate_ids:
            if rec_id in self._tombstone_set:
                continue
            effective = self._override_map.get(rec_id) or self._engrams.get(rec_id)
            if effective is None or effective.record_id in self._tombstone_set:
                continue
            if effective.invalid_at is not None:
                continue
            resolved[effective.record_id] = effective

        return sorted(
            resolved.values(),
            key=lambda e: (-e.salience, -e.valid_from.timestamp(), e.record_id),
        )

    def clear(self) -> None:
        """Wipe all in-memory vault structures."""
        self._engrams.clear()
        self._tag_postings.clear()
        self._topic_postings.clear()
        self._tombstone_set.clear()
        self._override_map.clear()

    def to_bytes(self) -> bytes:
        """Serialize vault state into compact zlib-compressed bytes (v2 VaultBlobStore ready)."""
        payload = {
            "engrams": [e.model_dump(mode="json") for e in self._engrams.values()],
            "tombstones": sorted(self._tombstone_set),
            "overrides": {
                k: v.model_dump(mode="json") for k, v in self._override_map.items()
            },
        }
        return zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), level=6)

    @classmethod
    def from_bytes(cls, data: bytes) -> HippocampalIndex:
        """Deserialize a compressed vault blob back into a HippocampalIndex."""
        raw = json.loads(zlib.decompress(data).decode("utf-8"))
        idx = cls()
        for item in raw.get("engrams", []):
            idx.put(MemoryEngram.model_validate(item))
        for old_id, ovr_data in raw.get("overrides", {}).items():
            idx.record_override(old_id, MemoryEngram.model_validate(ovr_data))
        for dead_id in raw.get("tombstones", []):
            idx.record_tombstone(dead_id)
        return idx

    def _index_postings(self, engram: MemoryEngram) -> None:
        self._topic_postings.setdefault(engram.topic, set()).add(engram.record_id)
        for tag in engram.tags:
            self._tag_postings.setdefault(tag, set()).add(engram.record_id)
