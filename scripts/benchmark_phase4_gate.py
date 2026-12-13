"""Phase 4 Real ONNX Latency, Concurrency & RAM Gate Benchmark.

Measures against the locked targets in docs/memory_library_build_plan_v1_mvp_v2_scale.md:
- Fixture: 1,000 realistic records with varied text lengths, open tags, exact_kv, int8[384]
  embeddings + populated 5-frame KeyframeRingBuffer (5 x 30 KB = 150 KB).
- Single-stream: 1,000 queries (p50, p95, p99 for embedding, cascade search, total).
- Concurrency: 25 and 50 simultaneous queries through ThreadPoolExecutor (2-vCPU parity).
- RAM: per-session InRAMMicroIndex + KeyframeRingBuffer via tracemalloc (<= 1.5 MB).
"""

from __future__ import annotations

import asyncio
import gc
import math
import time
import tracemalloc
from datetime import UTC, datetime, timedelta

from shmemgraph.adapters.onnx import get_shared_onnx_embedder, reset_shared_onnx_embedder
from shmemgraph.application.indexing import InRAMMicroIndex, KeyframeRingBuffer
from shmemgraph.domain.models import (
    Durability,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)

_TOPICS_AND_TEMPLATES: list[tuple[str, list[str], str]] = [
    (
        "diet",
        ["diet", "routine"],
        "Logged meal #{i}: south Indian idli with sambar and coconut chutney at {h}:00 AM",
    ),
    (
        "routine",
        ["routine", "fitness"],
        "Morning walk #{i} around Cubbon Park covering {d} km in pleasant weather",
    ),
    (
        "work",
        ["work", "project"],
        "Sprint review #{i} discussed VisionMate latency targets and GCP Firestore quota",
    ),
    (
        "travel",
        ["travel", "family"],
        "Trip note #{i}: booked train ticket to Mysore for weekend visit with relatives",
    ),
    (
        "object",
        ["object", "home"],
        "Placed spare reading glasses #{i} inside top desk drawer beside blue notebook",
    ),
    (
        "car_service",
        ["errand", "car"],
        "Vehicle maintenance #{i}: oil change and tire pressure check at Indiranagar garage",
    ),
    (
        "medication",
        ["health", "medication"],
        "Active dosage note #{i}: Metformin {dose}mg taken after dinner with water",
    ),
    (
        "allergy",
        ["health", "allergy", "antibiotic"],
        "Allergy incident #{i}: Mysore ER warned to avoid Sulfamethoxazole sulfa tablets",
    ),
]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _build_fixture_records(count: int = 1000) -> list[MemoryRecord]:
    base = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    records: list[MemoryRecord] = []
    for i in range(count):
        topic, tags, tmpl = _TOPICS_AND_TEMPLATES[i % len(_TOPICS_AND_TEMPLATES)]
        is_high = "health" in tags
        ts = base - timedelta(hours=i * 3)
        text = tmpl.format(i=i, h=7 + (i % 4), d=2 + (i % 5), dose=250 if i % 2 == 0 else 500)
        kv: dict[str, str | int | float | bool | None] = (
            {"drug": "Metformin", "dose_mg": 250}
            if topic == "medication"
            else {"entry_no": i}
        )
        records.append(
            MemoryRecord(
                record_id=f"mem_{i:04d}",
                uid="bench_user",
                text=text,
                topic=topic,
                tags=tags,
                exact_kv=kv,
                tier=MemoryTier.LTM_DEEP,
                policy=PolicyTraits(
                    sensitivity=Sensitivity.HIGH if is_high else Sensitivity.NORMAL,
                    durability=Durability.EVOLVING,
                    safety_critical=(topic == "allergy"),
                ),
                source=MemorySource.USER_CONFIRMED,
                salience=0.8 if is_high else 0.45,
                created_at=ts,
                updated_at=ts,
                valid_from=ts,
            )
        )
    return records


async def run_benchmark() -> None:
    print("=== Phase 4 Real ONNX Latency, Concurrency & RAM Gate ===")
    # Warm singleton once (2 workers, 1 intra-op thread -> 2-vCPU parity).
    t_warm0 = time.perf_counter()
    embedder = get_shared_onnx_embedder(max_workers=2, intra_op_num_threads=1)
    t_warm1 = time.perf_counter()
    print(f"ONNX singleton load + warmup: {(t_warm1 - t_warm0) * 1000:.1f} ms")

    records = _build_fixture_records(1000)
    # Precompute embeddings for NORMAL records (HIGH records are never embedded per policy!).
    normal_indices = [
        i for i, r in enumerate(records) if r.policy.sensitivity == Sensitivity.NORMAL
    ]
    normal_texts = [records[i].text for i in normal_indices]
    normal_vecs = await embedder.encode_int8(normal_texts)
    vec_map = dict(zip(normal_indices, normal_vecs, strict=True))
    items = [(r, vec_map.get(i)) for i, r in enumerate(records)]

    # Measure per-session RAM (InRAMMicroIndex + 5x30KB KeyframeRingBuffer).
    gc.collect()
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()

    index = InRAMMicroIndex(dimensions=384, max_records=1000)
    index.hydrate(items)
    ring = KeyframeRingBuffer(window_seconds=5, max_frames=5)
    for k in range(5):
        ring.push(timestamp_ms=1000 + k * 900, jpeg_bytes=bytes([k % 256]) * 30_720)

    snap_after = tracemalloc.take_snapshot()
    diff = snap_after.compare_to(snap_before, "lineno")
    ram_bytes = sum(stat.size_diff for stat in diff if stat.size_diff > 0)
    ram_mb = ram_bytes / (1024 * 1024)
    tracemalloc.stop()

    print(
        f"Per-session RAM (1,000 records + 5x30KB keyframes): "
        f"{ram_mb:.3f} MB ({ram_bytes:,} bytes) [target <= 1.500 MB]"
    )

    # Single-stream benchmark: 1,000 queries.
    sample_queries = [
        ("what did I eat for breakfast idli sambar", ["diet"]),
        ("where did I put my reading glasses", ["object"]),
        ("when is my Mysore train trip with family", ["travel"]),
        ("car oil change Indiranagar garage", None),
        ("VisionMate latency targets Firestore quota", ["work"]),
        ("Metformin nightly dosage after dinner", ["medication"]),
        ("Sulfamethoxazole sulfa tablet allergy Mysore", ["allergy"]),
        ("morning walk Cubbon Park distance", None),
    ]

    emb_ms: list[float] = []
    cascade_ms: list[float] = []
    total_ms: list[float] = []

    for i in range(1000):
        q_text, q_tags = sample_queries[i % len(sample_queries)]
        t0 = time.perf_counter()
        q_vec = (await embedder.encode_int8([q_text]))[0]
        t1 = time.perf_counter()
        hits = index.search(
            query_text=q_text,
            query_vector=q_vec,
            query_tags=q_tags,
            top_k=5,
        )
        t2 = time.perf_counter()
        assert len(hits) > 0
        emb_ms.append((t1 - t0) * 1000.0)
        cascade_ms.append((t2 - t1) * 1000.0)
        total_ms.append((t2 - t0) * 1000.0)

    emb_ms.sort()
    cascade_ms.sort()
    total_ms.sort()

    print("\n--- Single-Stream (1,000 queries) ---")
    print(
        f"Query embedding (ONNX MiniLM int8): "
        f"p50={_percentile(emb_ms, 50):.2f} ms | "
        f"p95={_percentile(emb_ms, 95):.2f} ms | "
        f"p99={_percentile(emb_ms, 99):.2f} ms"
    )
    print(
        f"Cascade search (1,000 records):     "
        f"p50={_percentile(cascade_ms, 50):.2f} ms | "
        f"p95={_percentile(cascade_ms, 95):.2f} ms | "
        f"p99={_percentile(cascade_ms, 99):.2f} ms [target <= 3.00 ms]"
    )
    print(
        f"Recall core (embed + cascade):      "
        f"p50={_percentile(total_ms, 50):.2f} ms | "
        f"p95={_percentile(total_ms, 95):.2f} ms | "
        f"p99={_percentile(total_ms, 99):.2f} ms [target <= 13.00 ms]"
    )

    # Concurrency benchmark: 25 and 50 parallel queries.
    async def _one_query(idx_i: int) -> float:
        qt, qtags = sample_queries[idx_i % len(sample_queries)]
        s0 = time.perf_counter()
        qv = (await embedder.encode_int8([qt]))[0]
        index.search(query_text=qt, query_vector=qv, query_tags=qtags, top_k=5)
        return (time.perf_counter() - s0) * 1000.0

    for concurrency in (25, 50):
        t_c0 = time.perf_counter()
        latencies = sorted(
            await asyncio.gather(*(_one_query(i) for i in range(concurrency)))
        )
        t_c1 = time.perf_counter()
        wall_ms = (t_c1 - t_c0) * 1000.0
        print(f"\n--- Concurrency ({concurrency} parallel queries, wall={wall_ms:.1f} ms) ---")
        print(
            f"End-to-end (embed + cascade):       "
            f"p50={_percentile(latencies, 50):.2f} ms | "
            f"p95={_percentile(latencies, 95):.2f} ms | "
            f"p99={_percentile(latencies, 99):.2f} ms"
        )

    index.wipe()
    ring.wipe()
    reset_shared_onnx_embedder()


if __name__ == "__main__":
    asyncio.run(run_benchmark())
