"""Phase 7 Gate: Shared Liskov Contract Suites & Behavioral Tests for Production Adapters.

Runs the EXACT SAME Liskov contract assertions from tests/contracts/ against:
- FirestoreRecordStore & FirestoreSummaryStore (GCP)
- CloudKMSEncryptor (GCP KMS 1 DEK/user + local AES-256-GCM + O(1) crypto erasure)
- GCSVaultBlobStore (GCP Cloud Storage v2 byte-range archive)
- RedisCoreCache (atomic MULTI/EXEC + 150 ms circuit breaker), RedisCheckpointCache (zstd/zlib),
  and RedisInvalidationBus (Pub/Sub)
- GeminiSinglePassLLM & GeminiLiveContextSink (immutable system_instruction + turn_complete=False)
- Optional LangGraph memory node bridge
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from shmemgraph import MemoryConfig, ShmemGraphBuilder
from shmemgraph.adapters.gcp import (
    CloudKMSEncryptor,
    FirestoreRecordStore,
    FirestoreSummaryStore,
    GCSVaultBlobStore,
    InMemoryWrappedDEKStore,
)
from shmemgraph.adapters.gemini import GeminiLiveContextSink, GeminiSinglePassLLM
from shmemgraph.adapters.langgraph import build_langgraph_memory_nodes
from shmemgraph.adapters.local import (
    HashEmbedder,
    InMemoryCheckpointCache,
    InMemoryCoreCache,
    InMemoryInvalidationBus,
    LocalAESEncryptor,
    MockSinglePassLLM,
    SQLiteRecordStore,
    SQLiteSummaryStore,
)
from shmemgraph.adapters.redis import (
    RedisCheckpointCache,
    RedisCoreCache,
    RedisInvalidationBus,
)
from tests.contracts.cache_contract import (
    assert_checkpoint_cache_contract,
    assert_core_cache_contract,
    assert_invalidation_bus_contract,
)
from tests.contracts.security_contract import assert_encryptor_contract
from tests.contracts.store_contract import (
    assert_record_store_contract,
    assert_summary_store_contract,
    assert_vault_blob_store_contract,
)

# ---------------------------------------------------------------------------
# Lightweight in-process emulator doubles matching exact GCP / Redis / Gemini APIs
# ---------------------------------------------------------------------------


class _FakeDocSnapshot:
    def __init__(self, doc_id: str, data: dict[str, Any] | None) -> None:
        self.id = doc_id
        self._data = data

    @property
    def exists(self) -> bool:
        return self._data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None


class _FakeDocRef:
    def __init__(self, store: dict[str, dict[str, Any]], path: str, doc_id: str) -> None:
        self._store = store
        self._path = path
        self.id = doc_id

    def collection(self, name: str) -> _FakeCollectionRef:
        return _FakeCollectionRef(self._store, f"{self._path}/{name}")

    async def get(self) -> _FakeDocSnapshot:
        return _FakeDocSnapshot(self.id, self._store.get(self._path))

    async def set(self, data: dict[str, Any]) -> None:
        self._store[self._path] = dict(data)

    async def delete(self) -> None:
        self._store.pop(self._path, None)


class _FakeCollectionRef:
    def __init__(
        self,
        store: dict[str, dict[str, Any]],
        prefix: str,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> None:
        self._store = store
        self._prefix = prefix
        self._filters = filters or []

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self._store, f"{self._prefix}/{doc_id}", doc_id)

    def where(self, field: str, op: str, value: Any) -> _FakeCollectionRef:
        return _FakeCollectionRef(self._store, self._prefix, [*self._filters, (field, op, value)])

    async def stream(self) -> AsyncIterator[_FakeDocSnapshot]:
        prefix_slash = f"{self._prefix}/"
        for path, data in list(self._store.items()):
            if not path.startswith(prefix_slash):
                continue
            rest = path[len(prefix_slash) :]
            if "/" in rest:
                continue
            if self._matches(data):
                yield _FakeDocSnapshot(rest, data)

    def _matches(self, data: dict[str, Any]) -> bool:
        for field, op, val in self._filters:
            cur = data.get(field)
            if op == "==" and cur != val:
                return False
            if op == "in" and cur not in val:
                return False
            if op == ">=" and (cur is None or cur < val):
                return False
        return True


class _FakeWriteBatch:
    def __init__(self) -> None:
        self._ops: list[tuple[str, _FakeDocRef, dict[str, Any] | None]] = []

    def set(self, ref: _FakeDocRef, data: dict[str, Any]) -> None:
        self._ops.append(("set", ref, dict(data)))

    def delete(self, ref: _FakeDocRef) -> None:
        self._ops.append(("delete", ref, None))

    async def commit(self) -> None:
        for kind, ref, data in self._ops:
            if kind == "set" and data is not None:
                await ref.set(data)
            elif kind == "delete":
                await ref.delete()
        self._ops.clear()


class _FakeFirestoreAsyncClient:
    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    def collection(self, name: str) -> _FakeCollectionRef:
        return _FakeCollectionRef(self._store, name)

    def batch(self) -> _FakeWriteBatch:
        return _FakeWriteBatch()


class _FakeKMSResponse:
    def __init__(self, *, ciphertext: bytes = b"", plaintext: bytes = b"") -> None:
        self.ciphertext = ciphertext
        self.plaintext = plaintext


class _FakeKMSClient:
    """Deterministic XOR-mask KMS double verifying AAD binding on wrap/unwrap."""

    def __init__(self) -> None:
        self.encrypt_calls = 0
        self.decrypt_calls = 0

    def encrypt(self, *, request: dict[str, Any]) -> _FakeKMSResponse:
        self.encrypt_calls += 1
        pt: bytes = request["plaintext"]
        aad: bytes = request.get("additional_authenticated_data", b"")
        ct = aad + b"::" + bytes(b ^ 0x5A for b in pt)
        return _FakeKMSResponse(ciphertext=ct)

    def decrypt(self, *, request: dict[str, Any]) -> _FakeKMSResponse:
        self.decrypt_calls += 1
        ct: bytes = request["ciphertext"]
        aad: bytes = request.get("additional_authenticated_data", b"")
        expected_prefix = aad + b"::"
        if not ct.startswith(expected_prefix):
            raise ValueError("KMS AAD mismatch")
        masked = ct[len(expected_prefix) :]
        return _FakeKMSResponse(plaintext=bytes(b ^ 0x5A for b in masked))


class _FakeGCSBlob:
    def __init__(self, bucket: _FakeGCSBucket, name: str) -> None:
        self._bucket = bucket
        self.name = name
        self.metadata: dict[str, str] | None = None

    def exists(self) -> bool:
        return self.name in self._bucket.objects

    def reload(self) -> None:
        self.metadata = self._bucket.metadata.get(self.name)

    def upload_from_string(
        self, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        self._bucket.objects[self.name] = bytes(data)
        if self.metadata is not None:
            self._bucket.metadata[self.name] = dict(self.metadata)

    def download_as_bytes(
        self,
        *,
        start: int | None = None,
        end: int | None = None,
    ) -> bytes:
        raw = self._bucket.objects[self.name]
        if start is not None and end is not None:
            return raw[start : end + 1]
        return raw

    def delete(self) -> None:
        self._bucket.objects.pop(self.name, None)
        self._bucket.metadata.pop(self.name, None)


class _FakeGCSBucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.metadata: dict[str, dict[str, str]] = {}

    def blob(self, name: str) -> _FakeGCSBlob:
        b = _FakeGCSBlob(self, name)
        b.metadata = self.metadata.get(name)
        return b


class _FakeRedisPipeline:
    def __init__(self, client: _FakeRedisClient) -> None:
        self._client = client
        self._cmds: list[tuple[str, tuple[Any, ...]]] = []

    def incr(self, key: str) -> _FakeRedisPipeline:
        self._cmds.append(("incr", (key,)))
        return self

    def setex(self, key: str, ttl: int, val: bytes | str) -> _FakeRedisPipeline:
        self._cmds.append(("setex", (key, ttl, val)))
        return self

    async def execute(self) -> list[Any]:
        results: list[Any] = []
        for cmd, args in self._cmds:
            if cmd == "incr":
                k = args[0]
                cur = int(self._client.kv.get(k, b"0")) + 1
                self._client.kv[k] = str(cur).encode()
                results.append(cur)
            elif cmd == "setex":
                k, _ttl, val = args
                self._client.kv[k] = val.encode() if isinstance(val, str) else bytes(val)
                results.append(True)
        self._cmds.clear()
        return results

    async def __aenter__(self) -> _FakeRedisPipeline:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeRedisPubSub:
    def __init__(self, client: _FakeRedisClient) -> None:
        self._client = client
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._channels: set[str] = set()

    async def subscribe(self, channel: str) -> None:
        self._channels.add(channel)
        self._client.channels.setdefault(channel, []).append(self._queue)

    async def unsubscribe(self, channel: str) -> None:
        self._channels.discard(channel)
        subs = self._client.channels.get(channel)
        if subs and self._queue in subs:
            subs.remove(self._queue)

    async def listen(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            yield await self._queue.get()

    async def close(self) -> None:
        for ch in list(self._channels):
            await self.unsubscribe(ch)


class _FakeRedisClient:
    def __init__(self, *, delay_s: float = 0.0, fail_reads: bool = False) -> None:
        self.kv: dict[str, bytes] = {}
        self.channels: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self.delay_s = delay_s
        self.fail_reads = fail_reads

    async def mget(self, *keys: str) -> list[bytes | None]:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.fail_reads:
            raise ConnectionError("Redis unavailable")
        return [self.kv.get(k) for k in keys]

    async def get(self, key: str) -> bytes | None:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return self.kv.get(key)

    async def setex(self, key: str, ttl: int, val: bytes | str) -> bool:
        self.kv[key] = val.encode() if isinstance(val, str) else bytes(val)
        return True

    async def delete(self, *keys: str) -> int:
        count = 0
        for k in keys:
            if k in self.kv:
                del self.kv[k]
                count += 1
        return count

    def pipeline(self, transaction: bool = True) -> _FakeRedisPipeline:
        return _FakeRedisPipeline(self)

    async def publish(self, channel: str, message: bytes | str) -> int:
        payload = message.encode() if isinstance(message, str) else message
        queues = self.channels.get(channel, [])
        for q in queues:
            q.put_nowait({"type": "message", "channel": channel.encode(), "data": payload})
        return len(queues)

    def pubsub(self) -> _FakeRedisPubSub:
        return _FakeRedisPubSub(self)


# ---------------------------------------------------------------------------
# 1. GCP Liskov Contract Tests (Firestore, Cloud KMS, GCS)
# ---------------------------------------------------------------------------


async def test_firestore_record_and_summary_stores_pass_shared_contracts() -> None:
    client = _FakeFirestoreAsyncClient()
    await assert_record_store_contract(FirestoreRecordStore(client=client))
    await assert_summary_store_contract(FirestoreSummaryStore(client=client))


async def test_cloud_kms_encryptor_passes_shared_security_contract_with_1_dek_per_user() -> None:
    kms = _FakeKMSClient()
    encryptor = CloudKMSEncryptor(
        kms_key_name="projects/p/locations/global/keyRings/r/cryptoKeys/k",
        kms_client=kms,
        dek_store=InMemoryWrappedDEKStore(),
    )
    await assert_encryptor_contract(encryptor)
    # 2 mints (initial + post-destroy) -> confirms 1 DEK per user lifecycle
    assert kms.encrypt_calls == 2


async def test_gcs_vault_blob_store_passes_shared_v2_contract() -> None:
    store = GCSVaultBlobStore(bucket=_FakeGCSBucket())
    await assert_vault_blob_store_contract(store)


# ---------------------------------------------------------------------------
# 2. Redis Liskov Contract Tests + 150 ms Circuit Breaker Degradation
# ---------------------------------------------------------------------------


async def test_redis_adapters_pass_shared_cache_and_bus_contracts() -> None:
    redis_client = _FakeRedisClient()
    await assert_core_cache_contract(RedisCoreCache(client=redis_client, circuit_breaker_ms=150))
    await assert_checkpoint_cache_contract(
        RedisCheckpointCache(client=redis_client, circuit_breaker_ms=150)
    )
    await assert_invalidation_bus_contract(RedisInvalidationBus(client=redis_client))


async def test_redis_core_cache_150ms_circuit_breaker_degrades_gracefully() -> None:
    slow_redis = _FakeRedisClient(delay_s=0.12)
    cache = RedisCoreCache(client=slow_redis, circuit_breaker_ms=30)
    assert await cache.get_core("u_slow") is None

    broken_redis = _FakeRedisClient(fail_reads=True)
    broken_cache = RedisCoreCache(client=broken_redis, circuit_breaker_ms=150)
    assert await broken_cache.get_core("u_err") is None


# ---------------------------------------------------------------------------
# 3. Gemini Adapters Tests (SinglePassLLM + LiveContextSink)
# ---------------------------------------------------------------------------


class _FakeGeminiResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeGeminiModels:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> _FakeGeminiResponse:
        self.calls.append(kwargs)
        return _FakeGeminiResponse(self._responses.pop(0))


class _FakeGenAIClient:
    def __init__(self, responses: list[str]) -> None:
        self.models = _FakeGeminiModels(responses)


class _FakeGeminiLiveSession:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_client_content(self, *, turns: Any, turn_complete: bool = True) -> None:
        self.sent.append({"turns": turns, "turn_complete": turn_complete})


async def test_gemini_single_pass_llm_parses_structured_stm_and_consolidation_with_jpeg() -> None:
    stm_json = json.dumps(
        {
            "records": [
                {
                    "text": "Allergic to Sulfamethoxazole",
                    "topic": "Drug Allergy",
                    "tags": ["Health", "Allergy"],
                    "exact_kv": {"drug": "Sulfamethoxazole"},
                    "sensitivity": "high",
                    "durability": "permanent",
                    "safety_critical": True,
                    "confidence": 0.96,
                }
            ]
        }
    )
    cons_json = json.dumps(
        {
            "ops": [
                {
                    "op": "ADD",
                    "reason": "new verified allergy",
                    "record": {
                        "text": "Allergic to Sulfamethoxazole",
                        "topic": "allergy",
                        "tags": ["health", "allergy"],
                        "exact_kv": {"drug": "Sulfamethoxazole"},
                        "sensitivity": "high",
                        "durability": "permanent",
                        "safety_critical": True,
                        "confidence": 0.96,
                    },
                }
            ],
            "summary_bullets": ["Confirmed permanent Sulfamethoxazole avoidance"],
            "topics": ["allergy"],
        }
    )

    fake_client = _FakeGenAIClient([stm_json, cons_json])
    llm = GeminiSinglePassLLM(client=fake_client, model="gemini-2.5-flash-lite")

    stm_recs = await llm.extract_stm(
        uid="u1",
        user_text="I am allergic to this tablet",
        assistant_text="Okay, noted!",
        active_tags=["health", "allergy"],
        keyframe_jpeg=b"\xff\xd8\xffFAKEJPEG",
    )
    assert len(stm_recs) == 1
    assert stm_recs[0].topic == "drug_allergy"
    assert stm_recs[0].exact_kv == {"drug": "Sulfamethoxazole"}
    # Confirm multimodal JPEG was passed in contents
    assert len(fake_client.models.calls[0]["contents"]) == 2

    cons = await llm.consolidate_session(
        uid="u1",
        session_id="s1",
        transcript="User confirmed Sulfamethoxazole allergy.",
        stm_records=stm_recs,
        candidate_ltm=[],
        active_tags=["health", "allergy"],
    )
    assert len(cons.ops) == 1
    assert cons.summary_bullets == ["Confirmed permanent Sulfamethoxazole avoidance"]


async def test_gemini_live_context_sink_locks_once_and_injects_turn_complete_false() -> None:
    session = _FakeGeminiLiveSession()
    sink = GeminiLiveContextSink(session=session)

    await sink.lock_system_instruction("CORE + GROUNDING")
    assert sink.system_instruction == "CORE + GROUNDING"

    # Latency Rule 5: NEVER mutate system_instruction mid-session!
    with pytest.raises(RuntimeError, match="immutable"):
        await sink.lock_system_instruction("MUTATED")

    await sink.inject_silent_context("[MEM turn=1 domain=health]\n- fact\n[/MEM]")
    assert len(session.sent) == 1
    assert session.sent[0]["turn_complete"] is False


# ---------------------------------------------------------------------------
# 4. Optional LangGraph Bridge Node Test
# ---------------------------------------------------------------------------


async def test_langgraph_bridge_nodes_expose_consolidate_and_mutate() -> None:
    cfg = MemoryConfig()
    records = SQLiteRecordStore(":memory:")
    summaries = SQLiteSummaryStore(":memory:")
    engine = (
        ShmemGraphBuilder(cfg)
        .with_record_store(records)
        .with_summary_store(summaries)
        .with_core_cache(InMemoryCoreCache())
        .with_checkpoint_cache(InMemoryCheckpointCache())
        .with_invalidation_bus(InMemoryInvalidationBus())
        .with_encryptor(LocalAESEncryptor())
        .with_embedder(HashEmbedder(dimensions=8))
        .with_llm(MockSinglePassLLM())
        .build()
    )
    try:
        nodes = build_langgraph_memory_nodes(engine)
        out = await nodes["consolidate"](
            {"uid": "u1", "session_id": "s1", "transcript": "Metformin 250mg", "stm_records": []}
        )
        assert "trace" in out
        assert out["trace"].graph_name == "consolidate"
    finally:
        records.close()
        summaries.close()
