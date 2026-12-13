"""Ring 3 LocalONNXEmbedder (MiniLM-L6 int8, shared warm singleton + micro-batching)."""

from __future__ import annotations

import asyncio
import threading
import urllib.request
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = Path.home() / ".cache" / "shmemgraph" / "models" / "all-MiniLM-L6-v2-int8"
_HF_BASE = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main"
_MODEL_FILENAME = "model_quantized.onnx"
_TOKENIZER_FILENAME = "tokenizer.json"


def ensure_minilm_l6_int8_assets(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    """Ensure quantized MiniLM-L6 ONNX model and tokenizer.json exist locally."""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / _MODEL_FILENAME
    tokenizer_path = model_dir / _TOKENIZER_FILENAME

    downloads = [
        (model_path, f"{_HF_BASE}/onnx/{_MODEL_FILENAME}"),
        (tokenizer_path, f"{_HF_BASE}/{_TOKENIZER_FILENAME}"),
    ]
    for dest, url in downloads:
        if not dest.is_file() or dest.stat().st_size == 0:
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)

    return model_path, tokenizer_path


@dataclass(slots=True)
class _BatchRequest:
    texts: list[str]
    future: asyncio.Future[list[bytes]]


class LocalONNXEmbedder:
    """Quantized int8 MiniLM-L6 embedder running off the event loop with zero-wait micro-batching.

    Latency Rule 2: Instantiate once per worker process (via ``get_shared_onnx_embedder``)
    and call ``warmup()`` once at worker startup—never per user WebSocket connect.

    Zero-wait micro-batching: single requests execute immediately with 0 ms delay, while
    concurrent queries queued during active inference coalesce into a single vectorized
    ONNX Runtime batch call to minimize p95 latency under 25-50 parallel callers.
    """

    def __init__(
        self,
        *,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        dimensions: int = 384,
        max_length: int = 128,
        max_workers: int = 2,
        max_batch_size: int = 8,
        intra_op_num_threads: int = 1,
        inter_op_num_threads: int = 1,
        auto_download: bool = True,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._dimensions = dimensions
        self._max_length = max_length
        self._max_workers = max_workers
        self._max_batch_size = max_batch_size
        self._intra_op_threads = intra_op_num_threads
        self._inter_op_threads = inter_op_num_threads
        self._auto_download = auto_download

        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="shmemgraph-onnx",
        )
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._input_names: set[str] = set()
        self._warmed_up = False

        # Per-event-loop zero-wait micro-batch state.
        self._queue_lock = threading.Lock()
        self._pending: deque[_BatchRequest] = deque()
        self._in_flight_workers: int = 0

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def is_warmed_up(self) -> bool:
        return self._warmed_up

    def warmup(self) -> None:
        """Load ONNX session + tokenizer once and execute one dummy inference."""
        with self._lock:
            if self._warmed_up:
                return
            self._load_locked()
            self._encode_sync(["warmup query"])
            self._warmed_up = True

    async def encode_int8(self, texts: Sequence[str]) -> list[bytes]:
        """Encode ``texts`` into L2-normalized signed int8 vectors serialized as ``bytes``."""
        if not texts:
            return []
        if not self._warmed_up:
            self.warmup()

        loop = asyncio.get_running_loop()
        text_list = list(texts)

        # Large explicit batch (e.g., hydration) runs directly without micro-batch splitting.
        if len(text_list) >= self._max_batch_size:
            return await loop.run_in_executor(self._executor, self._encode_sync, text_list)

        fut: asyncio.Future[list[bytes]] = loop.create_future()
        req = _BatchRequest(texts=text_list, future=fut)

        with self._queue_lock:
            self._pending.append(req)
            if self._in_flight_workers < self._max_workers:
                self._in_flight_workers += 1
                # Schedule drain on next loop tick so concurrent gather() callers coalesce!
                loop.call_soon(self._dispatch_batch, loop)

        return await fut

    def _dispatch_batch(self, loop: asyncio.AbstractEventLoop) -> None:
        batch_reqs: list[_BatchRequest] = []
        flat_texts: list[str] = []

        with self._queue_lock:
            while self._pending and (
                not flat_texts
                or len(flat_texts) + len(self._pending[0].texts) <= self._max_batch_size
            ):
                req = self._pending.popleft()
                batch_reqs.append(req)
                flat_texts.extend(req.texts)

            if not batch_reqs:
                self._in_flight_workers -= 1
                return

            # If more pending items remain and another worker slot is free, wake it too.
            if self._pending and self._in_flight_workers < self._max_workers:
                self._in_flight_workers += 1
                loop.call_soon(self._dispatch_batch, loop)

        async_fut = loop.run_in_executor(self._executor, self._encode_sync, flat_texts)

        def _on_done(done_fut: asyncio.Future[list[bytes]]) -> None:
            try:
                all_vecs = done_fut.result()
            except BaseException as exc:  # pragma: no cover - defensive propagation
                for r in batch_reqs:
                    if not r.future.done():
                        r.future.set_exception(exc)
            else:
                offset = 0
                for r in batch_reqs:
                    count = len(r.texts)
                    if not r.future.done():
                        r.future.set_result(all_vecs[offset : offset + count])
                    offset += count
            finally:
                with self._queue_lock:
                    if self._pending:
                        loop.call_soon(self._dispatch_batch, loop)
                    else:
                        self._in_flight_workers -= 1

        async_fut.add_done_callback(_on_done)

    def close(self) -> None:
        """Shut down the worker thread pool cleanly."""
        self._executor.shutdown(wait=False)

    def _load_locked(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - tested when [onnx] absent
            raise ImportError(
                "LocalONNXEmbedder requires optional dependencies. "
                "Install with: pip install 'shmemgraph[onnx]'"
            ) from exc

        if self._auto_download:
            model_path, tokenizer_path = ensure_minilm_l6_int8_assets(self._model_dir)
        else:
            model_path = self._model_dir / _MODEL_FILENAME
            tokenizer_path = self._model_dir / _TOKENIZER_FILENAME
            if not model_path.is_file() or not tokenizer_path.is_file():
                raise FileNotFoundError(
                    f"Missing ONNX assets in '{self._model_dir}' (auto_download=False)."
                )

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.enable_truncation(max_length=self._max_length)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = self._intra_op_threads
        sess_options.inter_op_num_threads = self._inter_op_threads
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        self._tokenizer = tokenizer
        self._session = session
        self._input_names = {inp.name for inp in session.get_inputs()}

    def _encode_sync(self, texts: list[str]) -> list[bytes]:
        import numpy as np

        assert self._tokenizer is not None
        assert self._session is not None

        encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feeds: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run(None, feeds)
        token_embeddings = outputs[0]  # (batch, seq_len, hidden)

        # Mean pooling masked by attention_mask.
        mask_expanded = attention_mask[:, :, np.newaxis].astype(np.float32)
        summed = np.sum(token_embeddings * mask_expanded, axis=1)
        counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts

        # L2 normalize and quantize to signed int8 in [-127, 127].
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, a_min=1e-9, a_max=None)
        quantized = np.clip(np.round(normalized * 127.0), -127, 127).astype(np.int8)

        return [quantized[i].tobytes() for i in range(quantized.shape[0])]


_SHARED_LOCK = threading.Lock()
_SHARED_INSTANCE: LocalONNXEmbedder | None = None


def get_shared_onnx_embedder(
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    max_workers: int = 2,
    intra_op_num_threads: int = 1,
) -> LocalONNXEmbedder:
    """Return the worker-process shared LocalONNXEmbedder singleton (warmed once)."""
    global _SHARED_INSTANCE
    with _SHARED_LOCK:
        if _SHARED_INSTANCE is None:
            _SHARED_INSTANCE = LocalONNXEmbedder(
                model_dir=model_dir,
                max_workers=max_workers,
                intra_op_num_threads=intra_op_num_threads,
            )
            _SHARED_INSTANCE.warmup()
        return _SHARED_INSTANCE


def reset_shared_onnx_embedder() -> None:
    """Close and clear the shared singleton (primarily for clean test teardown)."""
    global _SHARED_INSTANCE
    with _SHARED_LOCK:
        if _SHARED_INSTANCE is not None:
            _SHARED_INSTANCE.close()
            _SHARED_INSTANCE = None
