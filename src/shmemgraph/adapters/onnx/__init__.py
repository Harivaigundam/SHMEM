"""Ring 3: Local ONNX int8 embedder adapter (shared singleton + ThreadPoolExecutor)."""

from shmemgraph.adapters.onnx.embedder import (
    DEFAULT_MODEL_DIR,
    LocalONNXEmbedder,
    ensure_minilm_l6_int8_assets,
    get_shared_onnx_embedder,
    reset_shared_onnx_embedder,
)

__all__ = [
    "DEFAULT_MODEL_DIR",
    "LocalONNXEmbedder",
    "ensure_minilm_l6_int8_assets",
    "get_shared_onnx_embedder",
    "reset_shared_onnx_embedder",
]
