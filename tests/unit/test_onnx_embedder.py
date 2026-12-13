"""Tests for Ring 3 LocalONNXEmbedder (skipped automatically if [onnx] extra not installed)."""

from __future__ import annotations

import array
import importlib.util

import pytest

from shmemgraph.adapters.onnx import (
    LocalONNXEmbedder,
    get_shared_onnx_embedder,
    reset_shared_onnx_embedder,
)
from shmemgraph.application.ports import Embedder

_HAS_ONNX = (
    importlib.util.find_spec("onnxruntime") is not None
    and importlib.util.find_spec("tokenizers") is not None
    and importlib.util.find_spec("numpy") is not None
)


def _cosine_int8(a: bytes, b: bytes) -> float:
    va = array.array("b")
    vb = array.array("b")
    va.frombytes(a)
    vb.frombytes(b)
    return sum(x * y for x, y in zip(va, vb, strict=True)) / (127.0 * 127.0)


def test_onnx_embedder_conforms_to_embedder_protocol() -> None:
    emb = LocalONNXEmbedder(auto_download=False)
    try:
        assert isinstance(emb, Embedder)
        assert emb.dimensions == 384
        assert emb.is_warmed_up is False
    finally:
        emb.close()


@pytest.mark.skipif(not _HAS_ONNX, reason="Install shmemgraph[onnx] to run ONNX tests")
async def test_onnx_embedder_real_minilm_semantic_similarity_and_singleton() -> None:
    try:
        emb1 = get_shared_onnx_embedder()
        emb2 = get_shared_onnx_embedder()
        assert emb1 is emb2
        assert emb1.is_warmed_up is True

        assert await emb1.encode_int8([]) == []

        vecs = await emb1.encode_int8(
            [
                "Allergic to Sulfamethoxazole antibiotic rash",
                "Sulfa drug allergy causes severe skin rash",
                "Car tire rotation appointment next Friday",
            ]
        )
        assert len(vecs) == 3
        assert all(len(v) == 384 for v in vecs)

        sim_related = _cosine_int8(vecs[0], vecs[1])
        sim_unrelated = _cosine_int8(vecs[0], vecs[2])
        assert sim_related > 0.60
        assert sim_related > sim_unrelated + 0.30
    finally:
        reset_shared_onnx_embedder()
