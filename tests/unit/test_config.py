"""Unit tests for Ring 2 MemoryConfig YAML + env-var loader."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from shmemgraph.application.config import MemoryConfig, resolve_env_placeholders
from shmemgraph.domain.models import Durability

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_resolve_env_placeholders_handles_defaults_overrides_and_nesting() -> None:
    raw = {
        "store": "${MEMORY_STORE_BACKEND:sqlite}",
        "nested": ["${CUSTOM_KEY:fallback}", {"plain": "value"}],
        "inline": "prefix-${INLINE_VAR:mid}-suffix",
    }
    env = {"MEMORY_STORE_BACKEND": "firestore", "INLINE_VAR": "gcp"}
    resolved = resolve_env_placeholders(raw, env=env)
    assert resolved == {
        "store": "firestore",
        "nested": ["fallback", {"plain": "value"}],
        "inline": "prefix-gcp-suffix",
    }


def test_resolve_env_placeholders_raises_on_missing_required_var() -> None:
    with pytest.raises(ValueError, match="MISSING_SECRET"):
        resolve_env_placeholders("${MISSING_SECRET}", env={})


def test_load_default_agent_config_memory_yaml() -> None:
    yaml_path = REPO_ROOT / "agent_config" / "memory.yaml"
    cfg = MemoryConfig.from_yaml(yaml_path, env={})

    assert cfg.backends.store == "sqlite"
    assert cfg.backends.cache == "in_memory"
    assert cfg.backends.encryptor == "local_aes"
    assert cfg.backends.embedder == "onnx_minilm_l6"
    assert "allergy" in cfg.taxonomy.seed_tags
    assert "allergy" in cfg.policy_guardrails.force_high_sensitivity_tags
    assert cfg.policy_guardrails.safety_critical_min_confidence == pytest.approx(0.90)
    assert cfg.policy_guardrails.durability_default_ttl_days[Durability.EPHEMERAL] == 14
    assert cfg.policy_guardrails.durability_default_ttl_days[Durability.PERMANENT] is None
    assert cfg.core_budget.max_chars == 2400
    assert cfg.core_budget.rolling_7d_digest_max_chars == 150
    assert cfg.retrieval.recall_deadline_ms == 150
    assert cfg.multimodal.redis_circuit_breaker_ms == 150
    assert cfg.sleep_consolidation.exact_stm_window_days == 14


def test_load_yaml_with_gcp_env_overrides() -> None:
    yaml_path = REPO_ROOT / "agent_config" / "memory.yaml"
    cfg = MemoryConfig.from_yaml(
        yaml_path,
        env={
            "MEMORY_STORE_BACKEND": "firestore",
            "MEMORY_CACHE_BACKEND": "redis",
            "MEMORY_ENCRYPTOR": "cloud_kms",
            "MEMORY_EMBEDDER": "onnx_minilm_l6",
        },
    )
    assert cfg.backends.store == "firestore"
    assert cfg.backends.cache == "redis"
    assert cfg.backends.encryptor == "cloud_kms"


def test_from_dict_supports_both_wrapped_and_unwrapped_roots() -> None:
    unwrapped = MemoryConfig.from_dict({"core_budget": {"max_chars": 2000}})
    assert unwrapped.core_budget.max_chars == 2000

    wrapped = MemoryConfig.from_dict({"memory": {"core_budget": {"max_chars": 1800}}})
    assert wrapped.core_budget.max_chars == 1800


def test_config_rejects_invalid_hybrid_weights_and_normalizes_guardrail_tags() -> None:
    cfg = MemoryConfig.from_dict(
        {
            "policy_guardrails": {
                "force_high_sensitivity_tags": ["Health", "Drug-Allergy", "health"],
            }
        }
    )
    assert cfg.policy_guardrails.force_high_sensitivity_tags == ["health", "drug_allergy"]

    with pytest.raises(ValidationError, match=r"sum to 1\.0"):
        MemoryConfig.from_dict(
            {"retrieval": {"hybrid_weights": {"vector": 0.8, "bm25": 0.5}}}
        )


def test_from_yaml_raises_on_non_mapping_document(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        MemoryConfig.from_yaml(bad_yaml)
