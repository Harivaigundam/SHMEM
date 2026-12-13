"""Ring 2 Pydantic MemoryConfig loader with YAML and ${VAR:default} substitution."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from shmemgraph.domain.models import Durability, normalize_snake_case

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _normalize_unique_tags(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        tag = normalize_snake_case(raw)
        if tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def resolve_env_placeholders(
    value: Any,
    *,
    env: Mapping[str, str] | None = None,
) -> Any:
    """Recursively expand ``${VAR:default}`` and ``${VAR}`` placeholders in parsed config data."""
    source_env = os.environ if env is None else env

    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2)
            if var_name in source_env:
                return source_env[var_name]
            if default_val is not None:
                return default_val
            raise ValueError(
                f"Missing required environment variable '{var_name}' in memory config."
            )

        return _ENV_VAR_RE.sub(_replace, value)

    if isinstance(value, list):
        return [resolve_env_placeholders(item, env=source_env) for item in value]

    if isinstance(value, dict):
        return {k: resolve_env_placeholders(v, env=source_env) for k, v in value.items()}

    return value


class BackendsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    store: str = "sqlite"
    cache: str = "in_memory"
    encryptor: str = "local_aes"
    embedder: str = "onnx_minilm_l6"


class TaxonomyConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed_tags: list[str] = Field(
        default_factory=lambda: [
            "health",
            "medication",
            "allergy",
            "diet",
            "accessibility",
            "routine",
            "work",
            "family",
            "travel",
            "finance",
            "object",
        ]
    )
    allow_open_tags: bool = True

    @field_validator("seed_tags")
    @classmethod
    def _validate_seed_tags(cls, values: list[str]) -> list[str]:
        return _normalize_unique_tags(values)


class PolicyGuardrailsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    force_high_sensitivity_tags: list[str] = Field(
        default_factory=lambda: [
            "health",
            "medical",
            "allergy",
            "medication",
            "finance",
            "legal",
            "identity",
        ]
    )
    safety_critical_min_confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    durability_default_ttl_days: dict[Durability, int | None] = Field(
        default_factory=lambda: {
            Durability.PERMANENT: None,
            Durability.EVOLVING: None,
            Durability.EPHEMERAL: 14,
        }
    )

    @field_validator("force_high_sensitivity_tags")
    @classmethod
    def _validate_high_sensitivity_tags(cls, values: list[str]) -> list[str]:
        return _normalize_unique_tags(values)


class CoreBudgetConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_chars: int = Field(default=2400, gt=0)
    rolling_7d_digest_max_chars: int = Field(default=150, gt=0)


class HybridWeightsConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    vector: float = Field(default=0.65, ge=0.0, le=1.0)
    bm25: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_sum(self) -> Self:
        if not math.isclose(self.vector + self.bm25, 1.0, abs_tol=1e-6):
            raise ValueError(
                f"hybrid_weights must sum to 1.0 (got {self.vector + self.bm25:.4f})."
            )
        return self


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_in_ram_records: int = Field(default=1000, gt=0)
    hybrid_weights: HybridWeightsConfig = Field(default_factory=HybridWeightsConfig)
    min_injection_score: float = Field(default=0.72, ge=0.0, le=1.0)
    max_injections_per_turn: int = Field(default=2, gt=0)
    max_injected_chars_per_turn: int = Field(default=250, gt=0)
    asr_stability_debounce_ms: int = Field(default=200, ge=0)
    min_domain_tokens: int = Field(default=2, ge=1)
    recall_deadline_ms: int = Field(default=150, gt=0)


class MultimodalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    keyframe_ring_buffer_seconds: int = Field(default=5, gt=0)
    keyframe_max_edge_px: int = Field(default=512, gt=0)
    stm_checkpoint_interval_seconds: int = Field(default=30, gt=0)
    redis_circuit_breaker_ms: int = Field(default=150, gt=0)


class SleepConsolidationConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    exact_stm_window_days: int = Field(default=14, gt=0)
    compaction_salience_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    model: str = "gemini-2.5-flash-lite"
    max_transcript_chars: int = Field(default=9000, gt=0)


class MemoryConfig(BaseModel):
    """Root SHmemgraph configuration loaded from ``agent_config/memory.yaml`` or dict."""

    model_config = ConfigDict(frozen=True)

    backends: BackendsConfig = Field(default_factory=BackendsConfig)
    taxonomy: TaxonomyConfig = Field(default_factory=TaxonomyConfig)
    policy_guardrails: PolicyGuardrailsConfig = Field(default_factory=PolicyGuardrailsConfig)
    core_budget: CoreBudgetConfig = Field(default_factory=CoreBudgetConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    multimodal: MultimodalConfig = Field(default_factory=MultimodalConfig)
    sleep_consolidation: SleepConsolidationConfig = Field(default_factory=SleepConsolidationConfig)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        env: Mapping[str, str] | None = None,
    ) -> Self:
        """Build a validated ``MemoryConfig`` from a mapping (with optional ``memory:`` root)."""
        root = data["memory"] if "memory" in data and isinstance(data["memory"], Mapping) else data
        resolved = resolve_env_placeholders(dict(root), env=env)
        return cls.model_validate(resolved)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        env: Mapping[str, str] | None = None,
    ) -> Self:
        """Load and validate ``MemoryConfig`` from a YAML file with env-var substitution."""
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - covered when pyyaml extra absent
            raise ImportError(
                "PyYAML is required for MemoryConfig.from_yaml(). "
                "Install with: pip install 'shmemgraph[yaml]'"
            ) from exc

        raw_text = Path(path).read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
        if not isinstance(parsed, Mapping):
            raise ValueError(
                f"Expected YAML root mapping in '{path}', got {type(parsed).__name__}."
            )
        return cls.from_dict(parsed, env=env)
