"""Unit tests for Ring 2 CoreCompiler (bounded 2400-char Core + 150-char 7d digest)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from shmemgraph.application.config import CoreBudgetConfig
from shmemgraph.application.services.core_compiler import CoreCompiler
from shmemgraph.domain.grounding import GROUNDING_CONTRACT
from shmemgraph.domain.models import (
    Durability,
    EpisodicSummary,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _core_rec(
    record_id: str,
    text: str,
    *,
    topic: str = "profile",
    tags: list[str] | None = None,
    safety_critical: bool = False,
    pinned: bool = False,
    source: MemorySource = MemorySource.USER_CONFIRMED,
    exact_kv: dict[str, str | int | float | bool | None] | None = None,
    tier: MemoryTier = MemoryTier.LTM_CORE,
    salience: float = 0.9,
) -> MemoryRecord:
    ts = _utc(2026, 12, 13)
    return MemoryRecord(
        record_id=record_id,
        uid="u1",
        text=text,
        topic=topic,
        tags=tags if tags is not None else [topic],
        exact_kv=exact_kv or {},
        tier=tier,
        policy=PolicyTraits(
            sensitivity=Sensitivity.HIGH if safety_critical else Sensitivity.NORMAL,
            durability=Durability.PERMANENT,
            safety_critical=safety_critical,
        ),
        source=source,
        salience=salience,
        pinned=pinned,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
    )


def test_core_compiler_builds_four_bounded_blocks_with_7d_digest() -> None:
    now = _utc(2026, 12, 13)
    compiler = CoreCompiler(CoreBudgetConfig(max_chars=2400, rolling_7d_digest_max_chars=150))

    records = [
        _core_rec(
            "a1",
            "Severe allergy to Sulfamethoxazole (ER 2018)",
            topic="allergy",
            safety_critical=True,
            pinned=True,
            exact_kv={"drug": "Sulfamethoxazole"},
        ),
        _core_rec(
            "m1",
            "Metformin 250mg nightly",
            topic="medication",
            pinned=True,
            source=MemorySource.USER_MANUAL,
            exact_kv={"dose_mg": 250},
        ),
        _core_rec(
            "p1",
            "Prefers concise spoken instructions in English",
            topic="accessibility",
        ),
        # Non-LTM_CORE record should be excluded
        _core_rec(
            "deep1",
            "Deep archive note not in core",
            topic="travel",
            tier=MemoryTier.LTM_DEEP,
        ),
    ]
    summaries = [
        EpisodicSummary(
            summary_id="s_recent",
            uid="u1",
            session_id="sess1",
            bullets=["Logged idli breakfast", "Checked Metformin refill"],
            topics=["diet", "medication"],
            created_at=now - timedelta(days=1),
        ),
        EpisodicSummary(
            summary_id="s_old",
            uid="u1",
            session_id="sess0",
            bullets=["Old summary from 20 days ago should be skipped"],
            topics=["travel"],
            created_at=now - timedelta(days=20),
        ),
    ]

    compiled = compiler.compile_core(records, summaries, now=now)
    assert len(compiled) <= 2400
    assert "[SAFETY & ALLERGIES]" in compiled
    assert "Sulfamethoxazole" in compiled
    assert "[ACTIVE MEDS & PINNED]" in compiled
    assert "Metformin 250mg nightly" in compiled
    assert "[PROFILE & PREFERENCES]" in compiled
    assert "concise spoken instructions" in compiled
    assert "[ROLLING 7D DIGEST]" in compiled
    assert "Logged idli breakfast" in compiled
    assert "Old summary from 20 days ago" not in compiled
    assert "Deep archive note not in core" not in compiled


def test_core_compiler_enforces_strict_max_chars_and_digest_cap_preserving_safety() -> None:
    now = _utc(2026, 12, 13)
    compiler = CoreCompiler(CoreBudgetConfig(max_chars=300, rolling_7d_digest_max_chars=80))

    records = [
        _core_rec("s1", "CRITICAL: Sulfa allergy", topic="allergy", safety_critical=True),
        *[
            _core_rec(f"p{i}", f"Profile preference detail number {i} " + ("x" * 60))
            for i in range(10)
        ],
    ]
    summaries = [
        EpisodicSummary(
            summary_id="sum1",
            uid="u1",
            session_id="s1",
            bullets=["Very long episodic bullet " + ("y" * 120)],
            topics=["routine"],
            created_at=now - timedelta(days=1),
        )
    ]

    compiled = compiler.compile_core(records, summaries, now=now)
    assert len(compiled) <= 300
    assert "CRITICAL: Sulfa allergy" in compiled

    digest = compiler.compile_rolling_7d_digest(summaries, now=now)
    assert len(digest) <= 80


def test_build_system_instruction_combines_core_and_grounding_contract() -> None:
    compiler = CoreCompiler(CoreBudgetConfig())
    sys_prompt = compiler.build_system_instruction("[SAFETY & ALLERGIES]\n- Sulfa")
    assert "[SAFETY & ALLERGIES]" in sys_prompt
    assert GROUNDING_CONTRACT in sys_prompt
