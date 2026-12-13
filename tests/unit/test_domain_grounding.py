"""Unit tests for Ring 1 deterministic grounding formatters ([MEM] / [MEM_OVERRIDE])."""

from __future__ import annotations

from datetime import UTC, datetime

from shmemgraph.domain.grounding import (
    GROUNDING_CONTRACT,
    format_mem_block,
    format_mem_override_block,
)
from shmemgraph.domain.models import (
    MemoryRecord,
    MemorySource,
    MemoryTier,
    OverrideOp,
)


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _rec(
    record_id: str,
    text: str,
    *,
    tier: MemoryTier = MemoryTier.LTM_DEEP,
    source: MemorySource = MemorySource.USER_CONFIRMED,
    exact_kv: dict[str, str | int | float | bool | None] | None = None,
    valid_from: datetime | None = None,
) -> MemoryRecord:
    ts = valid_from or _utc(2026, 12, 13)
    return MemoryRecord(
        record_id=record_id,
        uid="u1",
        text=text,
        topic="health",
        tags=["health"],
        exact_kv=exact_kv or {},
        tier=tier,
        source=source,
        created_at=ts,
        updated_at=ts,
        valid_from=ts,
    )


def test_grounding_contract_contains_core_rules() -> None:
    assert "[MEM" in GROUNDING_CONTRACT
    assert "[MEM_OVERRIDE" in GROUNDING_CONTRACT
    assert "MISSING" in GROUNDING_CONTRACT


def test_format_mem_block_empty_returns_empty_string() -> None:
    assert format_mem_block(turn_id=1, domain="health", records=[]) == ""


def test_format_mem_block_formats_labels_exact_kv_and_missing_notes() -> None:
    records = [
        _rec(
            "r1",
            "Tablet shown = Bactrim DS",
            tier=MemoryTier.STM_LIVE,
            exact_kv={"drug": "Sulfamethoxazole"},
        ),
        _rec(
            "r2",
            "Mysore rash permanent avoidance",
            tier=MemoryTier.LTM_DEEP,
            valid_from=_utc(2018, 9, 10),
        ),
    ]
    block = format_mem_block(
        turn_id=9,
        domain="Health Care",
        records=records,
        missing_notes=["No food records logged for Dec 9, 11."],
        max_chars=400,
    )

    assert block.startswith("[MEM turn=9 domain=health_care]\n")
    assert block.endswith("\n[/MEM]")
    assert "- LIVE_STM (2026-12-13, drug=Sulfamethoxazole): Tablet shown = Bactrim DS" in block
    assert "- LTM_DEEP (2018-09-10): Mysore rash permanent avoidance" in block
    assert "- MISSING: No food records logged for Dec 9, 11." in block


def test_format_mem_block_covers_all_tier_and_manual_labels() -> None:
    records = [
        _rec("m1", "Manual edit", source=MemorySource.USER_MANUAL, tier=MemoryTier.LTM_CORE),
        _rec("m2", "Journal entry", tier=MemoryTier.STM_JOURNAL),
        _rec("m3", "Core fact", tier=MemoryTier.LTM_CORE),
        _rec("m4", "Archive prose", tier=MemoryTier.COLD_ARCHIVE),
    ]
    block = format_mem_block(turn_id=2, domain="health", records=records, max_chars=500)
    assert "- USER_MANUAL (" in block
    assert "- STM_14D (" in block
    assert "- LTM_CORE (" in block
    assert "- COLD_ARCHIVE (" in block


def test_format_mem_block_strictly_enforces_max_chars_and_closing_tag() -> None:
    records = [
        _rec("r1", "A" * 120, tier=MemoryTier.STM_LIVE),
        _rec("r2", "B" * 120, tier=MemoryTier.LTM_DEEP),
    ]
    block = format_mem_block(
        turn_id=5,
        domain="health",
        records=records,
        missing_notes=["No logs for Dec 9."],
        max_chars=120,
    )
    assert len(block) <= 120
    assert block.startswith("[MEM turn=5 domain=health]\n")
    assert block.endswith("\n[/MEM]")

    # Even with tiny max_chars where body cannot fit, returns empty rather than malformed XML/tag
    assert format_mem_block(turn_id=5, domain="health", records=records, max_chars=20) == ""

    # Exact fit on first line leaves remaining <= 0 for second line
    short_records = [
        _rec("s1", "Hi", tier=MemoryTier.STM_LIVE),
        _rec("s2", "Next", tier=MemoryTier.LTM_DEEP),
    ]
    first_only = format_mem_block(
        turn_id=5,
        domain="health",
        records=[short_records[0]],
        max_chars=500,
    )
    exact_block = format_mem_block(
        turn_id=5,
        domain="health",
        records=short_records,
        max_chars=len(first_only),
    )
    assert exact_block == first_only

    # Envelope + 2 chars (remaining < 4 on first long line) returns empty cleanly
    header_footer_len = len("[MEM turn=5 domain=health]\n\n[/MEM]")
    assert (
        format_mem_block(
            turn_id=5,
            domain="health",
            records=records,
            max_chars=header_footer_len + 2,
        )
        == ""
    )


def test_format_mem_override_block_for_patch_post_and_delete() -> None:
    patch_block = format_mem_override_block(
        op=OverrideOp.PATCH,
        record_id="mem_91a4",
        text="Active medication is now Metformin 250mg nightly",
        exact_kv={"drug": "Metformin", "dose_mg": 250},
    )
    assert patch_block == (
        "[MEM_OVERRIDE authority=user op=PATCH id=mem_91a4]\n"
        "Replace prior fact: Active medication is now Metformin 250mg nightly "
        "(drug=Metformin, dose_mg=250; edited by user just now).\n"
        "[/MEM_OVERRIDE]"
    )

    post_block = format_mem_override_block(
        op=OverrideOp.POST,
        record_id="mem_92b1",
        text="Allergic to Penicillin",
    )
    assert "op=POST id=mem_92b1" in post_block
    assert "Add authoritative fact: Allergic to Penicillin (added by user just now)." in post_block

    delete_block = format_mem_override_block(
        op=OverrideOp.DELETE,
        record_id="mem_91a4",
    )
    assert "op=DELETE id=mem_91a4" in delete_block
    assert "Disregard memory mem_91a4 (deleted by user just now)." in delete_block
