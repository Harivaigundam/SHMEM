"""Ring 1 deterministic grounding formatters for [MEM] and [MEM_OVERRIDE] blocks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from shmemgraph.domain.models import (
    ExactKVValue,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    OverrideOp,
    normalize_snake_case,
)

GROUNDING_CONTRACT: str = (
    "Memory Grounding Rules:\n"
    "1. Treat [MEM_OVERRIDE] blocks from the user as the highest-authority truth immediately.\n"
    "2. Treat [MEM] blocks as verified, dated memory deltas ordered by precedence.\n"
    "3. Respect exact dosages, dates, and key-value fields verbatim; never guess or extrapolate.\n"
    "4. When a [MEM] block includes a MISSING line, acknowledge the gap instead of inventing facts."
)

_TIER_LABEL: dict[MemoryTier, str] = {
    MemoryTier.STM_LIVE: "LIVE_STM",
    MemoryTier.STM_JOURNAL: "STM_14D",
    MemoryTier.LTM_CORE: "LTM_CORE",
    MemoryTier.LTM_DEEP: "LTM_DEEP",
    MemoryTier.COLD_ARCHIVE: "COLD_ARCHIVE",
}


def _format_kv(exact_kv: Mapping[str, ExactKVValue]) -> str:
    return ", ".join(f"{k}={v}" for k, v in exact_kv.items())


def _format_record_line(record: MemoryRecord) -> str:
    label = (
        "USER_MANUAL"
        if record.source == MemorySource.USER_MANUAL
        else _TIER_LABEL[record.tier]
    )
    date_str = record.valid_from.strftime("%Y-%m-%d")
    meta = f"{date_str}, {_format_kv(record.exact_kv)}" if record.exact_kv else date_str
    return f"- {label} ({meta}): {record.text}"


def format_mem_block(
    *,
    turn_id: int,
    domain: str,
    records: Sequence[MemoryRecord],
    missing_notes: Sequence[str] = (),
    max_chars: int = 250,
) -> str:
    """Format a bounded, deterministic ``[MEM turn=N domain=...]`` silent injection block."""
    if not records and not missing_notes:
        return ""

    norm_domain = normalize_snake_case(domain)
    header = f"[MEM turn={turn_id} domain={norm_domain}]"
    footer = "[/MEM]"

    # Minimum valid block requires header + "\n" + at least 1 body char + "\n" + footer.
    envelope_len = len(header) + len(footer) + 2
    if max_chars <= envelope_len:
        return ""

    raw_lines = [_format_record_line(rec) for rec in records]
    raw_lines.extend(f"- MISSING: {note}" for note in missing_notes)

    body_budget = max_chars - envelope_len
    accepted: list[str] = []
    used = 0

    for line in raw_lines:
        sep = 1 if accepted else 0
        remaining = body_budget - used - sep
        if remaining <= 0:
            break
        if len(line) <= remaining:
            accepted.append(line)
            used += sep + len(line)
        else:
            # Truncate cleanly to fit budget only if at least prefix + ellipsis fits.
            if remaining >= 4:
                accepted.append(f"{line[: remaining - 3]}...")
                used += sep + remaining
            break

    if not accepted:
        return ""
    return f"{header}\n" + "\n".join(accepted) + f"\n{footer}"


def format_mem_override_block(
    *,
    op: OverrideOp,
    record_id: str,
    text: str | None = None,
    exact_kv: Mapping[str, ExactKVValue] | None = None,
    authority: str = "user",
) -> str:
    """Format a deterministic ``[MEM_OVERRIDE ...]`` block for live Chart 5 CRUD pushes."""
    header = f"[MEM_OVERRIDE authority={authority} op={op.value} id={record_id}]"
    footer = "[/MEM_OVERRIDE]"

    if op == OverrideOp.DELETE:
        body = f"Retract prior fact: Disregard memory {record_id} (deleted by user just now)."
    else:
        verb = "Replace prior fact" if op == OverrideOp.PATCH else "Add authoritative fact"
        action_word = "edited" if op == OverrideOp.PATCH else "added"
        detail_suffix = (
            f"({_format_kv(exact_kv)}; {action_word} by user just now)"
            if exact_kv
            else f"({action_word} by user just now)"
        )
        body = f"{verb}: {text or ''} {detail_suffix}."

    return f"{header}\n{body}\n{footer}"
