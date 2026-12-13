"""Ring 2 CoreCompiler: bounded 4-block LTM Core (<= 2400 chars) + 150-char 7d digest."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from shmemgraph.application.config import CoreBudgetConfig
from shmemgraph.domain.grounding import GROUNDING_CONTRACT
from shmemgraph.domain.models import (
    EpisodicSummary,
    MemoryRecord,
    MemorySource,
    MemoryTier,
)


def _format_core_item(record: MemoryRecord) -> str:
    if record.exact_kv:
        kv = ", ".join(f"{k}={v}" for k, v in record.exact_kv.items())
        return f"- {record.text} [{kv}]"
    return f"- {record.text}"


class CoreCompiler:
    """Compiles active LTM_CORE records and 7-day summaries into a deterministic prompt block."""

    def __init__(self, budget: CoreBudgetConfig) -> None:
        self._budget = budget

    def compile_rolling_7d_digest(
        self,
        summaries: Sequence[EpisodicSummary],
        *,
        now: datetime | None = None,
    ) -> str:
        """Build a bounded (<= 150 chars default) rolling 7-day digest from recent summaries."""
        ref_time = now.astimezone(UTC) if now is not None else datetime.now(tz=UTC)
        cutoff = ref_time - timedelta(days=7)
        recent = sorted(
            (s for s in summaries if s.created_at >= cutoff),
            key=lambda s: s.created_at,
            reverse=True,
        )
        bullets: list[str] = []
        for summary in recent:
            for bullet in summary.bullets:
                cleaned = " ".join(bullet.split())
                if cleaned:
                    bullets.append(cleaned)

        if not bullets:
            return ""

        joined = "; ".join(bullets)
        limit = self._budget.rolling_7d_digest_max_chars
        if len(joined) <= limit:
            return joined
        if limit <= 3:
            return joined[:limit]
        return f"{joined[: limit - 3].rstrip()}..."

    def compile_core(
        self,
        records: Sequence[MemoryRecord],
        summaries: Sequence[EpisodicSummary] = (),
        *,
        now: datetime | None = None,
    ) -> str:
        """Compile bounded 4-block LTM Core strictly within ``CoreBudgetConfig.max_chars``."""
        ref_time = now.astimezone(UTC) if now is not None else datetime.now(tz=UTC)
        core_active = [
            r for r in records if r.tier == MemoryTier.LTM_CORE and r.is_active(at=ref_time)
        ]
        # Deterministic priority order within each block.
        core_active.sort(
            key=lambda r: (
                0 if r.source == MemorySource.USER_MANUAL else 1,
                -r.salience,
                -r.valid_from.timestamp(),
                r.record_id,
            )
        )

        safety_lines: list[str] = []
        meds_pinned_lines: list[str] = []
        profile_lines: list[str] = []

        for rec in core_active:
            line = _format_core_item(rec)
            if rec.policy.safety_critical:
                safety_lines.append(line)
            elif (
                rec.pinned
                or rec.source == MemorySource.USER_MANUAL
                or rec.topic == "medication"
                or "medication" in rec.tags
            ):
                meds_pinned_lines.append(line)
            else:
                profile_lines.append(line)

        digest = self.compile_rolling_7d_digest(summaries, now=ref_time)

        sections: list[tuple[str, list[str]]] = [
            ("[SAFETY & ALLERGIES]", safety_lines),
            ("[ACTIVE MEDS & PINNED]", meds_pinned_lines),
            ("[PROFILE & PREFERENCES]", profile_lines),
            ("[ROLLING 7D DIGEST]", [digest] if digest else []),
        ]

        budget = self._budget.max_chars
        rendered_sections: list[str] = []
        used = 0

        for header, lines in sections:
            if not lines:
                continue
            section_sep = 2 if rendered_sections else 0
            header_cost = section_sep + len(header)
            if used + header_cost + 2 > budget:
                break

            accepted_lines: list[str] = []
            section_used = header_cost
            for line in lines:
                line_cost = 1 + len(line)
                remaining = budget - (used + section_used) - 1
                if remaining <= 0:
                    break
                if len(line) <= remaining:
                    accepted_lines.append(line)
                    section_used += line_cost
                else:
                    if remaining >= 4:
                        accepted_lines.append(f"{line[: remaining - 3].rstrip()}...")
                        section_used += 1 + len(accepted_lines[-1])
                    break

            if accepted_lines:
                rendered_sections.append(f"{header}\n" + "\n".join(accepted_lines))
                used += section_used

        return "\n\n".join(rendered_sections)

    def build_system_instruction(self, core_text: str) -> str:
        """Combine compiled LTM Core with the immutable grounding contract for session connect."""
        if not core_text:
            return GROUNDING_CONTRACT
        return f"{core_text}\n\n{GROUNDING_CONTRACT}"
