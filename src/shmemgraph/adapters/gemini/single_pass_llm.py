"""Ring 3 Gemini SinglePassMemoryLLM adapter (google-genai SDK)."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from shmemgraph.application.ports import ConsolidationResult
from shmemgraph.domain.models import (
    Durability,
    ExactKVValue,
    MemoryOp,
    MemoryOpType,
    MemoryRecord,
    MemorySource,
    MemoryTier,
    PolicyTraits,
    Sensitivity,
)

_CAPTURE_SYSTEM_PROMPT = (
    "You are SHmemgraph's fast single-pass memory extractor. Given the user's utterance, "
    "assistant response, active user tags, and optional visual frame, output strict JSON: "
    '{"records": [{"text": "...", "topic": "snake_case", "tags": ["snake_case"], '
    '"exact_kv": {}, "tier": "stm_live|ltm_deep|ltm_core", "sensitivity": "normal|high", '
    '"durability": "ephemeral|evolving|permanent", "safety_critical": false, "confidence": 0.9}]}. '
    'If nothing durable should be stored, return {"records": []}.'
)

_CONSOLIDATION_SYSTEM_PROMPT = (
    "You are SHmemgraph's post-session sleep consolidator. Given the session transcript, "
    "STM records, and candidate active LTM memories, output strict JSON: "
    '{"ops": [{"op": "ADD|UPDATE|INVALIDATE|NOOP", "target_record_id": null, '
    '"record": {"text": "...", "topic": "...", "tags": [...], "exact_kv": {}, '
    '"sensitivity": "normal|high", "durability": "permanent|evolving|ephemeral", '
    '"safety_critical": false, "confidence": 0.9}, "reason": "..."}], '
    '"summary_bullets": ["<=3 concise bullets"], "topics": ["snake_case"]}. '
    "Never overwrite user_manual records."
)


def _create_default_genai_client(api_key: str | None = None) -> Any:
    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover - when [gemini] extra absent
        raise ImportError(
            "GeminiSinglePassLLM requires google-genai. "
            "Install with: pip install 'shmemgraph[gemini]'"
        ) from exc
    return genai.Client(api_key=api_key)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _build_record_from_dict(
    uid: str,
    item: dict[str, Any],
    *,
    default_tier: MemoryTier = MemoryTier.STM_LIVE,
) -> MemoryRecord | None:
    text = str(item.get("text") or "").strip()
    topic = str(item.get("topic") or "").strip()
    if not text or not topic:
        return None

    raw_tags = item.get("tags")
    tags = (
        [str(t) for t in raw_tags if str(t).strip()]
        if isinstance(raw_tags, list) and raw_tags
        else [topic]
    )

    raw_kv = item.get("exact_kv")
    exact_kv: dict[str, ExactKVValue] = {}
    if isinstance(raw_kv, dict):
        for k, v in raw_kv.items():
            if v is None or isinstance(v, (str, int, float, bool)):
                exact_kv[str(k)] = v

    tier_raw = str(item.get("tier") or default_tier.value).lower()
    try:
        tier = MemoryTier(tier_raw)
    except ValueError:
        tier = default_tier

    sens_raw = str(item.get("sensitivity") or "normal").lower()
    try:
        sensitivity = Sensitivity(sens_raw)
    except ValueError:
        sensitivity = Sensitivity.NORMAL

    dur_raw = str(item.get("durability") or "evolving").lower()
    try:
        durability = Durability(dur_raw)
    except ValueError:
        durability = Durability.EVOLVING

    src_raw = str(item.get("source") or "inferred").lower()
    try:
        source = MemorySource(src_raw)
    except ValueError:
        source = MemorySource.INFERRED

    policy_raw = item.get("policy")
    if isinstance(policy_raw, dict):
        policy = PolicyTraits.model_validate(policy_raw)
    else:
        policy = PolicyTraits(
            sensitivity=sensitivity,
            durability=durability,
            safety_critical=bool(item.get("safety_critical", False)),
            needs_review=bool(item.get("needs_review", False)),
        )

    confidence = max(0.0, min(1.0, float(item.get("confidence", 0.85))))
    now = datetime.now(tz=UTC)
    return MemoryRecord(
        record_id=str(item.get("record_id") or f"rec-{uuid.uuid4().hex[:12]}"),
        uid=uid,
        text=text,
        topic=topic,
        tags=tags,
        exact_kv=exact_kv,
        tier=tier,
        policy=policy,
        source=source,
        confidence=confidence,
        created_at=now,
        updated_at=now,
        valid_from=now,
    )


class GeminiSinglePassLLM:
    """Single-pass Gemini Flash-Lite adapter for Graph 3 Capture & Graph 4 Consolidation."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash-lite",
        temperature: float = 0.1,
    ) -> None:
        self._client = client if client is not None else _create_default_genai_client(api_key)
        self._model = model
        self._temperature = temperature

    async def _generate_json(self, contents: Any) -> dict[str, Any]:
        config = {
            "response_mime_type": "application/json",
            "temperature": self._temperature,
        }
        response = await asyncio.to_thread(
            self._client.models.generate_content,
            model=self._model,
            contents=contents,
            config=config,
        )
        raw_text = getattr(response, "text", None) or "{}"
        cleaned = _strip_json_fences(str(raw_text))
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    async def extract_stm(
        self,
        *,
        uid: str,
        user_text: str,
        assistant_text: str,
        active_tags: Sequence[str],
        keyframe_jpeg: bytes | None = None,
    ) -> list[MemoryRecord]:
        """Extract structured STM MemoryRecords (optional 1-frame deictic JPEG fallback)."""
        prompt = (
            f"{_CAPTURE_SYSTEM_PROMPT}\n"
            f"Active Tags: {json.dumps(list(active_tags))}\n"
            f"User: {user_text}\n"
            f"Assistant: {assistant_text}"
        )
        contents: list[Any] = [prompt]
        if keyframe_jpeg is not None:
            contents.append({"mime_type": "image/jpeg", "data": keyframe_jpeg})

        payload = await self._generate_json(contents)
        raw_records = payload.get("records", [])
        if not isinstance(raw_records, list):
            return []

        results: list[MemoryRecord] = []
        for item in raw_records:
            if not isinstance(item, dict):
                continue
            rec = _build_record_from_dict(uid, item, default_tier=MemoryTier.STM_LIVE)
            if rec is not None:
                results.append(rec)
        return results

    async def consolidate_session(
        self,
        *,
        uid: str,
        session_id: str,
        transcript: str,
        stm_records: Sequence[MemoryRecord],
        candidate_ltm: Sequence[MemoryRecord],
        active_tags: Sequence[str],
    ) -> ConsolidationResult:
        """Run a single-pass consolidation diff (ADD/UPDATE/INVALIDATE/NOOP + episodic summary)."""
        stm_summary = [
            {"record_id": r.record_id, "topic": r.topic, "text": r.text, "exact_kv": r.exact_kv}
            for r in stm_records
        ]
        ltm_summary = [
            {
                "record_id": r.record_id,
                "topic": r.topic,
                "text": r.text,
                "tier": r.tier.value,
                "source": r.source.value,
            }
            for r in candidate_ltm
        ]
        prompt = (
            f"{_CONSOLIDATION_SYSTEM_PROMPT}\n"
            f"Session: {session_id}\n"
            f"Active Tags: {json.dumps(list(active_tags))}\n"
            f"STM Records: {json.dumps(stm_summary)}\n"
            f"Candidate LTM: {json.dumps(ltm_summary)}\n"
            f"Transcript:\n{transcript}"
        )
        payload = await self._generate_json([prompt])

        ops: list[MemoryOp] = []
        raw_ops = payload.get("ops", [])
        if isinstance(raw_ops, list):
            for item in raw_ops:
                if not isinstance(item, dict):
                    continue
                op_str = str(item.get("op") or "NOOP").upper()
                try:
                    op_type = MemoryOpType(op_str)
                except ValueError:
                    continue
                target_id = item.get("target_record_id")
                rec_data = item.get("record")
                rec = (
                    _build_record_from_dict(uid, rec_data, default_tier=MemoryTier.LTM_DEEP)
                    if isinstance(rec_data, dict)
                    else None
                )
                try:
                    ops.append(
                        MemoryOp(
                            op=op_type,
                            target_record_id=str(target_id) if target_id else None,
                            record=rec,
                            reason=str(item.get("reason") or ""),
                        )
                    )
                except ValueError:
                    continue

        raw_bullets = payload.get("summary_bullets", [])
        summary_bullets = (
            [str(b).strip() for b in raw_bullets if str(b).strip()]
            if isinstance(raw_bullets, list)
            else []
        )
        raw_topics = payload.get("topics", [])
        topics = (
            [str(t).strip() for t in raw_topics if str(t).strip()]
            if isinstance(raw_topics, list)
            else []
        )
        return ConsolidationResult(
            ops=ops,
            summary_bullets=summary_bullets,
            topics=topics,
        )
