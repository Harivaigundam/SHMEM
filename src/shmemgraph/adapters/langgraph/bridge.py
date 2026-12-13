"""Ring 3 LangGraph bridge wrapping ShmemGraphEngine workflows as async LangGraph nodes."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from shmemgraph.application.engine import ShmemGraphEngine
from shmemgraph.domain.models import OverrideOp

LangGraphNode = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def build_langgraph_memory_nodes(engine: ShmemGraphEngine) -> dict[str, LangGraphNode]:
    """Return async callables compatible with ``langgraph.graph.StateGraph.add_node``.

    Returned nodes:
    - ``"consolidate"``: executes Graph 4 post-session Sleep Consolidation.
    - ``"mutate"``: executes Graph 5 manual memory POST/PATCH/DELETE + live sync.
    - ``"forget_all"``: executes Graph 5 O(1) cryptographic erasure + purge.
    """

    async def consolidate_node(state: dict[str, Any]) -> dict[str, Any]:
        result = await engine.consolidate_session(
            uid=str(state["uid"]),
            session_id=str(state["session_id"]),
            transcript=str(state.get("transcript", "")),
            stm_records=list(state.get("stm_records", [])),
        )
        return {
            "state": result.state,
            "trace": result.trace,
            "ctx_version": result.state.ctx_version,
        }

    async def mutate_node(state: dict[str, Any]) -> dict[str, Any]:
        op_val = state["op"]
        op = op_val if isinstance(op_val, OverrideOp) else OverrideOp(str(op_val).upper())
        result = await engine.mutate_memory(
            uid=str(state["uid"]),
            op=op,
            record_id=state.get("record_id"),
            text=state.get("text"),
            topic=state.get("topic"),
            tags=state.get("tags"),
            exact_kv=state.get("exact_kv"),
            sensitivity=state.get("sensitivity"),
            durability=state.get("durability"),
            safety_critical=state.get("safety_critical"),
            pinned=state.get("pinned"),
        )
        return {
            "state": result.state,
            "trace": result.trace,
            "record": result.state.result_record,
        }

    async def forget_all_node(state: dict[str, Any]) -> dict[str, Any]:
        result = await engine.forget_all(str(state["uid"]))
        return {
            "state": result.state,
            "trace": result.trace,
        }

    return {
        "consolidate": consolidate_node,
        "mutate": mutate_node,
        "forget_all": forget_all_node,
    }
