"""Ring 2 lightweight async StateGraph runner with per-node wall-clock timing traces."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Final

END: Final[str] = "__END__"

type NodeFn[T] = Callable[[T], Awaitable[T]]
type RouterFn[T] = Callable[[T], str]


@dataclass(frozen=True, slots=True)
class NodeTrace:
    """Measured wall-clock execution record for a single graph node."""

    name: str
    duration_ms: float
    next_node: str | None


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    """Complete per-run execution trace emitted by every CompiledGraph run."""

    graph_name: str
    nodes: tuple[NodeTrace, ...]
    total_ms: float
    timed_out: bool = False
    dropped_at_node: str | None = None


@dataclass(frozen=True, slots=True)
class GraphExecution[StateT]:
    """Typed final state paired with its per-node ExecutionTrace."""

    state: StateT
    trace: ExecutionTrace


class CompiledGraph[StateT]:
    """Immutable compiled async state graph with hard deadline and cycle guards."""

    def __init__(
        self,
        *,
        name: str,
        entry_point: str,
        nodes: Mapping[str, NodeFn[StateT]],
        edges: Mapping[str, str],
        conditional_edges: Mapping[str, tuple[RouterFn[StateT], Mapping[str, str]]],
    ) -> None:
        self._name = name
        self._entry_point = entry_point
        self._nodes = dict(nodes)
        self._edges = dict(edges)
        self._conditional_edges = {
            k: (router, dict(mapping)) for k, (router, mapping) in conditional_edges.items()
        }

    @property
    def name(self) -> str:
        return self._name

    async def ainvoke(
        self,
        initial_state: StateT,
        *,
        deadline_ms: int | None = None,
        max_steps: int = 32,
    ) -> GraphExecution[StateT]:
        """Execute graph asynchronously, recording wall-clock ms per node."""
        state = initial_state
        current: str | None = self._entry_point
        traces: list[NodeTrace] = []
        run_start = time.perf_counter()
        deadline_at = (run_start + deadline_ms / 1000.0) if deadline_ms is not None else None
        steps = 0

        while current is not None and current != END:
            steps += 1
            if steps > max_steps:
                raise RuntimeError(
                    f"Graph '{self._name}' exceeded max_steps={max_steps} at node '{current}'."
                )

            node_fn = self._nodes[current]
            node_start = time.perf_counter()

            if deadline_at is not None:
                remaining_s = deadline_at - node_start
                if remaining_s <= 0.0:
                    total_ms = (time.perf_counter() - run_start) * 1000.0
                    return GraphExecution(
                        state=state,
                        trace=ExecutionTrace(
                            graph_name=self._name,
                            nodes=tuple(traces),
                            total_ms=total_ms,
                            timed_out=True,
                            dropped_at_node=current,
                        ),
                    )
                try:
                    state = await asyncio.wait_for(node_fn(state), timeout=remaining_s)
                except TimeoutError:
                    total_ms = (time.perf_counter() - run_start) * 1000.0
                    return GraphExecution(
                        state=state,
                        trace=ExecutionTrace(
                            graph_name=self._name,
                            nodes=tuple(traces),
                            total_ms=total_ms,
                            timed_out=True,
                            dropped_at_node=current,
                        ),
                    )
            else:
                state = await node_fn(state)

            node_ms = (time.perf_counter() - node_start) * 1000.0
            next_node = self._resolve_next(current, state)
            traces.append(NodeTrace(name=current, duration_ms=node_ms, next_node=next_node))
            current = next_node

        total_ms = (time.perf_counter() - run_start) * 1000.0
        return GraphExecution(
            state=state,
            trace=ExecutionTrace(
                graph_name=self._name,
                nodes=tuple(traces),
                total_ms=total_ms,
                timed_out=False,
                dropped_at_node=None,
            ),
        )

    def _resolve_next(self, node_name: str, state: StateT) -> str | None:
        if node_name in self._conditional_edges:
            router, mapping = self._conditional_edges[node_name]
            branch_key = router(state)
            if branch_key not in mapping:
                raise KeyError(
                    f"Graph '{self._name}' router at '{node_name}' returned unknown "
                    f"branch '{branch_key}'."
                )
            return mapping[branch_key]
        return self._edges.get(node_name, END)


class StateGraph[StateT]:
    """Declarative LangGraph-style state graph builder (zero external dependencies)."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._entry_point: str | None = None
        self._nodes: dict[str, NodeFn[StateT]] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, tuple[RouterFn[StateT], dict[str, str]]] = {}

    def add_node(self, name: str, fn: NodeFn[StateT]) -> StateGraph[StateT]:
        if name == END:
            raise ValueError(f"Node name '{END}' is reserved.")
        if name in self._nodes:
            raise ValueError(f"Duplicate node '{name}' in graph '{self._name}'.")
        self._nodes[name] = fn
        return self

    def set_entry_point(self, name: str) -> StateGraph[StateT]:
        self._entry_point = name
        return self

    def add_edge(self, source: str, target: str) -> StateGraph[StateT]:
        self._edges[source] = target
        return self

    def add_conditional_edges(
        self,
        source: str,
        router: RouterFn[StateT],
        mapping: Mapping[str, str],
    ) -> StateGraph[StateT]:
        self._conditional_edges[source] = (router, dict(mapping))
        return self

    def compile(self) -> CompiledGraph[StateT]:
        if self._entry_point is None or self._entry_point not in self._nodes:
            raise ValueError(f"Graph '{self._name}' must define a valid entry point.")
        for src, dst in self._edges.items():
            if src not in self._nodes:
                raise ValueError(f"Unknown edge source '{src}' in graph '{self._name}'.")
            if dst != END and dst not in self._nodes:
                raise ValueError(f"Unknown edge target '{dst}' in graph '{self._name}'.")
        for src, (_, mapping) in self._conditional_edges.items():
            if src not in self._nodes:
                raise ValueError(
                    f"Unknown conditional edge source '{src}' in graph '{self._name}'."
                )
            for dst in mapping.values():
                if dst != END and dst not in self._nodes:
                    raise ValueError(
                        f"Unknown conditional target '{dst}' in graph '{self._name}'."
                    )
        return CompiledGraph(
            name=self._name,
            entry_point=self._entry_point,
            nodes=self._nodes,
            edges=self._edges,
            conditional_edges=self._conditional_edges,
        )
