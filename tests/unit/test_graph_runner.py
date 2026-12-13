"""Unit tests for Ring 2 lightweight async StateGraph runner & per-node timing traces."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest

from shmemgraph.application.graph import END, StateGraph


@dataclass
class _CounterState:
    value: int = 0
    path: list[str] = field(default_factory=list)
    take_fast: bool = True


async def test_state_graph_linear_and_conditional_branching_with_node_traces() -> None:
    graph: StateGraph[_CounterState] = StateGraph("demo_flow")

    async def start(s: _CounterState) -> _CounterState:
        s.path.append("start")
        s.value += 1
        return s

    async def fast_branch(s: _CounterState) -> _CounterState:
        s.path.append("fast")
        s.value += 10
        return s

    async def slow_branch(s: _CounterState) -> _CounterState:
        s.path.append("slow")
        s.value += 100
        return s

    async def finish(s: _CounterState) -> _CounterState:
        s.path.append("finish")
        return s

    graph.add_node("start", start)
    graph.add_node("fast", fast_branch)
    graph.add_node("slow", slow_branch)
    graph.add_node("finish", finish)
    graph.set_entry_point("start")
    graph.add_conditional_edges(
        "start",
        lambda s: "fast" if s.take_fast else "slow",
        {"fast": "fast", "slow": "slow"},
    )
    graph.add_edge("fast", "finish")
    graph.add_edge("slow", "finish")
    graph.add_edge("finish", END)

    compiled = graph.compile()

    fast_run = await compiled.ainvoke(_CounterState(take_fast=True))
    assert fast_run.state.path == ["start", "fast", "finish"]
    assert fast_run.state.value == 11
    assert fast_run.trace.timed_out is False
    assert fast_run.trace.graph_name == "demo_flow"
    assert [n.name for n in fast_run.trace.nodes] == ["start", "fast", "finish"]
    assert all(n.duration_ms >= 0.0 for n in fast_run.trace.nodes)
    assert fast_run.trace.total_ms >= 0.0

    slow_run = await compiled.ainvoke(_CounterState(take_fast=False))
    assert slow_run.state.path == ["start", "slow", "finish"]
    assert slow_run.state.value == 101


async def test_state_graph_enforces_hard_deadline_without_hanging() -> None:
    graph: StateGraph[_CounterState] = StateGraph("deadline_flow")

    async def step1(s: _CounterState) -> _CounterState:
        s.path.append("step1")
        return s

    async def sleepy(s: _CounterState) -> _CounterState:
        await asyncio.sleep(0.25)
        s.path.append("sleepy")
        return s

    graph.add_node("step1", step1)
    graph.add_node("sleepy", sleepy)
    graph.set_entry_point("step1")
    graph.add_edge("step1", "sleepy")
    graph.add_edge("sleepy", END)

    compiled = graph.compile()
    res = await compiled.ainvoke(_CounterState(), deadline_ms=30)

    assert res.trace.timed_out is True
    assert res.trace.dropped_at_node == "sleepy"
    assert res.state.path == ["step1"]


async def test_state_graph_guards_against_cycles_and_invalid_definitions() -> None:
    graph: StateGraph[_CounterState] = StateGraph("cycle_flow")

    async def looper(s: _CounterState) -> _CounterState:
        s.value += 1
        return s

    graph.add_node("a", looper)
    graph.add_node("b", looper)
    graph.set_entry_point("a")
    graph.add_edge("a", "b")
    graph.add_edge("b", "a")

    compiled = graph.compile()
    with pytest.raises(RuntimeError, match="max_steps"):
        await compiled.ainvoke(_CounterState(), max_steps=6)

    empty: StateGraph[_CounterState] = StateGraph("empty")
    with pytest.raises(ValueError, match="entry point"):
        empty.compile()
