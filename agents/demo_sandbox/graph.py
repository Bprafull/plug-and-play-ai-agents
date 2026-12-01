from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt


class DemoState(TypedDict, total=False):
    prompt: str
    role: str
    guardrail: str
    intake: str
    policy: str
    approved: bool
    rejection_reason: str | None
    result: str


async def _simulated_delay(config: RunnableConfig) -> None:
    configurable = config["configurable"]
    thread_id = configurable["thread_id"]
    stop_flags = configurable["stop_flags"]
    for _ in range(12):
        await asyncio.sleep(0.1)
        if stop_flags[thread_id]:
            raise asyncio.CancelledError


async def input_guardrail(
    state: DemoState, config: RunnableConfig
) -> dict[str, str]:
    await _simulated_delay(config)
    return {"guardrail": "passed", "result": "Synthetic input passed guardrail."}


async def intake(state: DemoState, config: RunnableConfig) -> dict[str, str]:
    await _simulated_delay(config)
    return {"intake": f"Received synthetic request: {state['prompt']}"}


async def policy_lookup(
    state: DemoState, config: RunnableConfig
) -> dict[str, str]:
    await _simulated_delay(config)
    return {"policy": "Synthetic policy matched; human review required."}


async def hitl_gate(
    state: DemoState, config: RunnableConfig
) -> dict[str, Any]:
    await _simulated_delay(config)
    decision = interrupt(
        {
            "message": "Approve or reject this synthetic policy decision.",
            "policy": state.get("policy", ""),
        }
    )
    return {
        "approved": bool(decision.get("approved", False)),
        "rejection_reason": decision.get("rejection_reason"),
        "result": "Approved by reviewer"
        if decision.get("approved")
        else "Rejected by reviewer",
    }


def build_graph() -> StateGraph:
    graph = StateGraph(DemoState)
    graph.add_node("input_guardrail", input_guardrail)
    graph.add_node("intake", intake)
    graph.add_node("policy_lookup", policy_lookup)
    graph.add_node("hitl_gate", hitl_gate)
    graph.add_edge(START, "input_guardrail")
    graph.add_edge("input_guardrail", "intake")
    graph.add_edge("intake", "policy_lookup")
    graph.add_edge("policy_lookup", "hitl_gate")
    graph.add_edge("hitl_gate", END)
    return graph
