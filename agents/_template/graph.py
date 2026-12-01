from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class TemplateState(TypedDict, total=False):
    prompt: str
    result: str


async def placeholder(state: TemplateState) -> dict[str, str]:
    raise NotImplementedError("Replace the placeholder graph node.")


def build_graph() -> StateGraph:
    graph = StateGraph(TemplateState)
    graph.add_node("placeholder", placeholder)
    graph.add_edge(START, "placeholder")
    graph.add_edge("placeholder", END)
    return graph
