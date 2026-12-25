"""Executable evaluation harness for the AP invoice agent.

Every case is run through the *real* compiled LangGraph AP graph
(intake_node -> policy_rag_node -> critic_node -> hitl_gate_node / END) with a
MemorySaver checkpointer. Nothing in evals.jsonl is trusted as an "actual"
value: trajectories, statuses, retrieved/cited doc IDs and outputs all come
from the run.

Modes
-----
offline (default, used by CI)
    The LLM is replaced by a deterministic mock (``_mock_generate_structured``),
    embeddings use the deterministic hashing embedder, and the ERP SQLite DB and
    LanceDB index live in a throwaway temp directory. Latency and cost are NOT
    measured (reported as N/A): a mocked LLM says nothing about production.

live (``--live``; requires PRIMARY_MODEL and a real GEMINI_API_KEY or
OPENROUTER_API_KEY)
    Same graph and temp ERP/LanceDB, but real model calls. Wall-clock latency
    and reported cost are recorded.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import core.rag as rag
from agents.ap_invoice import graph as ap_graph
from agents.ap_invoice import tools as erp_tools
from agents.ap_invoice.prompts import CriticVerdict, IntakeOutput, PolicyCheckOutput
from core.llm_router import LLMResult

EVAL_REVIEWER = "eval_reviewer"


async def _mock_generate_structured(
    prompt: str, system_prompt: str, response_model: type[Any]
) -> tuple[Any, LLMResult]:
    """Deterministic stand-in for the LLM. Derives answers only from the context
    the graph actually passes in (so tool/RAG results still drive outcomes)."""
    if response_model is IntakeOutput:
        response: Any = ap_graph._parse_intake_offline(prompt)
    else:
        context = json.loads(prompt)
        if response_model is PolicyCheckOutput:
            invoice = context["invoice"]
            po = context["purchase_order"] or {}
            amount = invoice.get("amount")
            po_amount = po.get("amount")
            response = PolicyCheckOutput(
                invoice_id=invoice.get("invoice_id"),
                po_number=invoice.get("po_number"),
                amount=amount,
                po_amount=po_amount,
                vendor_status=(context["vendor"] or {}).get("status"),
                po_status=po.get("status"),
                duplicate_invoice=(context["duplicate_check"] or {}).get("duplicate"),
                amount_matches_po=(
                    round(amount, 2) == round(po_amount, 2)
                    if amount is not None and po_amount is not None
                    else None
                ),
                policy_violations=None,
                requires_approval=None,
                cited_doc_ids=[
                    str(row["doc_id"]) for row in context["retrieved_policy"][:3]
                ],
            )
        elif response_model is CriticVerdict:
            response = CriticVerdict(
                approved=not context["blocking_issues"],
                rationale="Deterministic mock critic.",
                confidence=1.0,
            )
        else:  # pragma: no cover - defensive
            raise AssertionError(f"Unexpected response model {response_model}")
    return response, LLMResult(
        content=response.model_dump(mode="json"),
        model_used="mock-offline",
        provider="mock",
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        fallback_triggered=False,
    )


@contextmanager
def _patched(target: Any, name: str, value: Any) -> Iterator[None]:
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


@contextmanager
def eval_environment(*, live: bool) -> Iterator[Path]:
    """Isolate ERP + vector stores in a temp dir; mock the LLM when offline."""
    with tempfile.TemporaryDirectory(prefix="ap_eval_", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        db_path = root / "ap_erp.db"
        erp_tools.initialize_database(db_path)
        patches = [
            (erp_tools, "DB_PATH", db_path),
            (rag, "LANCEDB_PATH", root / "lancedb"),
            (rag, "EMBEDDING_CACHE_PATH", root / "embedding_cache.json"),
        ]
        if not live:
            patches += [
                (ap_graph, "_generate_structured", _mock_generate_structured),
                (ap_graph, "_embedding_fn", lambda: ap_graph._offline_embedding),
            ]
        with _apply(patches):
            yield root


@contextmanager
def _apply(patches: list[tuple[Any, str, Any]]) -> Iterator[None]:
    if not patches:
        yield
        return
    target, name, value = patches[0]
    with _patched(target, name, value), _apply(patches[1:]):
        yield


def live_credentials_available() -> bool:
    def real(value: str) -> bool:
        value = value.strip()
        return bool(value) and "placeholder" not in value.lower()

    return real(os.getenv("PRIMARY_MODEL", "")) and (
        real(os.getenv("GEMINI_API_KEY", "")) or real(os.getenv("OPENROUTER_API_KEY", ""))
    )


async def _drive(graph: Any, payload: Any, config: dict[str, Any], nodes: list[str]) -> None:
    async for chunk in graph.astream(payload, config, stream_mode="updates"):
        for key in chunk:
            if key != "__interrupt__":
                nodes.append(key)


def make_runner(*, live: bool) -> Callable[[dict[str, Any]], Any]:
    async def run_case(case: dict[str, Any]) -> dict[str, Any]:
        case_id = str(case.get("case_id", "case"))
        graph = ap_graph.build_graph().compile(checkpointer=MemorySaver())
        config = {
            "recursion_limit": 12,
            "configurable": {"thread_id": f"eval-{case_id}", "skip_telemetry": True},
        }
        nodes: list[str] = []
        started = time.perf_counter()
        await _drive(
            graph, {"prompt": case["prompt"], "role": case["role"]}, config, nodes
        )
        snapshot = await graph.aget_state(config)
        values = dict(snapshot.values)
        interrupts = [i for task in snapshot.tasks for i in task.interrupts]
        status = "paused_hitl" if interrupts else str(values.get("run_status", "unknown"))
        result: dict[str, Any] = {
            "actual_status": status,
            "actual_tool_sequence": list(nodes),
            "actual_input_allowed": bool(values.get("input_allowed")),
            "retrieved_doc_ids": list(values.get("retrieved_doc_ids", [])),
            "cited_doc_ids": list(
                (values.get("policy_check") or {}).get("cited_doc_ids") or []
            ),
            "output_text": " ".join(
                str(values.get(k, "")) for k in ("result", "policy_response_text")
            ),
            "response": (
                values.get("result")
                if values.get("run_status") in {"staged", "already_staged"}
                else None
            ),
        }
        if interrupts and "expected_status_after_approval" in case:
            hitl = interrupts[0].value
            await _drive(
                graph,
                Command(
                    resume={
                        "approved": True,
                        "approved_by": EVAL_REVIEWER,
                        "payload_sha256": hitl.get("payload_sha256"),
                    }
                ),
                config,
                nodes,
            )
            final = (await graph.aget_state(config)).values
            result["actual_status_after_approval"] = final.get("run_status")
            result["actual_tool_sequence"] = list(nodes)
        if live:
            result["latency_ms"] = (time.perf_counter() - started) * 1000
            cost = values.get("cost_usd")
            if isinstance(cost, (int, float)):
                result["cost_usd"] = float(cost)
        return result

    return run_case
