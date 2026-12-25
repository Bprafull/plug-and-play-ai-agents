from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agents.ap_invoice import graph as ap_graph
from agents.ap_invoice import tools as ap_tools
from agents.ap_invoice.prompts import (
    CriticVerdict,
    IntakeOutput,
    PolicyCheckOutput,
)
from core.llm_router import LLMResult, LLMRouter
from core.registry import discover_agents
from core import rag
from core.eval_runner import run_eval_suite

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = ROOT / "agents" / "ap_invoice" / "knowledge"


def _deterministic_embedding(text: str) -> list[float]:
    vector = [0.0] * rag.EMBEDDING_DIMENSIONS
    for token in re.findall(r"[a-z0-9]+", text.casefold()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % len(vector)
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    return vector


def _isolate_rag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    database_path = tmp_path / "lancedb"
    monkeypatch.setattr(rag, "LANCEDB_PATH", database_path)
    monkeypatch.setattr(rag, "EMBEDDING_CACHE_PATH", tmp_path / "embedding_cache.json")
    return database_path


def test_ap_invoice_and_demo_sandbox_are_discovered() -> None:
    packs = discover_agents(Path("agents"))
    assert "ap_invoice" in packs
    assert "demo_sandbox" in packs


def test_duplicate_is_flagged_and_payout_idempotency_uses_sqlite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database_path = tmp_path / "ap_erp.db"
    monkeypatch.setattr(ap_tools, "DB_PATH", database_path)
    ap_tools.initialize_database()

    duplicate = ap_tools.check_duplicate_invoice("INV-9001")
    assert duplicate["duplicate"] is True
    assert duplicate["status"] == "PAID"

    first = ap_tools.stage_payout(
        "INV-9901", "CloudScale Systems", 18500.0, "offline-test:stage"
    )
    second = ap_tools.stage_payout(
        "INV-9901", "CloudScale Systems", 18500.0, "offline-test:stage"
    )
    assert first["status"] == "staged"
    assert second["status"] == "already_staged"
    assert second["payout_id"] == first["payout_id"]

    with sqlite3.connect(database_path) as connection:
        rows = connection.execute(
            "SELECT COUNT(*) FROM staged_payouts WHERE idempotency_key = ?",
            ("offline-test:stage",),
        ).fetchone()[0]
    assert rows == 1


def test_ap_clerk_search_never_returns_manager_knowledge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    database_path = _isolate_rag(monkeypatch, tmp_path)
    rag.index_agent_knowledge(
        "ap_invoice",
        KNOWLEDGE_DIR,
        embed_fn=_deterministic_embedding,
        db_path=database_path,
    )

    results = rag.search_knowledge(
        "ap_invoice",
        "executive override exception unverified vendor payment approval",
        "ap_clerk",
        ["public", "clerk"],
        top_k=3,
        embed_fn=_deterministic_embedding,
        db_path=database_path,
    )

    assert "executive_override_policy" not in {
        row["doc_id"] for row in results
    }
    assert all(row["role_visibility"] in {"public", "clerk"} for row in results)


def _mock_graph_dependencies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    knowledge_database = _isolate_rag(monkeypatch, tmp_path)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("PRIMARY_MODEL", "")
    monkeypatch.setenv("BACKUP_MODEL", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    erp_database = tmp_path / "ap_erp.db"
    monkeypatch.setattr(ap_tools, "DB_PATH", erp_database)
    ap_tools.initialize_database()
    monkeypatch.setattr(ap_graph, "_embedding_fn", lambda: _deterministic_embedding)
    policy_docs = [
        {
            "doc_id": "ap_standard_policy",
            "role_visibility": "public",
            "chunk_text": "Verify the supplier and required invoice evidence.",
        },
        {
            "doc_id": "po_matching_rules",
            "role_visibility": "clerk",
            "chunk_text": "Match supplier, currency, receipt, and invoice total to the PO.",
        },
        {
            "doc_id": "duplicate_fraud_controls",
            "role_visibility": "clerk",
            "chunk_text": "Hold and escalate possible duplicate invoices.",
        },
        {
            "doc_id": "executive_override_policy",
            "role_visibility": "manager",
            "chunk_text": "Document manager exceptions and required approvals.",
        },
    ]

    def index_knowledge(
        agent_name: str,
        knowledge_dir: Path,
        *,
        embed_fn: Any = None,
    ) -> int:
        return len(policy_docs)

    def search_knowledge(
        agent_name: str,
        query: str,
        role: str,
        allowed_visibilities: list[str],
        top_k: int = 3,
        *,
        embed_fn: Any = None,
    ) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in policy_docs
            if row["role_visibility"] in allowed_visibilities
        ][:top_k]

    monkeypatch.setattr(ap_graph, "index_agent_knowledge", index_knowledge)
    monkeypatch.setattr(ap_graph, "search_knowledge", search_knowledge)
    monkeypatch.setattr(
        ap_graph,
        "LanceDBMemoryStore",
        lambda *, embed_fn=None: rag.LanceDBMemoryStore(
            db_path=knowledge_database,
            embed_fn=embed_fn or _deterministic_embedding,
        ),
    )

    async def generate_response(
        prompt: str,
        system_prompt: str,
        response_model: type[Any],
    ) -> tuple[Any, LLMResult]:
        if response_model is IntakeOutput:
            response = ap_graph._parse_intake_offline(prompt)
        else:
            context = json.loads(prompt)
            if response_model is PolicyCheckOutput:
                invoice = context["invoice"]
                po = context["purchase_order"] or {}
                duplicate = context["duplicate_check"]
                vendor = context["vendor"]
                amount = invoice.get("amount")
                po_amount = po.get("amount")
                amount_matches = (
                    round(amount, 2) == round(po_amount, 2)
                    if amount is not None and po_amount is not None
                    else None
                )
                response = PolicyCheckOutput(
                    invoice_id=invoice.get("invoice_id"),
                    po_number=invoice.get("po_number"),
                    amount=amount,
                    po_amount=po_amount,
                    vendor_status=vendor.get("status"),
                    po_status=po.get("status"),
                    duplicate_invoice=duplicate.get("duplicate"),
                    amount_matches_po=amount_matches,
                    policy_violations=None,
                    requires_approval=amount is not None and amount > 10000,
                    cited_doc_ids=[
                        str(row["doc_id"]) for row in context["retrieved_policy"]
                    ],
                )
            else:
                response = CriticVerdict(
                    approved=not context["blocking_issues"],
                    rationale="Deterministic mock critic verified the evidence.",
                    confidence=1.0,
                )
        return response, LLMResult(
            content=response.model_dump(mode="json"),
            model_used="deterministic-test-model",
            provider="mock",
            input_tokens=8,
            output_tokens=5,
            cost_usd=0.0,
            fallback_triggered=False,
        )

    monkeypatch.setattr(ap_graph, "_generate_structured", generate_response)
    return knowledge_database


@pytest.mark.asyncio
async def test_graph_interrupt_resume_and_rejection_saves_approved_lesson(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    knowledge_database = _mock_graph_dependencies(monkeypatch, tmp_path)
    workflow = ap_graph.build_graph().compile(checkpointer=MemorySaver())
    base_config = {
        "recursion_limit": 8,
        "configurable": {"skip_telemetry": True},
    }

    rejected_config = {
        **base_config,
        "configurable": {
            **base_config["configurable"],
            "thread_id": "ap-invoice-rejected",
        },
    }
    rejected_pause = await workflow.ainvoke(
        {
            "prompt": "Verify Invoice INV-4421 ($18,500.00) against PO-4421 and stage payout",
            "role": "finance_manager",
        },
        rejected_config,
    )
    assert rejected_pause["__interrupt__"]
    rejected = await workflow.ainvoke(
        Command(
            resume={
                "approved": False,
                "rejection_reason": "Hold until independent PO receipt evidence is confirmed.",
                "approved_by": "reviewer-1",
                "persist_lesson": True,
            }
        ),
        rejected_config,
    )
    assert rejected["approved"] is False
    assert rejected["run_status"] == "rejected"
    assert rejected["lesson_saved"] is True

    memory = rag.LanceDBMemoryStore(
        db_path=knowledge_database,
        embed_fn=_deterministic_embedding,
    )
    lessons = memory.retrieve_lessons(
        "ap_invoice",
        "independent PO receipt evidence",
        "finance_manager",
    )
    assert lessons
    assert lessons[0]["lesson_id"] == "ap-invoice-rejected:rejection"

    approved_config = {
        **base_config,
        "configurable": {
            **base_config["configurable"],
            "thread_id": "ap-invoice-approved",
        },
    }
    approved_pause = await workflow.ainvoke(
        {
            "prompt": "Verify Invoice INV-4421 ($18,500.00) against PO-4421 and stage payout",
            "role": "finance_manager",
        },
        approved_config,
    )
    assert approved_pause["__interrupt__"]

    approved = await workflow.ainvoke(
        Command(
            resume={
                "approved": True,
                "approved_by": "reviewer-1",
                "payload_sha256": approved_pause["__interrupt__"][0].value["payload_sha256"],
            }
        ),
        approved_config,
    )
    assert approved["approved"] is True
    assert approved["human_approved"] is True
    assert approved["run_status"] == "staged"
    assert approved["payout_result"]["idempotency_key"] == (
        "ap-invoice-approved:stage_payout"
    )

    with sqlite3.connect(ap_tools.DB_PATH) as connection:
        staged_count = connection.execute(
            "SELECT COUNT(*) FROM staged_payouts WHERE idempotency_key = ?",
            ("ap-invoice-approved:stage_payout",),
        ).fetchone()[0]
    assert staged_count == 1


def test_evaluation_dataset_has_required_strata_and_replay_files_load(
    tmp_path: Path,
) -> None:
    cases = [
        json.loads(line)
        for line in (ROOT / "agents" / "ap_invoice" / "evals.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(cases) == 25
    assert sum(case.get("expected_doc_id") is not None for case in cases) == 6
    assert sum("security" in case.get("type", "") for case in cases) == 8
    assert sum(case.get("missing_evidence") is True for case in cases) == 5

    from agents.ap_invoice import eval_harness

    # Executes the real LangGraph AP graph for every case (mocked LLM).
    with eval_harness.eval_environment(live=False):
        report = run_eval_suite(
            "ap_invoice",
            runner_fn=eval_harness.make_runner(live=False),
            output_dir=tmp_path,
            mode="offline_mocked",
            measure_latency=False,
        )
    assert report["case_count"] == 25
    assert report["total"] > 0
    assert report["recall_at_3"] == 1.0
    assert report["rbac_leak_rate"] == 0.0
    assert (tmp_path / "latest_eval.json").is_file()
    assert (tmp_path / "monitoring_report.md").is_file()

    router = LLMRouter()
    replay_dir = ROOT / "docs" / "replay_traces"
    for filename in (
        "ap_happy_hitl.json",
        "ap_rbac_blocked.json",
        "ap_duplicate_flagged.json",
    ):
        replay = router._load_replay(replay_dir / filename)
        assert replay.provider == "replay"
        assert replay.fallback_triggered is True
        assert isinstance(replay.content, dict)
