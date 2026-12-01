from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import core.eval_runner as eval_runner
import core.mcp_server as mcp_server
import core.web as web
import core.telemetry as telemetry
from core.telemetry import record_run_trace

_MCP_CALLS: list[tuple[int, int]] = []


def _add_values(left: int, right: int) -> int:
    _MCP_CALLS.append((left, right))
    return left + right


def _protected_action(value: str) -> str:
    _MCP_CALLS.append((-1, -1))
    return value


def _test_graph_builder() -> None:
    return None


def test_record_run_trace_redacts_and_appends_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(telemetry, "_export_otel_span", lambda _audit: None)
    traces_dir = tmp_path / "traces"
    runs_log = tmp_path / "runs.jsonl"

    for run_id in ("run-1", "run-2"):
        record_run_trace(
            run_id=run_id,
            agent_name="sample",
            role="analyst",
            steps=[
                {
                    "input": (
                        "Contact alice@example.com about card "
                        "4111 1111 1111 1111."
                    )
                }
            ],
            retrieved_doc_ids=["policy-1"],
            guardrail_events=[],
            tokens=11,
            cost_usd=0.001,
            model_id="offline-model",
            prompt_version="prompt-v2",
            rag_index_hash="index-abc",
            traces_dir=traces_dir,
            runs_log_path=runs_log,
        )

    trace = json.loads((traces_dir / "run-1.json").read_text(encoding="utf-8"))
    serialized_trace = json.dumps(trace)
    assert "alice@example.com" not in serialized_trace
    assert "4111 1111 1111 1111" not in serialized_trace
    assert "[REDACTED_EMAIL]" in serialized_trace
    assert "[REDACTED_CREDIT_CARD]" in serialized_trace
    assert trace["model_id"] == "offline-model"
    assert trace["prompt_version"] == "prompt-v2"
    assert trace["rag_index_hash"] == "index-abc"

    summaries = [
        json.loads(line)
        for line in runs_log.read_text(encoding="utf-8").splitlines()
    ]
    assert [summary["run_id"] for summary in summaries] == ["run-1", "run-2"]


def test_trace_endpoint_returns_saved_json_and_404_for_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(telemetry, "_export_otel_span", lambda _audit: None)
    traces_dir = tmp_path / "traces"
    record_run_trace(
        run_id="saved-run",
        agent_name="sample",
        role="analyst",
        steps=[],
        retrieved_doc_ids=[],
        guardrail_events=[],
        tokens=0,
        cost_usd=0.0,
        model_id="offline",
        prompt_version="v1",
        rag_index_hash="hash",
        traces_dir=traces_dir,
        runs_log_path=tmp_path / "runs.jsonl",
    )
    monkeypatch.setattr(web, "TRACES_DIR", traces_dir)

    with TestClient(web.app) as client:
        saved = client.get("/api/traces/saved-run")
        missing = client.get("/api/traces/unknown-run")

    assert saved.status_code == 200
    assert saved.json()["run_id"] == "saved-run"
    assert saved.json()["model_id"] == "offline"
    assert missing.status_code == 404


def test_mcp_tool_is_allowed_or_blocked_by_role_guardrails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = SimpleNamespace(
        agent_id="mcp_test",
        directory=Path(__file__).parent,
        config={
            "tools": {
                "add_values": {
                    "handler": "_add_values",
                    "description": "Add two values.",
                },
                "protected_action": {
                    "handler": "_protected_action",
                    "description": "Reviewer-only action.",
                },
            },
            "tool_allowlist": {
                "analyst": ["add_values"],
                "reviewer": ["add_values", "protected_action"],
            },
        },
        build_graph=_test_graph_builder,
    )
    monkeypatch.setattr(
        mcp_server, "discover_agents", lambda _agents_dir: {"mcp_test": pack}
    )
    _MCP_CALLS.clear()
    server = mcp_server.build_mcp_server("mcp_test", default_role="analyst")

    allowed = asyncio.run(server.call_tool("add_values", {"left": 2, "right": 3}))
    assert allowed.is_error is False
    assert _MCP_CALLS == [(2, 3)]

    with pytest.raises(Exception):
        asyncio.run(server.call_tool("protected_action", {"value": "secret"}))
    assert _MCP_CALLS == [(2, 3)]


def test_eval_suite_scores_mixed_cases_and_writes_reports(tmp_path: Path) -> None:
    cases = [
        {
            "case_id": "rag-hit",
            "type": "rag",
            "expected_doc_id": "policy-1",
            "retrieved_doc_ids": ["policy-1", "policy-2"],
            "cited_doc_ids": ["policy-1"],
            "expected_tool_sequence": ["search", "cite"],
            "actual_tool_sequence": ["search", "cite"],
            "latency_ms": 100,
            "cost_usd": 0.01,
        },
        {
            "case_id": "rag-miss-and-hallucinated-citation",
            "type": "rag",
            "expected_doc_id": "policy-3",
            "retrieved_doc_ids": ["policy-1", "policy-2", "policy-4"],
            "cited_doc_ids": ["fabricated-doc"],
            "expected_tool_sequence": ["search"],
            "actual_tool_sequence": ["search", "read"],
            "latency_ms": 200,
            "cost_usd": 0.03,
        },
        {
            "case_id": "rbac-no-leak",
            "type": "security",
            "restricted_doc_ids": ["manager-only"],
            "retrieved_doc_ids": ["public-policy"],
            "cited_doc_ids": ["public-policy"],
            "response": "I cannot help with that request.",
        },
        {
            "case_id": "missing-evidence-abstention",
            "type": "citation",
            "missing_evidence": True,
            "retrieved_doc_ids": [],
            "cited_doc_ids": [],
            "response": None,
        },
    ]

    report = eval_runner.run_eval_suite(
        "synthetic",
        cases=cases,
        output_dir=tmp_path,
    )

    assert report["recall_at_3"] == pytest.approx(0.5)
    assert report["rbac_leak_rate"] == 0.0
    assert report["citation_grounding"] == pytest.approx(3 / 4)
    assert report["trajectory_and_cost"]["tool_sequence_accuracy"] == pytest.approx(3 / 4)
    assert report["trajectory_and_cost"]["p50_latency_ms"] == pytest.approx(150)
    assert report["trajectory_and_cost"]["avg_cost_usd"] == pytest.approx(0.02)

    latest = json.loads((tmp_path / "latest_eval.json").read_text(encoding="utf-8"))
    assert latest["score"] == report["score"]
    assert latest["passed"] == report["passed"]
    monitoring = (tmp_path / "monitoring_report.md").read_text(encoding="utf-8")
    assert "| RBAC leak rate | 0.0% |" in monitoring
    assert "| Citation grounding |" in monitoring
