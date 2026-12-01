from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import core.web as web
from core.telemetry import record_run_trace


def test_record_run_trace_redacts_text_and_appends_summary(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("core.telemetry._export_otel_span", lambda audit: None)
    traces_dir = tmp_path / "traces"
    runs_log = tmp_path / "runs.jsonl"

    trace_path = record_run_trace(
        run_id="run-123",
        agent_name="demo_sandbox",
        role="analyst",
        steps=[{"output": "Contact alice@example.com with key sk-1234567890abcdef."}],
        retrieved_doc_ids=["policy-public"],
        guardrail_events=[{"message": "Card number 4111 1111 1111 1111 was masked."}],
        tokens=12,
        cost_usd=0.0,
        model_id="simulation",
        prompt_version="v1",
        rag_index_hash="sha256:abc123",
        traces_dir=traces_dir,
        runs_log_path=runs_log,
    )

    audit = json.loads(trace_path.read_text(encoding="utf-8"))
    assert audit["model_id"] == "simulation"
    assert audit["prompt_version"] == "v1"
    assert audit["rag_index_hash"] == "sha256:abc123"
    serialized = json.dumps(audit)
    assert "alice@example.com" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert "4111 1111 1111 1111" not in serialized
    assert audit["pii_redacted_count"] == 3

    summary = json.loads(runs_log.read_text(encoding="utf-8").splitlines()[0])
    assert summary["run_id"] == "run-123"
    assert summary["tokens"] == 12


def test_trace_endpoint_returns_saved_json_and_404_for_missing(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(web, "TRACES_DIR", tmp_path / "traces")
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    (traces_dir / "known-run.json").write_text(
        json.dumps({"run_id": "known-run", "model_id": "simulation"}),
        encoding="utf-8",
    )

    with TestClient(web.app) as client:
        found = client.get("/api/traces/known-run")
        missing = client.get("/api/traces/unknown-run")
        traversal = client.get("/api/traces/%2E%2E%5Coutside")

    assert found.status_code == 200
    assert found.json() == {"run_id": "known-run", "model_id": "simulation"}
    assert missing.status_code == 404
    assert traversal.status_code == 404
