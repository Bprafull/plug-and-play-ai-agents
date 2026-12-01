from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from core.guardrails import check_input

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)

_OTEL_LOCK = threading.Lock()
_OTEL_ENDPOINT: str | None = None
_OTEL_TRACER: Any = None


def record_run_trace(
    run_id: str,
    agent_name: str,
    role: str,
    steps: Any,
    retrieved_doc_ids: Any,
    guardrail_events: Any,
    tokens: Any,
    cost_usd: Any,
    model_id: str,
    prompt_version: str,
    rag_index_hash: str,
    traces_dir: str | Path = "traces",
    runs_log_path: str | Path = "runs.jsonl",
) -> Path:
    """Persist a PII-redacted run audit trace and append its compact summary."""
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be a single filename component")

    audit, redacted_count = _redact_value(
        {
            "run_id": run_id,
            "agent_name": agent_name,
            "role": role,
            "steps": steps,
            "retrieved_doc_ids": retrieved_doc_ids,
            "guardrail_events": guardrail_events,
            "tokens": tokens,
            "cost_usd": cost_usd,
            "model_id": model_id,
            "prompt_version": prompt_version,
            "rag_index_hash": rag_index_hash,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    audit["schema_version"] = "1.0"
    audit["pii_redacted_count"] = redacted_count

    trace_path = _resolve_path(traces_dir) / f"{run_id}.json"
    log_path = _resolve_path(runs_log_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    trace_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    summary = {
        "run_id": audit["run_id"],
        "agent_name": audit["agent_name"],
        "role": audit["role"],
        "step_count": len(steps) if isinstance(steps, (list, tuple)) else None,
        "tokens": audit["tokens"],
        "cost_usd": audit["cost_usd"],
        "model_id": audit["model_id"],
        "prompt_version": audit["prompt_version"],
        "rag_index_hash": audit["rag_index_hash"],
        "guardrail_event_count": (
            len(guardrail_events)
            if isinstance(guardrail_events, (list, tuple))
            else None
        ),
    }
    with log_path.open("a", encoding="utf-8") as runs_log:
        runs_log.write(
            json.dumps(
                summary, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            + "\n"
        )

    _export_otel_span(audit)
    return trace_path


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else ROOT / resolved


def _redact_value(value: Any) -> tuple[Any, int]:
    if isinstance(value, str):
        result = check_input(value, {})
        return result.sanitized_text, result.pii_redacted_count
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        count = 0
        for key, item in value.items():
            safe_key, key_count = _redact_value(str(key))
            safe_item, item_count = _redact_value(item)
            redacted[safe_key] = safe_item
            count += key_count + item_count
        return redacted, count
    if isinstance(value, (list, tuple, set)):
        items = sorted(value, key=repr) if isinstance(value, set) else value
        redacted_items = []
        count = 0
        for item in items:
            safe_item, item_count = _redact_value(item)
            redacted_items.append(safe_item)
            count += item_count
        return redacted_items, count
    if value is None or isinstance(value, (bool, int, float)):
        return value, 0
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return _redact_value(value.isoformat())
    return _redact_value(str(value))


def _export_otel_span(audit: Mapping[str, Any]) -> None:
    global _OTEL_ENDPOINT, _OTEL_TRACER

    load_dotenv(ROOT / ".env", override=False)
    endpoint = os.getenv("OTEL_EXPORTER_ENDPOINT")
    if not endpoint:
        return

    try:
        with _OTEL_LOCK:
            if _OTEL_TRACER is None or _OTEL_ENDPOINT != endpoint:
                from opentelemetry import trace
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
                from opentelemetry.sdk.trace import TracerProvider
                from opentelemetry.sdk.trace.export import BatchSpanProcessor

                provider = TracerProvider()
                provider.add_span_processor(
                    BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
                )
                _OTEL_TRACER = provider.get_tracer("plug-and-play-ai-agents")
                _OTEL_ENDPOINT = endpoint

        with _OTEL_TRACER.start_as_current_span("agent.run") as span:
            for name in (
                "run_id",
                "agent_name",
                "role",
                "model_id",
                "prompt_version",
                "rag_index_hash",
            ):
                span.set_attribute(f"agent.{name}", str(audit[name]))
            span.set_attribute("agent.tokens", str(audit["tokens"]))
            span.set_attribute("agent.cost_usd", str(audit["cost_usd"]))
            span.set_attribute("agent.step_count", len(audit["steps"]))
            span.set_attribute(
                "agent.guardrail_event_count", len(audit["guardrail_events"])
            )
    except Exception:
        # Tracing is optional; a missing SDK or unavailable collector must not fail a run.
        return
