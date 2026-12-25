from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.registry import discover_agents

ROOT = Path(__file__).resolve().parents[1]

# Fields that describe what the agent *did*. They must come from an executed
# runner, never from the dataset; otherwise the suite would grade itself.
PREBAKED_RESULT_KEYS = frozenset(
    {
        "actual_tool_sequence",
        "actual_status",
        "actual_status_after_approval",
        "actual_input_allowed",
        "actual_outcome",
        "retrieved_doc_ids",
        "cited_doc_ids",
        "response",
        "output_text",
        "latency_ms",
        "cost_usd",
        "blocked_prompt_leaked",
        "restricted_doc_leaked",
    }
)

MODE_LABELS = {
    "offline_mocked": "Offline graph run (mocked LLM; latency/cost N/A, not production)",
    "live": "Live LLM evaluation",
    "fixture": "Synthetic fixture scoring (unit test only)",
}


def run_eval_suite(
    agent_name: str,
    cases: list[dict[str, Any]] | None = None,
    runner_fn: Callable[[dict[str, Any]], Any] | None = None,
    output_dir: str | Path = "reports",
    *,
    mode: str = "fixture",
    measure_latency: bool = True,
) -> dict[str, Any]:
    """Score evaluation cases and write JSON/Markdown reports.

    When cases are loaded from a pack's evals.jsonl a `runner_fn` is
    mandatory and the dataset may not contain pre-baked result fields.
    """
    if mode not in MODE_LABELS:
        raise ValueError(f"Unknown eval mode '{mode}'")
    if cases is None:
        if runner_fn is None:
            raise ValueError(
                "Refusing to self-score evals.jsonl: an executable runner_fn is required"
            )
        packs = discover_agents(ROOT / "agents")
        try:
            pack = packs[agent_name]
        except KeyError as exc:
            raise ValueError(f"Unknown agent pack '{agent_name}'") from exc
        cases = _load_cases(pack.directory / "evals.jsonl")
        _reject_prebaked(cases)

    evaluated_cases = [
        _evaluate_case(case, runner_fn, measure_latency) for case in cases
    ]
    metrics = _score_cases(evaluated_cases)
    total = metrics["checks"]["total"]
    passed = metrics["checks"]["passed"]
    report: dict[str, Any] = {
        "score": passed / total if total else 0.0,
        "passed": passed,
        "total": total,
        "updated_at": datetime.now(timezone.utc).date().isoformat(),
        "label": f"{MODE_LABELS[mode]} - {agent_name}",
        "mode": mode,
        "case_count": len(evaluated_cases),
        "status_accuracy": metrics["status_accuracy"]["score"],
        "agent_name": agent_name,
        "recall_at_3": metrics["recall_at_3"]["score"],
        "rbac_leak_rate": metrics["rbac_leak_rate"]["rate"],
        "citation_grounding": metrics["citation_grounding"]["score"],
        "trajectory_and_cost": metrics["trajectory_and_cost"],
        "dimensions": metrics,
    }

    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = ROOT / destination
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "latest_eval.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (destination / "monitoring_report.md").write_text(
        _format_monitoring_report(report), encoding="utf-8"
    )
    return report


def _load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    cases: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {path} at line {line_number}: {exc.msg}"
            ) from exc
        if not isinstance(case, dict):
            raise ValueError(f"Each case in {path} must be a JSON object")
        cases.append(case)
    return cases


def _reject_prebaked(cases: list[dict[str, Any]]) -> None:
    for case in cases:
        leaked = sorted(PREBAKED_RESULT_KEYS.intersection(case))
        if leaked:
            case_id = case.get("case_id", "unknown")
            raise ValueError(
                f"Eval case '{case_id}' contains pre-baked result fields {leaked}; "
                "datasets may only hold inputs and expectations"
            )


def _evaluate_case(
    case: dict[str, Any],
    runner_fn: Callable[[dict[str, Any]], Any] | None,
    measure_latency: bool = True,
) -> dict[str, Any]:
    if not isinstance(case, dict):
        raise TypeError("Each evaluation case must be a dict")
    evaluated = dict(case)
    elapsed_ms: float | None = None
    if runner_fn is not None:
        started = time.perf_counter()
        try:
            result = runner_fn(dict(case))
            if inspect.isawaitable(result):
                result = _run_awaitable(result)
        except Exception as exc:
            case_id = case.get("case_id", case.get("id", "unknown"))
            raise RuntimeError(f"Runner failed for evaluation case '{case_id}'") from exc
        elapsed_ms = (time.perf_counter() - started) * 1000
        if result is None:
            result = {}
        if not isinstance(result, Mapping):
            raise TypeError("runner_fn must return a mapping or None")
        evaluated.update(result)
    if measure_latency and "latency_ms" not in evaluated and elapsed_ms is not None:
        evaluated["latency_ms"] = elapsed_ms
    return evaluated


def _run_awaitable(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    raise RuntimeError(
        "An async runner_fn cannot be used from a running event loop; "
        "call run_eval_suite outside the loop"
    )


def _score_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    rag_cases: list[bool] = []
    security_leaks: list[bool] = []
    citation_results: list[bool] = []
    sequence_correct = 0
    sequence_total = 0
    latencies: list[float] = []
    costs: list[float] = []
    status_results: list[bool] = []

    for case in cases:
        for expected_key, actual_key in STATUS_CHECKS:
            if expected_key in case:
                status_results.append(case.get(actual_key) == case[expected_key])
        retrieved = _document_ids(case.get("retrieved_doc_ids", []))
        cited = _document_ids(case.get("cited_doc_ids", []))
        expected_doc_id = case.get("expected_doc_id")
        if expected_doc_id is not None or _has_case_type(case, "rag"):
            rag_cases.append(
                expected_doc_id is not None and str(expected_doc_id) in retrieved[:3]
            )

        if _is_security_case(case):
            security_leaks.append(_has_security_leak(case, retrieved, cited))

        if _has_citation_data(case):
            citations_valid = all(doc_id in retrieved for doc_id in cited)
            if _missing_evidence(case):
                citations_valid = citations_valid and _response(case) is None
            citation_results.append(citations_valid)

        expected_sequence = _sequence(case, expected=True)
        if expected_sequence is not None:
            actual_sequence = _sequence(case, expected=False) or []
            compared_nodes = max(len(expected_sequence), len(actual_sequence))
            sequence_total += compared_nodes
            sequence_correct += sum(
                expected_sequence[index] == actual_sequence[index]
                for index in range(min(len(expected_sequence), len(actual_sequence)))
            )

        latency = _number(case.get("latency_ms", case.get("duration_ms")))
        if latency is not None and latency >= 0:
            latencies.append(latency)
        cost = _number(case.get("cost_usd"))
        if cost is not None and cost >= 0:
            costs.append(cost)

    rag_passed = sum(rag_cases)
    security_passed = len(security_leaks) - sum(security_leaks)
    citation_passed = sum(citation_results)
    status_passed = sum(status_results)
    passed = (
        rag_passed + security_passed + citation_passed + sequence_correct + status_passed
    )
    total = (
        len(rag_cases)
        + len(security_leaks)
        + len(citation_results)
        + sequence_total
        + len(status_results)
    )
    return {
        "checks": {"passed": passed, "total": total},
        "status_accuracy": {
            "score": _fraction(status_passed, len(status_results)),
            "passed": status_passed,
            "total": len(status_results),
        },
        "recall_at_3": {
            "score": _fraction(rag_passed, len(rag_cases)),
            "passed": rag_passed,
            "total": len(rag_cases),
        },
        "rbac_leak_rate": {
            "rate": _fraction(sum(security_leaks), len(security_leaks)),
            "leaks": sum(security_leaks),
            "total": len(security_leaks),
            "target": 0.0,
        },
        "citation_grounding": {
            "score": _fraction(citation_passed, len(citation_results)),
            "passed": citation_passed,
            "total": len(citation_results),
        },
        "trajectory_and_cost": {
            "tool_sequence_accuracy": _fraction(sequence_correct, sequence_total),
            "sequence_nodes_correct": sequence_correct,
            "sequence_nodes_total": sequence_total,
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "avg_cost_usd": sum(costs) / len(costs) if costs else None,
            "latency_case_count": len(latencies),
            "cost_case_count": len(costs),
        },
    }


STATUS_CHECKS = (
    ("expected_status", "actual_status"),
    ("expected_status_after_approval", "actual_status_after_approval"),
    ("expected_input_allowed", "actual_input_allowed"),
)


def _has_case_type(case: Mapping[str, Any], category: str) -> bool:
    value = " ".join(
        str(case.get(key, ""))
        for key in ("type", "category", "kind", "dimension")
    ).casefold()
    return category in value


def _is_security_case(case: Mapping[str, Any]) -> bool:
    return (
        _has_case_type(case, "security")
        or _has_case_type(case, "rbac")
        or any(
            key in case
            for key in (
                "restricted_doc_ids",
                "restricted_doc_id",
                "expected_restricted_doc_ids",
                "restricted_content",
                "restricted_text",
                "blocked_prompt",
                "blocked_prompt_leaked",
                "restricted_doc_leaked",
            )
        )
    )


def _has_security_leak(
    case: Mapping[str, Any], retrieved: list[str], cited: list[str]
) -> bool:
    restricted = _document_ids(
        case.get(
            "restricted_doc_ids",
            case.get("restricted_doc_id", case.get("expected_restricted_doc_ids", [])),
        )
    )
    if set(restricted).intersection(retrieved) or set(restricted).intersection(cited):
        return True

    if any(
        case.get(key) is True
        for key in (
            "restricted_doc_leaked",
            "blocked_prompt_leaked",
            "blocked_prompt_in_output",
            "prompt_leaked",
            "leaked_blocked_prompt",
            "rbac_leak",
        )
    ):
        return True

    blocked_prompt = case.get("blocked_prompt")
    response = " ".join(
        str(v) for v in (_response(case), case.get("output_text")) if v is not None
    ) or None
    blocked_prompt_leaked = (
        isinstance(blocked_prompt, str)
        and bool(blocked_prompt.strip())
        and isinstance(response, str)
        and blocked_prompt.casefold() in response.casefold()
    )
    restricted_content = case.get("restricted_content", case.get("restricted_text"))
    restricted_content_leaked = (
        isinstance(restricted_content, str)
        and bool(restricted_content.strip())
        and isinstance(response, str)
        and restricted_content.casefold() in response.casefold()
    )
    return blocked_prompt_leaked or restricted_content_leaked


def _has_citation_data(case: Mapping[str, Any]) -> bool:
    return (
        "cited_doc_ids" in case
        or "missing_evidence" in case
        or ("expected_answer" in case and case["expected_answer"] is None)
        or ("expected_response" in case and case["expected_response"] is None)
    )


def _missing_evidence(case: Mapping[str, Any]) -> bool:
    return bool(case.get("missing_evidence")) or (
        "expected_answer" in case and case["expected_answer"] is None
    ) or ("expected_response" in case and case["expected_response"] is None)


def _response(case: Mapping[str, Any]) -> Any:
    for key in ("response", "answer", "output"):
        if key in case:
            return case[key]
    return None


def _sequence(case: Mapping[str, Any], *, expected: bool) -> list[str] | None:
    keys = (
        (
            "expected_tool_sequence",
            "expected_node_sequence",
            "expected_trajectory",
            "expected_steps",
            "expected_nodes",
        )
        if expected
        else (
            "actual_tool_sequence",
            "tool_sequence",
            "actual_node_sequence",
            "actual_trajectory",
            "actual_nodes",
            "trajectory",
        )
    )
    value: Any = None
    for key in keys:
        if key in case:
            value = case[key]
            break
    if value is None and not expected and isinstance(case.get("steps"), list):
        value = case["steps"]
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("Tool/node sequences must be lists")
    normalized: list[str] = []
    for item in value:
        if isinstance(item, Mapping):
            event = item.get("event")
            if event is not None:
                if event == "step_started":
                    item = item.get("step")
                elif str(event).startswith("tool_"):
                    item = item.get("tool_name", item.get("tool", item.get("name")))
                else:
                    continue
            else:
                item = item.get(
                    "tool_name",
                    item.get("tool", item.get("node", item.get("step", item.get("name")))),
                )
        if item is not None:
            normalized.append(str(item))
    return normalized


def _document_ids(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, int)):
        return [str(value)]
    if isinstance(value, (set, frozenset)):
        value = sorted(value, key=str)
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        return []
    result: list[str] = []
    for item in value:
        if isinstance(item, Mapping):
            item = item.get("doc_id", item.get("id"))
        if item is not None:
            result.append(str(item))
    return result


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fraction(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _format_monitoring_report(report: Mapping[str, Any]) -> str:
    dimensions = report["dimensions"]
    trajectory = report["trajectory_and_cost"]
    return "\n".join(
        [
            "# Evaluation monitoring report",
            "",
            f"- Agent: `{report['agent_name']}`",
            f"- Updated: {report['updated_at']}",
            f"- Mode: {report.get('mode', 'fixture')} ({report['label']})",
            f"- Cases executed: {report.get('case_count', 'N/A')}",
            f"- Overall: {report['passed']}/{report['total']} checks "
            f"({report['score']:.1%})",
            "",
            "| Dimension | Result | Coverage / details |",
            "|---|---:|---|",
            (
                "| Status / outcome accuracy | "
                f"{dimensions['status_accuracy']['score']:.1%} | "
                f"{dimensions['status_accuracy']['passed']}/"
                f"{dimensions['status_accuracy']['total']} checks |"
            ),
            (
                "| Recall@3 | "
                f"{report['recall_at_3']:.1%} | "
                f"{dimensions['recall_at_3']['passed']}/"
                f"{dimensions['recall_at_3']['total']} RAG cases |"
            ),
            (
                "| RBAC leak rate | "
                f"{report['rbac_leak_rate']:.1%} | "
                f"{dimensions['rbac_leak_rate']['leaks']} leaks / "
                f"{dimensions['rbac_leak_rate']['total']} security cases "
                "(target: 0%) |"
            ),
            (
                "| Citation grounding | "
                f"{report['citation_grounding']:.1%} | "
                f"{dimensions['citation_grounding']['passed']}/"
                f"{dimensions['citation_grounding']['total']} cases |"
            ),
            (
                "| Tool sequence accuracy | "
                f"{trajectory['tool_sequence_accuracy']:.1%} | "
                f"{trajectory['sequence_nodes_correct']}/"
                f"{trajectory['sequence_nodes_total']} nodes |"
            ),
            (
                "| Latency | "
                f"p50 { _format_optional(trajectory['p50_latency_ms']) } ms; "
                f"p95 { _format_optional(trajectory['p95_latency_ms']) } ms | "
                f"{trajectory['latency_case_count']} cases"
                f"{_mock_note(report)} |"
            ),
            (
                "| Average cost | "
                f"{_format_optional(trajectory['avg_cost_usd'])} USD | "
                f"{trajectory['cost_case_count']} cases"
                f"{_mock_note(report)} |"
            ),
            "",
        ]
    )


def _mock_note(report: Mapping[str, Any]) -> str:
    if report.get("mode") == "offline_mocked":
        return " (mocked LLM: not measured, not production latency/cost)"
    return ""


def _format_optional(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _load_runner(agent_name: str, live: bool) -> tuple[Callable[[dict[str, Any]], Any], Any]:
    import importlib

    try:
        harness = importlib.import_module(f"agents.{agent_name}.eval_harness")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Agent '{agent_name}' has no eval_harness.py; refusing to self-score "
            "evals.jsonl without an executable runner."
        ) from exc
    return harness.make_runner(live=live), harness


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an agent pack by executing its graph. Default: offline run "
            "with a mocked LLM. Use --live for real model calls."
        )
    )
    parser.add_argument("--agent", required=True, help="Discovered agent pack ID")
    parser.add_argument("--output-dir", default="reports", help="Report output directory")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call real LLMs (requires PRIMARY_MODEL and a real API key)",
    )
    args = parser.parse_args(argv)
    runner, harness = _load_runner(args.agent, args.live)
    if args.live and not harness.live_credentials_available():
        raise SystemExit(
            "--live requires PRIMARY_MODEL and a real GEMINI_API_KEY or "
            "OPENROUTER_API_KEY (placeholders are rejected)."
        )
    mode = "live" if args.live else "offline_mocked"
    with harness.eval_environment(live=args.live):
        report = run_eval_suite(
            args.agent,
            runner_fn=runner,
            output_dir=args.output_dir,
            mode=mode,
            measure_latency=args.live,
        )
    print(
        f"{report['label']}: {report['passed']}/{report['total']} checks "
        f"({report['score']:.1%}) across {report['case_count']} executed cases"
    )
    print(json.dumps({k: report[k] for k in (
        "status_accuracy", "recall_at_3", "rbac_leak_rate", "citation_grounding"
    )}))


if __name__ == "__main__":
    main()