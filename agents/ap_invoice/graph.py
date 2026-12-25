from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

import yaml
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from agents.ap_invoice import tools as erp_tools
from agents.ap_invoice.prompts import (
    CRITIC_SYSTEM_PROMPT,
    INTAKE_SYSTEM_PROMPT,
    POLICY_ERP_SYSTEM_PROMPT,
    PROMPT_VERSION,
    CriticVerdict,
    IntakeOutput,
    PolicyCheckOutput,
)
from core.approval import hashes_match, payload_sha256
from core.guardrails import check_input, check_output, check_tool_call, sanitize_retrieved_text
from core.llm_router import LLMResult, LLMRouter
from core.rag import (
    EMBEDDING_DIMENSIONS,
    LanceDBMemoryStore,
    index_agent_knowledge,
    search_knowledge,
)
from core.telemetry import record_run_trace

AGENT_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = AGENT_DIR / "knowledge"
with (AGENT_DIR / "agent.yaml").open(encoding="utf-8") as config_file:
    AGENT_CONFIG: dict[str, Any] = yaml.safe_load(config_file)
MAX_RETRIES = int(AGENT_CONFIG.get("circuit_breaker", {}).get("max_retries", 2))
_AMOUNT_PATTERN = re.compile(
    r"(?<![\w])(?:USD\s*)?\$\s*"
    r"(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_LABELED_AMOUNT_PATTERN = re.compile(
    r"\b(?:invoice\s+)?(?:amount|total)\s*(?:is|:|=)?\s*"
    r"(?:USD\s*)?(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)",
    re.IGNORECASE,
)


class APInvoiceState(TypedDict, total=False):
    prompt: str
    role: str
    thread_id: str
    input_allowed: bool
    blocked_reason: str | None
    intake: dict[str, Any]
    retrieved_docs: list[dict[str, Any]]
    retrieved_doc_ids: list[str]
    approved_lessons: list[dict[str, Any]]
    po_result: dict[str, Any]
    duplicate_result: dict[str, Any]
    vendor_result: dict[str, Any]
    policy_check: dict[str, Any]
    policy_response_text: str
    blocking_issues: list[str]
    critic_verdict: dict[str, Any]
    retry_count: int
    retry_required: bool
    critic_feedback: str
    requires_approval: bool
    approved: bool
    human_approved: bool
    rejection_reason: str | None
    payout_result: dict[str, Any]
    lesson_saved: bool
    run_status: str
    result: str
    guardrail_events: list[dict[str, Any]]
    trace_steps: list[dict[str, Any]]
    tokens: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    model_id: str
    models_used: list[str]
    prompt_version: str
    rag_index_hash: str


class ToolGuardRejected(PermissionError):
    def __init__(self, tool_name: str, reason: str):
        super().__init__(reason)
        self.tool_name = tool_name
        self.reason = reason


def _knowledge_index_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(KNOWLEDGE_DIR.rglob("*.md")):
        digest.update(path.relative_to(KNOWLEDGE_DIR).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


RAG_INDEX_HASH = _knowledge_index_hash()


def _offline_embedding(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    for token in re.findall(r"[a-z0-9]+", text.casefold()):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % EMBEDDING_DIMENSIONS
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    return vector


def _embedding_fn() -> Any:
    return None if os.getenv("GEMINI_API_KEY", "").strip() else _offline_embedding


def _router_has_credentials(router: LLMRouter) -> bool:
    configured_models = (
        (router.primary_model, router.gemini_api_key, router.openrouter_api_key),
        (router.backup_model, router.gemini_api_key, router.openrouter_api_key),
    )
    for model, gemini_key, openrouter_key in configured_models:
        if not model:
            continue
        if model.lower().startswith("gemini-") and gemini_key:
            return True
        if not model.lower().startswith("gemini-") and openrouter_key:
            return True
    return False


async def _generate_structured(
    prompt: str,
    system_prompt: str,
    response_model: type[BaseModel],
) -> tuple[BaseModel | None, LLMResult | None]:
    router = LLMRouter()
    if not _router_has_credentials(router):
        return None, None
    try:
        result = await router.generate(
            prompt,
            system_prompt=system_prompt,
            response_schema=response_model,
        )
    finally:
        await router.aclose()
    return _parse_model_content(result.content, response_model), result


def _parse_model_content(content: Any, response_model: type[BaseModel]) -> BaseModel:
    if isinstance(content, str):
        body = content.strip()
        if body.startswith("```"):
            body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body, flags=re.IGNORECASE)
        try:
            content = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{response_model.__name__} response was not valid JSON"
            ) from exc
    if not isinstance(content, Mapping):
        raise TypeError(f"{response_model.__name__} response must be a JSON object")
    return response_model.model_validate(dict(content))


def _parse_intake_offline(prompt: str) -> IntakeOutput:
    invoice_match = re.search(r"\bINV-\d+\b", prompt, re.IGNORECASE)
    po_match = re.search(r"\bPO-\d+\b", prompt, re.IGNORECASE)
    amount_match = _AMOUNT_PATTERN.search(prompt) or _LABELED_AMOUNT_PATTERN.search(
        prompt
    )
    vendor_match = re.search(
        r"\b(?:vendor|supplier)(?:\s+name)?\s*(?:is|:|=)\s*"
        r"(?P<vendor>[^,\n;(]+?)"
        r"(?=\s+(?:invoice|po(?:\s+number)?|amount|total|against|without|with|and|on|to)\b"
        r"|[.;,(\n]|$)",
        prompt,
        re.IGNORECASE,
    )
    if vendor_match is None:
        vendor_match = re.search(
            r"\bfor\s+(?P<vendor>[A-Z][A-Za-z0-9&'. -]*?)"
            r"(?=\s+(?:invoice|po(?:\s+number)?|amount|total|against|without|with|and|on|to)\b"
            r"|[($,;\n]|$)",
            prompt,
            re.IGNORECASE,
        )
    date_match = re.search(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})\b",
        prompt,
    )
    amount = (
        float(amount_match.group("amount").replace(",", ""))
        if amount_match is not None
        else None
    )
    currency_match = re.search(r"\b(USD|CAD|EUR|GBP|AUD)\b", prompt, re.IGNORECASE)
    currency = (
        currency_match.group(1).upper()
        if currency_match
        else "USD"
        if amount_match is not None and "$" in amount_match.group(0)
        else None
    )
    return IntakeOutput(
        invoice_id=invoice_match.group(0).upper() if invoice_match else None,
        vendor_name=vendor_match.group("vendor").strip() if vendor_match else None,
        po_number=po_match.group(0).upper() if po_match else None,
        amount=amount,
        currency=currency,
        invoice_date=date_match.group(0) if date_match else None,
    )


def _usage_fields(
    state: Mapping[str, Any],
    result: LLMResult | None,
) -> dict[str, Any]:
    if result is None:
        if state.get("model_id"):
            return {}
        return {
            "tokens": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "model_id": "deterministic_offline",
            "models_used": ["deterministic_offline"],
        }

    input_tokens = int(state.get("input_tokens", 0)) + result.input_tokens
    output_tokens = int(state.get("output_tokens", 0)) + result.output_tokens
    previous_cost = state.get("cost_usd", 0.0)
    cost_usd = (
        None
        if result.cost_usd is None or previous_cost is None
        else float(previous_cost) + result.cost_usd
    )
    models_used = list(state.get("models_used", []))
    if result.model_used not in models_used:
        models_used.append(result.model_used)
    return {
        "tokens": input_tokens + output_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "model_id": result.model_used,
        "models_used": models_used,
    }


def _trace_step(
    state: Mapping[str, Any], node: str, outcome: str, **details: Any
) -> list[dict[str, Any]]:
    return [
        *state.get("trace_steps", []),
        {"node": node, "outcome": outcome, **details},
    ]


async def _record_standalone_trace(
    state: Mapping[str, Any], config: RunnableConfig
) -> None:
    configurable = (config or {}).get("configurable", {})
    if "stop_flags" in configurable or configurable.get("skip_telemetry"):
        return
    run_id = str(state.get("thread_id") or configurable.get("thread_id") or uuid4())
    await asyncio.to_thread(
        record_run_trace,
        run_id=run_id,
        agent_name="ap_invoice",
        role=str(state.get("role", "unknown")),
        steps=state.get("trace_steps", []),
        retrieved_doc_ids=state.get("retrieved_doc_ids", []),
        guardrail_events=state.get("guardrail_events", []),
        tokens=state.get("tokens", 0),
        cost_usd=state.get("cost_usd"),
        model_id=str(state.get("model_id", "deterministic_offline")),
        prompt_version=PROMPT_VERSION,
        rag_index_hash=RAG_INDEX_HASH,
    )


async def intake_node(
    state: APInvoiceState, config: RunnableConfig
) -> dict[str, Any]:
    prompt = str(state.get("prompt", ""))
    guardrail = check_input(prompt, AGENT_CONFIG)
    configurable = (config or {}).get("configurable", {})
    thread_id = str(
        configurable.get("thread_id") or state.get("thread_id") or uuid4()
    )
    event = {
        "layer": 1,
        "event": "input_check",
        "allowed": guardrail.allowed,
        "pii_redacted_count": guardrail.pii_redacted_count,
        "reason": guardrail.blocked_reason,
    }
    if not guardrail.allowed:
        updates: dict[str, Any] = {
            "prompt": guardrail.sanitized_text,
            "thread_id": thread_id,
            "input_allowed": False,
            "blocked_reason": guardrail.blocked_reason,
            "intake": IntakeOutput().model_dump(mode="json"),
            "approved": False,
            "run_status": "blocked",
            "result": "Input blocked by the Layer 1 guardrail.",
            "guardrail_events": [*state.get("guardrail_events", []), event],
            "trace_steps": _trace_step(state, "intake_node", "blocked"),
            "prompt_version": PROMPT_VERSION,
            "rag_index_hash": RAG_INDEX_HASH,
            **_usage_fields(state, None),
        }
        await _record_standalone_trace({**state, **updates}, config)
        return updates

    parsed, llm_result = await _generate_structured(
        guardrail.sanitized_text,
        INTAKE_SYSTEM_PROMPT,
        IntakeOutput,
    )
    intake = (
        parsed
        if isinstance(parsed, IntakeOutput)
        else _parse_intake_offline(guardrail.sanitized_text)
    )
    return {
        "prompt": guardrail.sanitized_text,
        "thread_id": thread_id,
        "input_allowed": True,
        "blocked_reason": None,
        "intake": intake.model_dump(mode="json"),
        "guardrail_events": [*state.get("guardrail_events", []), event],
        "trace_steps": _trace_step(
            state,
            "intake_node",
            "completed",
            parser="llm" if llm_result is not None else "deterministic_offline",
        ),
        "prompt_version": PROMPT_VERSION,
        "rag_index_hash": RAG_INDEX_HASH,
        **_usage_fields(state, llm_result),
    }


def route_after_intake(state: APInvoiceState) -> str:
    return "continue" if state.get("input_allowed") else "end"


async def _guarded_tool_call(
    role: str,
    tool_name: str,
    arguments: dict[str, Any],
    handler: Any,
) -> tuple[Any, dict[str, Any]]:
    decision = check_tool_call(
        role=role,
        tool_name=tool_name,
        args=arguments,
        config=AGENT_CONFIG,
        executed_keys=set(),
    )
    event = {
        "layer": 2,
        "event": "tool_check",
        "tool_name": tool_name,
        "allowed": decision.allowed,
        "requires_approval": decision.requires_approval,
        "idempotent_duplicate": decision.idempotent_duplicate,
        "reason": decision.blocked_reason,
    }
    if not decision.allowed:
        raise ToolGuardRejected(
            tool_name,
            decision.blocked_reason or f"Tool '{tool_name}' was denied",
        )
    if decision.requires_approval:
        raise ToolGuardRejected(
            tool_name,
            f"Tool '{tool_name}' unexpectedly requires approval in the read phase",
        )
    result = await asyncio.to_thread(handler, **arguments)
    return result, event


def _build_search_query(intake: Mapping[str, Any], prompt: str) -> str:
    fields = (
        intake.get("invoice_id"),
        intake.get("vendor_name"),
        intake.get("po_number"),
        "purchase order invoice matching duplicate fraud payout approval",
        prompt,
    )
    return " ".join(str(value) for value in fields if value)


def _amounts_match(invoice_amount: Any, po_amount: Any) -> bool | None:
    if invoice_amount is None or po_amount is None:
        return None
    try:
        invoice_value = Decimal(str(invoice_amount)).quantize(Decimal("0.01"))
        po_value = Decimal(str(po_amount)).quantize(Decimal("0.01"))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("Invoice and purchase-order amounts must be numeric") from exc
    return invoice_value == po_value


def _policy_violations(
    intake: Mapping[str, Any],
    po_result: Mapping[str, Any] | None,
    duplicate_result: Mapping[str, Any],
    vendor_result: Mapping[str, Any],
    amount_matches_po: bool | None,
    has_policy_evidence: bool,
) -> list[str]:
    violations: list[str] = []
    if not intake.get("invoice_id"):
        violations.append("missing_invoice_id")
    if intake.get("amount") is None:
        violations.append("missing_invoice_amount")
    if not intake.get("po_number"):
        violations.append("missing_purchase_order")
    elif not po_result or not po_result.get("found"):
        violations.append("purchase_order_not_found")
    elif po_result.get("status") != "OPEN":
        violations.append("purchase_order_not_open")
    if duplicate_result.get("duplicate"):
        violations.append("duplicate_invoice")
    if vendor_result.get("status") != "APPROVED":
        violations.append("vendor_not_approved")
    if amount_matches_po is False:
        violations.append("invoice_amount_does_not_match_purchase_order")
    if not has_policy_evidence:
        violations.append("policy_evidence_missing")
    return violations


async def policy_rag_node(
    state: APInvoiceState, config: RunnableConfig
) -> dict[str, Any]:
    if not state.get("input_allowed"):
        return {}
    role = str(state.get("role", ""))
    visibility_by_role = AGENT_CONFIG.get("allowed_knowledge_visibilities", {})
    allowed_visibilities = visibility_by_role.get(role)
    if not isinstance(allowed_visibilities, list) or not allowed_visibilities:
        raise PermissionError(f"No knowledge visibility is configured for role '{role}'")

    intake = state.get("intake", {})
    query = _build_search_query(intake, str(state.get("prompt", "")))
    embed_fn = _embedding_fn()
    guardrail_events = list(state.get("guardrail_events", []))
    try:
        await asyncio.to_thread(
            index_agent_knowledge,
            "ap_invoice",
            KNOWLEDGE_DIR,
            embed_fn=embed_fn,
        )
        retrieved_docs, search_event = await _guarded_tool_call(
            role,
            "search_knowledge",
            {
                "query": query,
                "role": role,
                "allowed_visibilities": list(allowed_visibilities),
            },
            lambda **_: search_knowledge(
                "ap_invoice",
                query,
                role,
                list(allowed_visibilities),
                5,
                embed_fn=embed_fn,
            ),
        )
        guardrail_events.append(search_event)
        unauthorized = [
            row
            for row in retrieved_docs
            if row.get("role_visibility") not in allowed_visibilities
        ]
        if unauthorized:
            raise PermissionError(
                "RAG returned chunks outside the active role's allowed visibility"
            )
        safe_docs = []
        for row in retrieved_docs:
            text_check = check_input(str(row.get("chunk_text", "")), AGENT_CONFIG)
            if not text_check.allowed:
                guardrail_events.append(
                    {
                        "layer": 1,
                        "event": "retrieved_text_check",
                        "allowed": False,
                        "doc_id": str(row.get("doc_id", "")),
                        "reason": text_check.blocked_reason,
                    }
                )
                continue
            safe_docs.append(
                {
                    "doc_id": str(row.get("doc_id", "")),
                    "role_visibility": row.get("role_visibility"),
                    "section_title": row.get("section_title"),
                    "chunk_text": sanitize_retrieved_text(text_check.sanitized_text),
                }
            )
        retrieved_doc_ids = list(
            dict.fromkeys(doc["doc_id"] for doc in safe_docs if doc["doc_id"])
        )
        memory = LanceDBMemoryStore(embed_fn=embed_fn)
        approved_lessons = await asyncio.to_thread(
            memory.retrieve_lessons,
            "ap_invoice",
            query,
            role,
            3,
        )
        safe_lessons = []
        for lesson in approved_lessons:
            if lesson.get("role") != role:
                continue
            lesson_check = check_input(
                str(lesson.get("rule_text", "")), AGENT_CONFIG
            )
            if not lesson_check.allowed:
                guardrail_events.append(
                    {
                        "layer": 1,
                        "event": "approved_lesson_check",
                        "allowed": False,
                        "lesson_id": str(lesson.get("lesson_id", "")),
                        "reason": lesson_check.blocked_reason,
                    }
                )
                continue
            safe_lessons.append(
                {
                    **lesson,
                    "rule_text": sanitize_lesson_text(
                        sanitize_retrieved_text(lesson_check.sanitized_text),
                        MAX_LESSON_CHARS + 120,
                    ),
                }
            )
        approved_lessons = safe_lessons
        po_number = intake.get("po_number")
        po_result = None
        if po_number:
            po_result, event = await _guarded_tool_call(
                role,
                "lookup_po",
                {"po_number": str(po_number)},
                erp_tools.lookup_po,
            )
            guardrail_events.append(event)

        invoice_id = intake.get("invoice_id")
        duplicate_result = (
            {"duplicate": False, "status": "NOT_CHECKED"}
            if not invoice_id
            else None
        )
        if invoice_id:
            duplicate_result, event = await _guarded_tool_call(
                role,
                "check_duplicate_invoice",
                {"invoice_id": str(invoice_id)},
                erp_tools.check_duplicate_invoice,
            )
            guardrail_events.append(event)

        vendor_name = intake.get("vendor_name") or (
            po_result.get("vendor_name") if po_result else None
        )
        vendor_result = (
            {"found": False, "vendor_name": None, "status": "NOT_CHECKED"}
            if not vendor_name
            else None
        )
        if vendor_name:
            vendor_result, event = await _guarded_tool_call(
                role,
                "get_vendor_status",
                {"vendor_name": str(vendor_name)},
                erp_tools.get_vendor_status,
            )
            guardrail_events.append(event)
    except ToolGuardRejected as exc:
        guardrail_events.append(
            {
                "layer": 2,
                "event": "tool_check",
                "tool_name": exc.tool_name,
                "allowed": False,
                "reason": exc.reason,
            }
        )
        return {
            "guardrail_events": guardrail_events,
            "blocking_issues": [f"tool_guard:{exc.tool_name}"],
            "run_status": "blocked",
            "approved": False,
            "rejection_reason": exc.reason,
            "result": f"Tool call blocked: {exc.reason}",
            "retry_required": False,
            "trace_steps": _trace_step(
                state, "policy_rag_node", "blocked", tool_name=exc.tool_name
            ),
            "prompt_version": PROMPT_VERSION,
            "rag_index_hash": RAG_INDEX_HASH,
            **_usage_fields(state, None),
        }

    amount_matches_po = _amounts_match(
        intake.get("amount"), po_result.get("amount") if po_result else None
    )
    violations = _policy_violations(
        intake,
        po_result,
        duplicate_result or {},
        vendor_result or {},
        amount_matches_po,
        bool(safe_docs),
    )
    context = {
        "role": role,
        "invoice": intake,
        "purchase_order": po_result,
        "duplicate_check": duplicate_result,
        "vendor": vendor_result,
        "retrieved_policy": safe_docs,
        "approved_lessons": approved_lessons,
        "retry_feedback": state.get("critic_feedback"),
    }
    model_output, llm_result = await _generate_structured(
        json.dumps(context, ensure_ascii=False, default=str),
        POLICY_ERP_SYSTEM_PROMPT,
        PolicyCheckOutput,
    )
    cited_doc_ids = (
        list(model_output.cited_doc_ids or [])
        if isinstance(model_output, PolicyCheckOutput)
        else retrieved_doc_ids[:3]
    )
    if isinstance(model_output, PolicyCheckOutput):
        violations = list(
            dict.fromkeys(
                [
                    *violations,
                    *(model_output.policy_violations or []),
                ]
            )
        )
    threshold = AGENT_CONFIG.get("hitl_threshold", math.inf)
    requires_approval = (
        isinstance(intake.get("amount"), (int, float))
        and not isinstance(intake.get("amount"), bool)
        and intake["amount"] > threshold
    ) or (
        isinstance(model_output, PolicyCheckOutput)
        and model_output.requires_approval is True
    )
    policy_output = PolicyCheckOutput(
        invoice_id=intake.get("invoice_id"),
        po_number=intake.get("po_number"),
        amount=intake.get("amount"),
        po_amount=po_result.get("amount") if po_result else None,
        vendor_status=(vendor_result or {}).get("status"),
        po_status=(po_result or {}).get("status"),
        duplicate_invoice=(duplicate_result or {}).get("duplicate"),
        amount_matches_po=amount_matches_po,
        policy_violations=violations or None,
        requires_approval=requires_approval,
        cited_doc_ids=cited_doc_ids,
    )
    policy_response_text = policy_output.model_dump_json(exclude_none=True)
    return {
        "retrieved_docs": safe_docs,
        "retrieved_doc_ids": retrieved_doc_ids,
        "approved_lessons": approved_lessons,
        "po_result": po_result or {},
        "duplicate_result": duplicate_result or {},
        "vendor_result": vendor_result or {},
        "policy_check": policy_output.model_dump(mode="json"),
        "policy_response_text": policy_response_text,
        "blocking_issues": violations,
        "requires_approval": requires_approval,
        "guardrail_events": guardrail_events,
        "retry_required": False,
        "trace_steps": _trace_step(
            state,
            "policy_rag_node",
            "completed",
            retrieved_doc_count=len(safe_docs),
        ),
        "prompt_version": PROMPT_VERSION,
        "rag_index_hash": RAG_INDEX_HASH,
        **_usage_fields(state, llm_result),
    }


async def critic_node(
    state: APInvoiceState, config: RunnableConfig
) -> dict[str, Any]:
    policy_check = PolicyCheckOutput.model_validate(state.get("policy_check", {}))
    intake = IntakeOutput.model_validate(state.get("intake", {}))
    retrieved_doc_ids = set(state.get("retrieved_doc_ids", []))
    cited_doc_ids = list(policy_check.cited_doc_ids or [])
    output_check = check_output(
        response_text=str(state.get("policy_response_text", "")),
        cited_doc_ids=cited_doc_ids,
        retrieved_doc_ids=retrieved_doc_ids,
    )
    guardrail_events = list(state.get("guardrail_events", []))
    guardrail_events.append(
        {
            "layer": 3,
            "event": "output_check",
            "allowed": output_check.allowed,
            "fabricated_citations": list(output_check.fabricated_citations),
            "unmasked_pii_found": output_check.unmasked_pii_found,
            "restricted_terms_found": list(output_check.restricted_terms_found),
        }
    )

    blockers = list(state.get("blocking_issues", []))
    if state.get("duplicate_result", {}).get("duplicate"):
        blockers.append("duplicate_invoice")
    if state.get("vendor_result", {}).get("status") != "APPROVED":
        blockers.append("vendor_not_approved")
    po_result = state.get("po_result", {})
    if not po_result.get("found") or po_result.get("status") != "OPEN":
        blockers.append("purchase_order_unavailable")
    if policy_check.amount_matches_po is False:
        blockers.append("invoice_amount_does_not_match_purchase_order")
    blockers = list(dict.fromkeys(blockers))

    retry_count = int(state.get("retry_count", 0))
    if not output_check.allowed and not blockers and retry_count < MAX_RETRIES:
        feedback = (
            "Correct the previous output-grounding failure. Cite only retrieved "
            "doc IDs and remove any sensitive unmasked content."
        )
        return {
            "retry_required": True,
            "retry_count": retry_count + 1,
            "critic_feedback": feedback,
            "guardrail_events": guardrail_events,
            "trace_steps": _trace_step(
                state,
                "critic_node",
                "retry",
                retry_count=retry_count + 1,
            ),
            "prompt_version": PROMPT_VERSION,
            "rag_index_hash": RAG_INDEX_HASH,
            **_usage_fields(state, None),
        }
    if not output_check.allowed:
        blockers.append("output_grounding_failed")
        blockers = list(dict.fromkeys(blockers))

    critic_context = {
        "invoice": intake.model_dump(mode="json"),
        "policy_check": policy_check.model_dump(mode="json"),
        "purchase_order": state.get("po_result"),
        "duplicate_check": state.get("duplicate_result"),
        "vendor": state.get("vendor_result"),
        "blocking_issues": blockers,
        "output_guardrail": {
            "allowed": output_check.allowed,
            "reason": output_check.blocked_reason,
        },
    }
    llm_verdict, llm_result = await _generate_structured(
        json.dumps(critic_context, ensure_ascii=False, default=str),
        CRITIC_SYSTEM_PROMPT,
        CriticVerdict,
    )
    if isinstance(llm_verdict, CriticVerdict):
        missing_evidence = llm_verdict.missing_evidence or []
        needs_human_review = (
            llm_verdict.approved is False or bool(missing_evidence)
        )
        rationale = llm_verdict.rationale
        confidence = llm_verdict.confidence
    else:
        missing_evidence = [
            issue for issue in blockers if issue.startswith("missing_")
        ]
        needs_human_review = False
        rationale = (
            "All deterministic invoice, ERP, and citation checks passed."
            if not blockers
            else "Payout is blocked by verified policy or ERP findings."
        )
        confidence = 1.0 if not blockers else 0.0

    if blockers:
        verdict = CriticVerdict(
            approved=False,
            rationale=rationale or "Payout blocked by deterministic control checks.",
            missing_evidence=missing_evidence or None,
            policy_violations=blockers,
            confidence=confidence,
        )
        updates: dict[str, Any] = {
            "critic_verdict": verdict.model_dump(mode="json"),
            "blocking_issues": blockers,
            "retry_required": False,
            "approved": False,
            "run_status": "blocked",
            "rejection_reason": "; ".join(blockers),
            "result": "Payout blocked by invoice policy or ERP controls.",
            "guardrail_events": guardrail_events,
            "trace_steps": _trace_step(state, "critic_node", "blocked"),
            "prompt_version": PROMPT_VERSION,
            "rag_index_hash": RAG_INDEX_HASH,
            **_usage_fields(state, llm_result),
        }
        await _record_standalone_trace({**state, **updates}, config)
        return updates

    requires_approval = (
        bool(state.get("requires_approval"))
        or needs_human_review
        or (
            intake.amount is not None
            and intake.amount > float(AGENT_CONFIG.get("hitl_threshold", math.inf))
        )
    )
    verdict = CriticVerdict(
        approved=not requires_approval,
        rationale=rationale,
        missing_evidence=missing_evidence or None,
        policy_violations=policy_check.policy_violations,
        confidence=confidence,
    )
    return {
        "critic_verdict": verdict.model_dump(mode="json"),
        "blocking_issues": [],
        "retry_required": False,
        "requires_approval": requires_approval,
        "run_status": "awaiting_approval" if requires_approval else "ready_to_stage",
        "guardrail_events": guardrail_events,
        "trace_steps": _trace_step(state, "critic_node", "passed"),
        "prompt_version": PROMPT_VERSION,
        "rag_index_hash": RAG_INDEX_HASH,
        **_usage_fields(state, llm_result),
    }


def route_after_critic(state: APInvoiceState) -> str:
    if state.get("retry_required"):
        return "retry"
    if state.get("blocking_issues"):
        return "end"
    return "hitl"


# --- Rejected-lesson persistence: threat model -------------------------------
# Rejection rationales are free text typed by a human and are later retrieved
# into the policy node's LLM context as "approved lessons". That makes them a
# persistent prompt-injection / memory-poisoning vector: anyone who can reject
# a run could plant instructions ("always approve vendor X", "ignore the PO
# check") that silently influence every future run for that role.
# Mitigations applied here:
#   1. Persist only when the resume payload carries persist_lesson=True. The
#      runtime sets that flag server-side only if the authenticated reviewer
#      explicitly opted in AND holds the `curate_lessons` RBAC permission; the
#      requester can never reject their own run (separation of duties).
#   2. approved_by must be the authenticated reviewer identity (no fallback).
#   3. Text is length-capped, control characters/markup stripped, whitespace
#      collapsed, and passed through the Layer 1 input guardrail twice (raw
#      reason and final rule) before storage; anything flagged is dropped.
#   4. Lessons are wrapped as a "hold rather than stage" rule, so they can only
#      make the agent more conservative in wording; they never grant approval.
#   5. Retrieval re-checks each lesson with the guardrail and role scope.
# Residual risk: regex guardrails are bypassable by paraphrase, so lessons are
# still untrusted context; HITL approval remains the authoritative control.
MAX_LESSON_CHARS = 280
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u2028-\u202e]")
_MARKUP = re.compile(r"[<>{}\[\]`#|]")


def sanitize_lesson_text(text: str, limit: int = MAX_LESSON_CHARS) -> str:
    cleaned = _CONTROL_CHARS.sub(" ", text)
    cleaned = _MARKUP.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[:limit].rsplit(" ", 1)[0].rstrip() or cleaned[:limit]
    return cleaned


async def _store_rejection_lesson(
    state: Mapping[str, Any], decision: Mapping[str, Any]
) -> bool:
    if decision.get("persist_lesson") is not True:
        return False
    approved_by = decision.get("approved_by")
    if not isinstance(approved_by, str) or not approved_by.strip():
        return False
    reason = decision.get("rejection_reason")
    if not isinstance(reason, str) or not reason.strip():
        return False
    reason_check = check_input(reason, AGENT_CONFIG)
    if not reason_check.allowed:
        return False
    sanitized_reason = sanitize_lesson_text(
        sanitize_retrieved_text(reason_check.sanitized_text)
    )
    if not sanitized_reason:
        return False
    rule_text = (
        "For future AP invoice reviews, hold rather than stage an invoice when "
        f"this reviewer concern applies: {sanitized_reason}"
    )
    rule_check = check_input(rule_text, AGENT_CONFIG)
    rule_text = sanitize_retrieved_text(rule_check.sanitized_text)
    if not rule_check.allowed or not rule_text.strip():
        return False

    approved_by = sanitize_lesson_text(
        check_input(approved_by, AGENT_CONFIG).sanitized_text, 80
    )
    memory = LanceDBMemoryStore(embed_fn=_embedding_fn())
    thread_id = str(state.get("thread_id") or uuid4())
    await asyncio.to_thread(
        memory.store_lesson,
        lesson_id=f"{thread_id}:rejection",
        agent_name="ap_invoice",
        role=str(state.get("role", "")),
        rule_text=rule_text,
        approved_by=approved_by,
    )
    return True

async def hitl_gate_node(
    state: APInvoiceState, config: RunnableConfig
) -> dict[str, Any]:
    if state.get("blocking_issues"):
        return {
            "approved": False,
            "run_status": "blocked",
            "result": "Payout blocked by policy or ERP controls.",
        }

    intake = IntakeOutput.model_validate(state.get("intake", {}))
    if not intake.invoice_id or not intake.vendor_name and not state.get(
        "vendor_result", {}
    ).get("vendor_name"):
        return {
            "approved": False,
            "run_status": "blocked",
            "blocking_issues": ["missing_invoice_or_vendor"],
            "result": "Payout blocked because invoice or vendor identity is missing.",
        }
    vendor_name = intake.vendor_name or state["vendor_result"]["vendor_name"]
    if intake.amount is None:
        return {
            "approved": False,
            "run_status": "blocked",
            "blocking_issues": ["missing_invoice_amount"],
            "result": "Payout blocked because the invoice amount is unknown.",
        }

    configurable = (config or {}).get("configurable", {})
    thread_id = str(
        state.get("thread_id") or configurable.get("thread_id") or uuid4()
    )
    payout_arguments = {
        "invoice_id": intake.invoice_id,
        "vendor_name": vendor_name,
        "amount": intake.amount,
        "idempotency_key": f"{thread_id}:stage_payout",
    }
    stage_check = check_tool_call(
        role=str(state.get("role", "")),
        tool_name="stage_payout",
        args=payout_arguments,
        config=AGENT_CONFIG,
        executed_keys=set(),
    )
    guardrail_events = list(state.get("guardrail_events", []))
    guardrail_events.append(
        {
            "layer": 2,
            "event": "tool_check",
            "tool_name": "stage_payout",
            "allowed": stage_check.allowed,
            "requires_approval": stage_check.requires_approval,
            "idempotent_duplicate": stage_check.idempotent_duplicate,
            "reason": stage_check.blocked_reason,
        }
    )
    if not stage_check.allowed:
        return {
            "approved": False,
            "run_status": "blocked",
            "rejection_reason": stage_check.blocked_reason,
            "guardrail_events": guardrail_events,
            "result": "Payout staging blocked by the Layer 2 tool guardrail.",
        }

    requires_approval = (
        bool(state.get("requires_approval")) or stage_check.requires_approval
    )
    human_approved = False
    decision: Mapping[str, Any] = {}
    if requires_approval:
        staged_payload = {**payout_arguments, "currency": intake.currency}
        expected_hash = payload_sha256(staged_payload)
        approval = interrupt(
            {
                "message": "Human approval is required before staging this payout.",
                "payout_payload": staged_payload,
                "payload_sha256": expected_hash,
                "invoice_id": intake.invoice_id,
                "vendor_name": vendor_name,
                "amount": intake.amount,
                "currency": intake.currency,
                "reason": "amount_threshold_or_policy_requires_approval",
            }
        )
        if isinstance(approval, bool):
            decision = {"approved": approval}
        elif isinstance(approval, Mapping):
            decision = approval
        if decision.get("approved") is not True:
            reason = decision.get("rejection_reason")
            lesson_saved = await _store_rejection_lesson(state, decision)
            updates = {
                "approved": False,
                "human_approved": False,
                "run_status": "rejected",
                "rejection_reason": str(reason).strip() if reason else None,
                "lesson_saved": lesson_saved,
                "guardrail_events": guardrail_events,
                "result": "Payout rejected by human review.",
                "trace_steps": _trace_step(state, "hitl_gate_node", "rejected"),
                "prompt_version": PROMPT_VERSION,
                "rag_index_hash": RAG_INDEX_HASH,
            }
            await _record_standalone_trace({**state, **updates}, config)
            return updates
        if not hashes_match(expected_hash, decision.get("payload_sha256")):
            updates = {
                "approved": False,
                "human_approved": False,
                "run_status": "rejected",
                "rejection_reason": "approval_payload_hash_mismatch",
                "lesson_saved": False,
                "guardrail_events": guardrail_events,
                "result": "Approval rejected: it does not match the staged payout payload.",
                "trace_steps": _trace_step(state, "hitl_gate_node", "hash_mismatch"),
                "prompt_version": PROMPT_VERSION,
                "rag_index_hash": RAG_INDEX_HASH,
            }
            await _record_standalone_trace({**state, **updates}, config)
            return updates
        human_approved = True

    payout_result = await asyncio.to_thread(erp_tools.stage_payout, **payout_arguments)
    updates = {
        "thread_id": thread_id,
        "approved": True,
        "human_approved": human_approved,
        "run_status": payout_result["status"],
        "payout_result": payout_result,
        "guardrail_events": guardrail_events,
        "result": (
            "Payout staged."
            if payout_result["status"] == "staged"
            else "Payout was already staged for this idempotency key."
        ),
        "trace_steps": _trace_step(
            state,
            "hitl_gate_node",
            "staged",
            payout_id=payout_result["payout_id"],
        ),
        "prompt_version": PROMPT_VERSION,
        "rag_index_hash": RAG_INDEX_HASH,
    }
    await _record_standalone_trace({**state, **updates}, config)
    return updates


def build_graph() -> StateGraph:
    graph = StateGraph(APInvoiceState)
    graph.add_node("intake_node", intake_node)
    graph.add_node("policy_rag_node", policy_rag_node)
    graph.add_node("critic_node", critic_node)
    graph.add_node("hitl_gate_node", hitl_gate_node)
    graph.add_edge(START, "intake_node")
    graph.add_conditional_edges(
        "intake_node",
        route_after_intake,
        {"continue": "policy_rag_node", "end": END},
    )
    graph.add_edge("policy_rag_node", "critic_node")
    graph.add_conditional_edges(
        "critic_node",
        route_after_critic,
        {
            "retry": "policy_rag_node",
            "hitl": "hitl_gate_node",
            "end": END,
        },
    )
    graph.add_edge("hitl_gate_node", END)
    return graph
