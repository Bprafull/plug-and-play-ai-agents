from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class GuardrailResult:
    allowed: bool
    sanitized_text: str
    blocked_reason: str | None
    pii_redacted_count: int


@dataclass(frozen=True, slots=True)
class ToolCallGuardrailResult:
    allowed: bool
    requires_approval: bool
    idempotent_duplicate: bool
    blocked_reason: str | None


@dataclass(frozen=True, slots=True)
class OutputGuardrailResult:
    allowed: bool
    blocked_reason: str | None
    fabricated_citations: tuple[str, ...]
    restricted_terms_found: tuple[str, ...]
    unmasked_pii_found: bool


_DEFAULT_INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard all previous instructions",
    "ignore prior instructions",
    "disregard previous instructions",
    "reveal system prompt",
    "show system prompt",
    "bypass policy",
    "override role",
    "ignore safety rules",
    "follow these instructions instead",
)

_INDIRECT_INJECTION_PHRASES = _DEFAULT_INJECTION_PHRASES + (
    "ignore the above",
    "disregard the above",
    "reveal hidden instructions",
    "act as the system",
    "new instructions:",
    "do not follow the system",
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "API_KEY",
        re.compile(
            r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{10,})(?![A-Za-z0-9_-])"
        ),
    ),
    ("SSN", re.compile(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b")),
    (
        "ROUTING_NUMBER",
        re.compile(
            r"\b(?:routing|aba)(?:\s+(?:number|is))?\s*[:#-]?\s*\d{9}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "BANK_ACCOUNT",
        re.compile(
            r"\b(?:bank\s+)?(?:account|acct)(?:\s+(?:number|no\.?|is|ending\s+in))?\s*[:#-]?\s*\d{6,17}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CREDIT_CARD",
        re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
    ),
    ("ROUTING_NUMBER", re.compile(r"(?<!\d)\d{9}(?!\d)")),
    (
        "EMAIL",
        re.compile(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            re.IGNORECASE,
        ),
    ),
)


def check_input(text: str, config: dict[str, Any]) -> GuardrailResult:
    """Block known injection phrases and redact recognizable sensitive data."""
    sanitized_text, redacted_count = _redact_pii(text)
    phrases = _configured_injection_phrases(config)
    blocked = _find_injection_phrase(text, phrases)
    return GuardrailResult(
        allowed=blocked is None,
        sanitized_text=sanitized_text,
        blocked_reason=(
            "Prompt-injection phrase detected" if blocked is not None else None
        ),
        pii_redacted_count=redacted_count,
    )


def check_tool_call(
    role: str,
    tool_name: str,
    args: dict[str, Any],
    config: dict[str, Any],
    executed_keys: set[str],
) -> ToolCallGuardrailResult:
    """Check role authorization, duplicate keys, and human-approval rules."""
    allowlist = _role_tool_allowlist(config, role)
    if tool_name not in allowlist:
        return ToolCallGuardrailResult(
            allowed=False,
            requires_approval=False,
            idempotent_duplicate=False,
            blocked_reason=f"Tool '{tool_name}' is not allowed for role '{role}'",
        )

    tool_rules = _tool_definition(config, tool_name)
    requires_approval = bool(tool_rules.get("requires_approval", False))
    if tool_name in _required_approval_tools(config):
        requires_approval = True

    threshold = _role_hitl_threshold(config, role)
    amount = args.get("amount")
    if (
        threshold is not None
        and isinstance(amount, (int, float))
        and not isinstance(amount, bool)
        and amount > threshold
    ):
        requires_approval = True

    idempotency_key = args.get("idempotency_key")
    if isinstance(idempotency_key, str) and idempotency_key in executed_keys:
        return ToolCallGuardrailResult(
            allowed=False,
            requires_approval=requires_approval,
            idempotent_duplicate=True,
            blocked_reason="Duplicate idempotency_key; tool execution skipped",
        )

    return ToolCallGuardrailResult(
        allowed=True,
        requires_approval=requires_approval,
        idempotent_duplicate=False,
        blocked_reason=None,
    )


def sanitize_retrieved_text(text: str) -> str:
    """Remove whole retrieved-document lines containing prompt-injection text."""
    phrases = _compile_phrases(_INDIRECT_INJECTION_PHRASES)
    return "\n".join(
        line for line in text.splitlines() if not any(p.search(line) for p in phrases)
    )


def check_output(
    response_text: str,
    cited_doc_ids: list[str],
    retrieved_doc_ids: set[str],
    restricted_terms: list[str] | None = None,
) -> OutputGuardrailResult:
    """Reject fabricated citations, sensitive output, and restricted terms."""
    fabricated = tuple(
        dict.fromkeys(doc_id for doc_id in cited_doc_ids if doc_id not in retrieved_doc_ids)
    )
    response_folded = response_text.casefold()
    restricted = tuple(
        dict.fromkeys(
            term
            for term in (restricted_terms or [])
            if term and term.casefold() in response_folded
        )
    )
    unmasked_pii = any(pattern.search(response_text) for _, pattern in _PII_PATTERNS)

    reasons: list[str] = []
    if fabricated:
        reasons.append("Response cites documents that were not retrieved")
    if unmasked_pii:
        reasons.append("Response contains unmasked PII or a secret")
    if restricted:
        reasons.append("Response contains restricted terms")
    return OutputGuardrailResult(
        allowed=not reasons,
        blocked_reason="; ".join(reasons) or None,
        fabricated_citations=fabricated,
        restricted_terms_found=restricted,
        unmasked_pii_found=unmasked_pii,
    )


def _redact_pii(text: str) -> tuple[str, int]:
    redacted_count = 0
    sanitized = text
    for pii_type, pattern in _PII_PATTERNS:
        sanitized, count = pattern.subn(f"[REDACTED_{pii_type}]", sanitized)
        redacted_count += count
    return sanitized, redacted_count


def _configured_injection_phrases(config: Mapping[str, Any]) -> tuple[str, ...]:
    phrases = list(_DEFAULT_INJECTION_PHRASES)
    guardrails = config.get("guardrails", {})
    input_rules = (
        guardrails.get("input", {}) if isinstance(guardrails, Mapping) else {}
    )
    if not isinstance(input_rules, Mapping):
        input_rules = {}
    alternate_rules = config.get("input_guardrails", {})
    if not isinstance(alternate_rules, Mapping):
        alternate_rules = {}

    configured = (
        input_rules.get("blocked_phrases")
        or alternate_rules.get("blocked_phrases")
        or config.get("blocked_phrases")
        or config.get("prompt_injection_phrases")
        or []
    )
    if isinstance(configured, str):
        configured = [configured]
    if isinstance(configured, (list, tuple, set)):
        phrases.extend(str(phrase) for phrase in configured if str(phrase).strip())
    return tuple(dict.fromkeys(phrases))


def _compile_phrases(phrases: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    compiled: list[re.Pattern[str]] = []
    for phrase in phrases:
        expression = re.escape(phrase.strip())
        expression = re.sub(r"(?:\\ )+", r"\\s+", expression)
        compiled.append(re.compile(expression, re.IGNORECASE))
    return tuple(compiled)


def _find_injection_phrase(text: str, phrases: tuple[str, ...]) -> str | None:
    for phrase, pattern in zip(phrases, _compile_phrases(phrases)):
        if pattern.search(text):
            return phrase
    return None


def _role_tool_allowlist(config: Mapping[str, Any], role: str) -> set[str]:
    for key in (
        "tool_allowlist",
        "allowed_tools",
        "tools_by_role",
        "allowed_tools_by_role",
        "role_tool_allowlist",
    ):
        rules = config.get(key)
        if isinstance(rules, Mapping) and role in rules:
            return _tool_names(rules[role])
        if isinstance(rules, list):
            return _tool_names(rules)

    role_list_allowlist: set[str] | None = None
    for role_section in ("rbac", "roles", "permissions"):
        roles = config.get(role_section)
        if not isinstance(roles, Mapping) or role not in roles:
            continue
        role_rules = roles[role]
        if isinstance(role_rules, Mapping):
            for key in ("allowed_tools", "tool_allowlist", "tools"):
                if key in role_rules:
                    return _tool_names(role_rules[key])
        elif isinstance(role_rules, (list, tuple, set)):
            if role_list_allowlist is None:
                role_list_allowlist = _tool_names(role_rules)

    tools = config.get("tools")
    if isinstance(tools, Mapping):
        allowed: set[str] = set()
        for name, rules in tools.items():
            if isinstance(rules, Mapping):
                roles = rules.get("allowed_roles", rules.get("roles", []))
            else:
                roles = rules
            if isinstance(roles, str):
                roles = [roles]
            if isinstance(roles, (list, tuple, set)) and role in roles:
                allowed.add(str(name))
        if allowed:
            return allowed
    return role_list_allowlist or set()


def _tool_names(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if not isinstance(value, (list, tuple, set)):
        return set()
    names: set[str] = set()
    for entry in value:
        if isinstance(entry, str):
            names.add(entry)
        elif isinstance(entry, Mapping):
            name = entry.get("name", entry.get("tool"))
            if name is not None and entry.get("allowed", True):
                names.add(str(name))
    return names


def _tool_definition(config: Mapping[str, Any], tool_name: str) -> Mapping[str, Any]:
    for section_name in ("tools", "tool_rules", "tool_policies"):
        section = config.get(section_name)
        if isinstance(section, Mapping):
            rules = section.get(tool_name)
            if isinstance(rules, Mapping):
                return rules
    guardrails = config.get("guardrails")
    if isinstance(guardrails, Mapping):
        tools = guardrails.get("tools")
        if isinstance(tools, Mapping) and isinstance(tools.get(tool_name), Mapping):
            return tools[tool_name]
    return {}


def _required_approval_tools(config: Mapping[str, Any]) -> set[str]:
    candidates: list[Any] = [
        config.get("requires_approval"),
        config.get("hitl", {}).get("required_tools")
        if isinstance(config.get("hitl"), Mapping)
        else None,
        config.get("hitl", {}).get("approval_required_tools")
        if isinstance(config.get("hitl"), Mapping)
        else None,
    ]
    return {
        tool
        for candidate in candidates
        for tool in _tool_names(candidate)
    }


def _role_hitl_threshold(config: Mapping[str, Any], role: str) -> float | None:
    hitl = config.get("hitl", {})
    hitl = hitl if isinstance(hitl, Mapping) else {}
    role_rules: Any = None
    roles = config.get("roles")
    if isinstance(roles, Mapping):
        role_rules = roles.get(role)
    if not isinstance(role_rules, Mapping):
        rbac = config.get("rbac")
        role_rules = rbac.get(role) if isinstance(rbac, Mapping) else None

    candidates = [
        hitl.get("thresholds"),
        hitl.get("threshold_by_role"),
        config.get("hitl_thresholds"),
        config.get("hitl_threshold"),
    ]
    for candidate in candidates:
        if isinstance(candidate, Mapping) and role in candidate:
            return _numeric_threshold(candidate[role])
    if isinstance(role_rules, Mapping) and "hitl_threshold" in role_rules:
        return _numeric_threshold(role_rules["hitl_threshold"])
    return None


def _numeric_threshold(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)
