"""Local API-token authentication for the control plane.

Callers never choose their own identity or role. A bearer token (``Authorization:
Bearer <token>`` or ``X-API-Key: <token>``) is mapped server-side to a user id and
the set of roles that user may act as.

Configuration (environment, read at request time so tests can monkeypatch):

``AGENT_API_TOKENS``
    JSON object ``{"<token>": {"user": "alice", "roles": ["ap_clerk"]}}``.
    Keep real tokens in your local ``.env`` (gitignored); never commit them.

``LOCAL_DEMO_MODE=true``
    Adds a fixed set of well-known, NON-SECRET demo tokens (see
    ``DEMO_TOKENS``) for local testing only. Demo tokens are accepted only from
    loopback clients and a loud warning is logged at startup. Never enable this
    on a public deployment.

With neither configured, every mutating endpoint returns 401.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from dataclasses import dataclass

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}

# Well-known demo credentials. They are intentionally public and only work when
# LOCAL_DEMO_MODE=true AND the request comes from a loopback client.
DEMO_TOKENS: dict[str, dict[str, object]] = {
    "demo-analyst-token": {"user": "demo_analyst", "roles": ["analyst"]},
    "demo-reviewer-token": {"user": "demo_reviewer", "roles": ["reviewer"]},
    "demo-admin-token": {"user": "demo_admin", "roles": ["administrator"]},
    "demo-ap-clerk-token": {"user": "demo_ap_clerk", "roles": ["ap_clerk"]},
    "demo-finance-manager-token": {
        "user": "demo_finance_manager",
        "roles": ["finance_manager"],
    },
}


@dataclass(frozen=True)
class Identity:
    user: str
    roles: frozenset[str]
    demo: bool = False


def demo_mode_enabled() -> bool:
    return os.getenv("LOCAL_DEMO_MODE", "").strip().lower() in {"1", "true", "yes"}


def warn_if_demo_mode() -> None:
    if demo_mode_enabled():
        banner = "!" * 72
        logger.warning(
            "\n%s\nLOCAL_DEMO_MODE=true: well-known demo API tokens are ENABLED.\n"
            "Do NOT run this configuration on a network-reachable host.\n%s",
            banner,
            banner,
        )


def _configured_tokens() -> dict[str, Identity]:
    raw = os.getenv("AGENT_API_TOKENS", "").strip()
    tokens: dict[str, Identity] = {}
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("AGENT_API_TOKENS must be a JSON object") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("AGENT_API_TOKENS must be a JSON object")
        for token, spec in parsed.items():
            if not isinstance(spec, dict) or not str(spec.get("user", "")).strip():
                raise RuntimeError("Each AGENT_API_TOKENS entry needs a 'user'")
            roles = spec.get("roles", [])
            if not isinstance(roles, list):
                raise RuntimeError("AGENT_API_TOKENS 'roles' must be a list")
            tokens[str(token)] = Identity(
                str(spec["user"]).strip(), frozenset(str(r) for r in roles)
            )
    return tokens


def _extract_token(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    api_key = request.headers.get("x-api-key", "").strip()
    return api_key or None


def _lookup(token: str, table: dict[str, Identity]) -> Identity | None:
    match: Identity | None = None
    for candidate, identity in table.items():
        # Compare against every entry to avoid early-exit timing differences.
        if hmac.compare_digest(candidate.encode(), token.encode()):
            match = identity
    return match


def authenticate(request: Request) -> Identity:
    token = _extract_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Missing API token")
    identity = _lookup(token, _configured_tokens())
    if identity is None and demo_mode_enabled():
        demo = {
            key: Identity(str(v["user"]), frozenset(v["roles"]), demo=True)  # type: ignore[arg-type]
            for key, v in DEMO_TOKENS.items()
        }
        identity = _lookup(token, demo)
        if identity is not None:
            host = request.client.host if request.client else ""
            if host not in LOOPBACK_HOSTS:
                raise HTTPException(
                    status_code=403, detail="Demo tokens are accepted from loopback only"
                )
    if identity is None:
        raise HTTPException(status_code=401, detail="Invalid API token")
    return identity
