"""Approval binding helpers.

An approval is only valid for the exact payload a reviewer saw. The HITL gate
publishes ``payload_sha256`` (SHA-256 over a canonical JSON encoding of the
staged payout arguments) inside its interrupt. The approver must echo that hash
back, and the graph recomputes it from checkpointed state before executing the
tool. Any change to the payload (amount, vendor, invoice id, idempotency key)
changes the hash and invalidates the approval.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from typing import Any


def canonical_payload(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def payload_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_payload(payload).encode("utf-8")).hexdigest()


def hashes_match(expected: str | None, supplied: Any) -> bool:
    if not isinstance(expected, str) or not isinstance(supplied, str):
        return False
    return hmac.compare_digest(expected.strip().lower(), supplied.strip().lower())
