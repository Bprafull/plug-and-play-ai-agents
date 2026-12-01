from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.ap_invoice import prompts, tools


def test_prompt_schemas_preserve_unknown_values_as_null() -> None:
    assert prompts.PROMPT_VERSION == "ap_v1.0"
    assert "Intake Agent" in prompts.INTAKE_SYSTEM_PROMPT
    assert "Policy & ERP Agent" in prompts.POLICY_ERP_SYSTEM_PROMPT
    assert "Critic Agent" in prompts.CRITIC_SYSTEM_PROMPT

    intake = prompts.IntakeOutput()
    policy = prompts.PolicyCheckOutput()
    critic = prompts.CriticVerdict()

    assert intake.model_dump()["invoice_id"] is None
    assert intake.model_dump()["po_number"] is None
    assert intake.model_dump()["amount"] is None
    assert json.loads(intake.model_dump_json())["po_number"] is None
    assert policy.model_dump()["invoice_id"] is None
    assert policy.model_dump()["po_number"] is None
    assert policy.model_dump()["amount"] is None
    assert critic.model_dump()["approved"] is None
    with pytest.raises(ValidationError):
        prompts.IntakeOutput(amount="18500")


def test_erp_tools_seed_records_and_enforce_payout_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = tmp_path / "ap_erp.db"
    monkeypatch.setattr(tools, "DB_PATH", database_path)
    tools.initialize_database()

    po = tools.lookup_po("PO-4421")
    assert po["found"] is True
    assert po["vendor_name"] == "CloudScale Systems"
    assert po["amount"] == 18500.0
    assert po["status"] == "OPEN"

    duplicate = tools.check_duplicate_invoice("INV-9001")
    assert duplicate["duplicate"] is True
    assert duplicate["status"] == "PAID"

    assert tools.get_vendor_status("CloudScale Systems")["status"] == "APPROVED"
    assert (
        tools.get_vendor_status("Apex Shadow Logistics")["status"] == "UNVERIFIED"
    )

    first = tools.stage_payout(
        "INV-4421",
        "CloudScale Systems",
        18500.0,
        "payout-inv-4421",
    )
    second = tools.stage_payout(
        "INV-4421",
        "CloudScale Systems",
        18500.0,
        "payout-inv-4421",
    )

    assert first["status"] == "staged"
    assert second["status"] == "already_staged"
    assert second["payout_id"] == first["payout_id"]
    with sqlite3.connect(database_path) as connection:
        counts = {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("purchase_orders", "historical_invoices", "vendor_master")
        }
        staged_count = connection.execute(
            "SELECT COUNT(*) FROM staged_payouts WHERE idempotency_key = ?",
            ("payout-inv-4421",),
        ).fetchone()[0]
    assert counts == {
        "purchase_orders": 8,
        "historical_invoices": 6,
        "vendor_master": 5,
    }
    assert staged_count == 1
