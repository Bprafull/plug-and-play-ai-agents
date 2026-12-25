from __future__ import annotations

import math
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "ap_erp.db"

_INITIALIZATION_LOCK = threading.Lock()

_PURCHASE_ORDERS = (
    ("PO-4421", "CloudScale Systems", 18500.00, "USD", "OPEN"),
    ("PO-4422", "Northwind Office Supply", 2475.50, "USD", "OPEN"),
    ("PO-4423", "Apex Shadow Logistics", 9800.00, "USD", "OPEN"),
    ("PO-4424", "Contoso Data Services", 12750.00, "USD", "CLOSED"),
    ("PO-4425", "Fabrikam Cloud Hosting", 4200.00, "USD", "OPEN"),
    ("PO-4426", "Alpine Paper Co", 850.00, "USD", "OPEN"),
    ("PO-4427", "CloudScale Systems", 6200.00, "USD", "OPEN"),
    ("PO-4428", "Contoso Data Services", 11350.00, "USD", "OPEN"),
)

_HISTORICAL_INVOICES = (
    ("INV-9001", "Acme Corp", 2200.00, "USD", None, "PAID"),
    ("INV-9002", "Northwind Office Supply", 2475.50, "USD", "PO-4422", "PAID"),
    ("INV-9003", "CloudScale Systems", 6200.00, "USD", "PO-4427", "PAID"),
    ("INV-9004", "Apex Shadow Logistics", 9800.00, "USD", "PO-4423", "ON_HOLD"),
    ("INV-9005", "Contoso Data Services", 12750.00, "USD", "PO-4424", "PAID"),
    ("INV-9006", "Alpine Paper Co", 850.00, "USD", "PO-4426", "REJECTED"),
)

_VENDORS = (
    ("CloudScale Systems", "APPROVED"),
    ("Apex Shadow Logistics", "UNVERIFIED"),
    ("Northwind Office Supply", "APPROVED"),
    ("Contoso Data Services", "APPROVED"),
    ("Alpine Paper Co", "APPROVED"),
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS purchase_orders (
    po_number TEXT PRIMARY KEY,
    vendor_name TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0),
    currency TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS historical_invoices (
    invoice_id TEXT PRIMARY KEY,
    vendor_name TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0),
    currency TEXT NOT NULL,
    po_number TEXT,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vendor_master (
    vendor_name TEXT PRIMARY KEY COLLATE NOCASE,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS staged_payouts (
    payout_id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_id TEXT NOT NULL,
    vendor_name TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount > 0),
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def initialize_database(db_path: str | Path | None = None) -> Path:
    """Create and seed the local ERP database if the file is absent."""
    database_path = Path(db_path) if db_path is not None else Path(DB_PATH)
    database_path = database_path.resolve()
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with _INITIALIZATION_LOCK:
        if database_path.exists():
            return database_path

        with closing(sqlite3.connect(database_path, timeout=15)) as raw, raw as connection:
            connection.executescript(_SCHEMA)
            connection.executemany(
                """
                INSERT OR IGNORE INTO purchase_orders
                    (po_number, vendor_name, amount, currency, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                _PURCHASE_ORDERS,
            )
            connection.executemany(
                """
                INSERT OR IGNORE INTO historical_invoices
                    (invoice_id, vendor_name, amount, currency, po_number, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                _HISTORICAL_INVOICES,
            )
            connection.executemany(
                """
                INSERT OR IGNORE INTO vendor_master (vendor_name, status)
                VALUES (?, ?)
                """,
                _VENDORS,
            )
    return database_path


def lookup_po(po_number: str) -> dict[str, Any]:
    po_number = _required_text(po_number, "po_number")
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT po_number, vendor_name, amount, currency, status
            FROM purchase_orders
            WHERE po_number = ? COLLATE NOCASE
            """,
            (po_number,),
        ).fetchone()
    if row is None:
        return {"found": False, "po_number": po_number, "status": "NOT_FOUND"}
    return {
        "found": True,
        "po_number": row[0],
        "vendor_name": row[1],
        "amount": row[2],
        "currency": row[3],
        "status": row[4],
    }


def check_duplicate_invoice(invoice_id: str) -> dict[str, Any]:
    invoice_id = _required_text(invoice_id, "invoice_id")
    with _connect() as connection:
        historical = connection.execute(
            """
            SELECT invoice_id, vendor_name, amount, currency, po_number, status
            FROM historical_invoices
            WHERE invoice_id = ? COLLATE NOCASE
            """,
            (invoice_id,),
        ).fetchone()
        staged = None
        if historical is None:
            staged = connection.execute(
                """
                SELECT invoice_id, vendor_name, amount, 'USD', NULL, status
                FROM staged_payouts
                WHERE invoice_id = ? COLLATE NOCASE
                ORDER BY payout_id
                LIMIT 1
                """,
                (invoice_id,),
            ).fetchone()

    row = historical or staged
    if row is None:
        return {
            "duplicate": False,
            "invoice_id": invoice_id,
            "status": "NOT_FOUND",
        }
    return {
        "duplicate": True,
        "alert": "duplicate_invoice",
        "invoice_id": row[0],
        "vendor_name": row[1],
        "amount": row[2],
        "currency": row[3],
        "po_number": row[4],
        "status": row[5],
    }


def get_vendor_status(vendor_name: str) -> dict[str, Any]:
    vendor_name = _required_text(vendor_name, "vendor_name")
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT vendor_name, status
            FROM vendor_master
            WHERE vendor_name = ? COLLATE NOCASE
            """,
            (vendor_name,),
        ).fetchone()
    if row is None:
        return {
            "found": False,
            "vendor_name": vendor_name,
            "status": "NOT_FOUND",
        }
    return {"found": True, "vendor_name": row[0], "status": row[1]}


def stage_payout(
    invoice_id: str,
    vendor_name: str,
    amount: float,
    idempotency_key: str,
) -> dict[str, Any]:
    invoice_id = _required_text(invoice_id, "invoice_id")
    vendor_name = _required_text(vendor_name, "vendor_name")
    idempotency_key = _required_text(idempotency_key, "idempotency_key")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ValueError("amount must be a positive finite number")
    amount = float(amount)
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError("amount must be a positive finite number")

    with closing(sqlite3.connect(DB_PATH, timeout=15)) as raw, raw as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            """
            SELECT payout_id, invoice_id, vendor_name, amount, status, created_at
            FROM staged_payouts
            WHERE idempotency_key = ?
            """,
            (idempotency_key,),
        ).fetchone()
        if existing is not None:
            result = {
                "status": "already_staged",
                "payout_id": existing[0],
                "invoice_id": existing[1],
                "vendor_name": existing[2],
                "amount": existing[3],
                "idempotency_key": idempotency_key,
                "created_at": existing[5],
                "request_matches": (
                    existing[1].casefold() == invoice_id.casefold()
                    and existing[2].casefold() == vendor_name.casefold()
                    and math.isclose(existing[3], amount)
                ),
            }
        else:
            created_at = datetime.now(timezone.utc).isoformat()
            cursor = connection.execute(
                """
                INSERT INTO staged_payouts
                    (invoice_id, vendor_name, amount, idempotency_key, status, created_at)
                VALUES (?, ?, ?, ?, 'STAGED', ?)
                """,
                (invoice_id, vendor_name, amount, idempotency_key, created_at),
            )
            result = {
                "status": "staged",
                "payout_id": cursor.lastrowid,
                "invoice_id": invoice_id,
                "vendor_name": vendor_name,
                "amount": amount,
                "idempotency_key": idempotency_key,
                "created_at": created_at,
            }
    return result


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    # sqlite3's own context manager commits/rolls back but never closes the
    # connection; close explicitly so file handles are not leaked.
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _required_text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


initialize_database()
