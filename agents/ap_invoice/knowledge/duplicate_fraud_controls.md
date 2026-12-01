---
doc_id: duplicate_fraud_controls
role_visibility: clerk
effective_date: "2026-01-15"
---

# Duplicate and Fraud Controls

## Duplicate screening

Before staging an invoice, compare it with open, paid, rejected, and recently
voided invoices. Normalize supplier identity, invoice number, currency, and
amount when searching so differences in spacing or punctuation do not conceal
a duplicate.

Treat a repeated invoice number from the same supplier as a potential
duplicate even when the amount or invoice date differs. Do not delete, merge,
or override a possible match. Place the invoice on hold and ask a reviewer to
resolve it.

## Fraud indicators

Escalate unexpected bank-detail changes, urgency combined with secrecy,
unusual payment destinations, mismatched supplier names, altered remittance
instructions, and requests to split payments to avoid approval limits.

Verify changes through an independently sourced contact method and retain the
verification outcome without copying full account numbers into the case notes.
An email reply or a successful invoice match alone is not sufficient
verification for a bank-detail change.

## Clerk response

When a control triggers, stop payout staging, preserve the original invoice
and supporting records, record the control that fired, and route the case to a
finance manager. Clerks cannot clear fraud holds or grant policy exceptions.
