---
doc_id: po_matching_rules
role_visibility: clerk
effective_date: "2026-01-15"
---

# Purchase-Order Matching Rules

## Match sequence

1. Match the supplier on the invoice to the supplier on the purchase order.
2. Match invoice lines to purchase-order lines by item or service description,
   quantity, unit price, and currency.
3. Confirm receipt evidence for the goods or completion evidence for services.
4. Compare the invoiced total with the approved order and receiving records.

Use a two-way match only when the purchase-order policy for that spend category
allows it. Goods normally require a three-way match including receipt evidence.

## Variances and missing orders

Do not silently edit an invoice or purchase order to force a match. Place the
invoice on hold if the supplier, currency, quantity, unit price, or total does
not agree with the approved documents. Record the exact variance and request
corrected documentation or an authorized review.

An invoice without a purchase-order number must not be staged as a routine
purchase-order payment. Route it to the manager-approved non-PO workflow and
include the business owner, cost center, receipt evidence, and reason a
purchase order was not raised.

Clerks may prepare a match result and stage a payout request, but staging does
not approve or release payment. Amounts above the configured approval
threshold require human approval before execution.
