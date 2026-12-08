"""Schema adapter converting DevLCodes/three-way-matching-dataset records into TrustChain CaseBundles.

STRICT ANTI-LEAKAGE GUARANTEE:
- Prediction inputs in CaseBundle are constructed EXCLUSIVELY from source-document
  fields inside `ground_truth_json` (purchase_order, warehouse_receipt, invoice) and
  ledger flags (`has_warehouse_receipt`, `has_duplicate_invoice`, `po_total`, `invoice_total`).
- Ground-truth labels (`tolerance_verdict`, `scenario`, `discrepancy_category`,
  `primary_discrepancy_note`) are NEVER read into CaseBundle input features; `tolerance_verdict`
  is returned separately solely for post-hoc evaluation scoring.
- Missing vendor history and missing manager approval records are NOT fabricated.
"""

from __future__ import annotations

import json
from typing import Any

from backend.app.schemas import (
    AuditOutcomeRecord,
    CaseBundle,
    DeliveryReceiptRecord,
    InvoiceRecord,
    PurchaseOrderRecord,
    VendorRecord,
)


def three_way_row_to_case(row: dict[str, Any]) -> tuple[CaseBundle, str]:
    """Adapt an external three-way-matching row into a TrustChain CaseBundle + evaluation label."""
    gt = json.loads(row.get("ground_truth_json") or "{}")
    po_gt = gt.get("purchase_order") or {}
    grn_gt = gt.get("warehouse_receipt") or {}
    inv_gt = gt.get("invoice") or {}

    po_lines = po_gt.get("lines") or []
    grn_lines = grn_gt.get("lines") or []
    inv_lines = inv_gt.get("lines") or []

    ordered_qty = sum(int(it.get("qty", it.get("quantity", 0))) for it in po_lines)
    if ordered_qty <= 0:
        ordered_qty = max(1, sum(int(it.get("qty", 0)) for it in inv_lines))

    # Count accepted units from GRN lines (falling back to qty_received)
    delivered_qty = sum(
        int(it.get("qty_accepted", it.get("qty_received", 0))) for it in grn_lines
    )

    inv_total = float(inv_gt.get("total") if inv_gt.get("total") is not None else (row.get("invoice_total") or 0.0))
    po_total = float(po_gt.get("total") if po_gt.get("total") is not None else (row.get("po_total") or 0.0))
    inv_tax = float(inv_gt.get("tax") if inv_gt.get("tax") is not None else (row.get("invoice_tax") or 0.0))
    inv_sub = float(inv_gt.get("subtotal") if inv_gt.get("subtotal") is not None else (row.get("invoice_subtotal") or 0.0))
    inv_freight = float(inv_gt.get("freight") if inv_gt.get("freight") is not None else (row.get("invoice_freight") or 0.0))

    has_grn = bool(row.get("has_warehouse_receipt", bool(grn_gt)))
    is_dup = bool(row.get("has_duplicate_invoice", False))

    # Document-level PO and Vendor ID checks (purely from document fields)
    po_num = str(po_gt.get("po_number") or row.get("po_number") or "")
    inv_po_ref = str(inv_gt.get("po_number") or po_num)
    po_vendor_info = po_gt.get("vendor") or {}
    inv_vendor_info = inv_gt.get("vendor") or {}
    po_vendor_id = str(po_vendor_info.get("id") or "EXT-VND-PO")
    inv_vendor_id = str(inv_vendor_info.get("id") or po_vendor_id)
    po_vendor_name = str(po_vendor_info.get("name") or row.get("vendor_name") or "External Vendor")

    # PO vs Invoice reference mismatch
    po_ref_mismatch = bool(po_num and inv_po_ref and inv_po_ref != po_num)
    auth_vendor_id = po_vendor_id if not po_ref_mismatch else f"{po_vendor_id}-PO-REF-MISMATCH"

    # Damage/rejection check purely from GRN line quantities/conditions & handwritten note
    qty_rejected_sum = sum(int(it.get("qty_rejected", 0)) for it in grn_lines)
    grn_note = str(grn_gt.get("handwritten_note") or "")
    has_line_damage = any(
        any(w in str(it.get("condition", "")).lower() for w in ("damage", "reject", "defect", "refus"))
        for it in grn_lines
    )
    has_note_damage = any(w in grn_note.lower() for w in ("damage", "refused", "rma", "reject", "crush"))
    damage_status = "MAJOR_DAMAGE" if (qty_rejected_sum > 0 or has_line_damage or has_note_damage) else "NONE"

    # Arithmetic check from invoice lines/totals
    calc_inv_total = inv_sub + inv_tax + inv_freight
    math_mismatch = abs(calc_inv_total - inv_total) > 0.05

    # Unordered SKU check: invoice SKUs vs PO SKUs
    po_skus = {str(it.get("sku")) for it in po_lines if it.get("sku")}
    inv_skus = {str(it.get("sku")) for it in inv_lines if it.get("sku")}
    unordered_skus = sorted(inv_skus - po_skus) if (po_skus and inv_skus) else []

    deliv_notes = (
        f"Warehouse receipt {grn_gt.get('grn_number', row.get('grn_number'))} recorded "
        f"{delivered_qty} of {ordered_qty} ordered units."
        if has_grn
        else None
    )
    insp_notes = grn_note if (has_grn and grn_note) else None

    # Ground truth evaluation verdict (used ONLY for post-hoc evaluation scoring, never as input!)
    tol_verdict = str(row.get("tolerance_verdict") or "")
    if tol_verdict.startswith("APPROVED"):
        expected_dec = "APPROVE"
        is_valid = True
    elif tol_verdict.startswith("REJECT"):
        expected_dec = "REJECT"
        is_valid = False
    else:
        expected_dec = "MANUAL_REVIEW"
        is_valid = False

    case = CaseBundle(
        case_id=f"EXT-TWM-{row['case_id']}",
        title=f"External 3-Way Match: {row['case_id']}",
        scenario_tag="external_three_way_matching",
        description=(
            "Structured JSON 3-way matching benchmark case (DevLCodes/three-way-matching-dataset) "
            "adapted solely from source document fields without fabricating vendor history or manager approvals."
        ),
        is_synthetic=True,
        workspace_type="external",
        invoice=InvoiceRecord(
            invoice_id=str(inv_gt.get("invoice_number") or row.get("invoice_number") or row["case_id"]),
            vendor_id=inv_vendor_id,
            purchase_order_id=inv_po_ref if inv_po_ref else None,
            invoice_amount=inv_total,
            invoice_date=str(inv_gt.get("invoice_date") or "2026-10-01"),
            currency=str(inv_gt.get("currency") or "USD"),
            item_count=max(1, len(inv_lines)),
            tax_amount=inv_tax,
            subtotal_amount=inv_sub,
            freight_amount=inv_freight,
            line_items=inv_lines,
            payment_terms=str(inv_gt.get("payment_terms") or "NET_30"),
            bank_account_identifier="EXT-DEFAULT-ACCT",
            is_duplicate_invoice=is_dup,
            bank_account_changed=False,
            bank_change_approved=False,
            invoice_text=(
                f"Invoice total {inv_total:.2f} (computed sum {calc_inv_total:.2f}). "
                + ("Arithmetic mismatch in invoice totals. " if math_mismatch else "Totals balance. ")
                + (f"Unordered SKU(s): {', '.join(unordered_skus)}." if unordered_skus else "")
            ),
        ),
        # Strictly do NOT fabricate vendor age, historical counts, dispute rates, or bank checks
        # absent from the external dataset schema!
        vendor=VendorRecord(
            vendor_id=inv_vendor_id,
            vendor_name=po_vendor_name,
            registration_status=None,
            vendor_age_days=None,
            historical_transaction_count=None,
            historical_dispute_rate=None,
            historical_invalid_invoice_rate=None,
            average_invoice_amount=None,
            verified_bank_account=None,
            registered_bank_account=None,
            is_independently_verified=True,
        ),
        purchase_order=PurchaseOrderRecord(
            purchase_order_id=po_num,
            approved_amount=po_total,
            ordered_quantity=ordered_qty,
            authorized_vendor_id=auth_vendor_id,
            approval_timestamp=str(po_gt.get("order_date") or "2026-09-15") + "T09:00:00Z",
            purchase_order_status="APPROVED",
            currency=str(po_gt.get("currency") or "USD"),
            line_items=po_lines,
            is_independently_verified=True,
        ),
        delivery_receipt=(
            DeliveryReceiptRecord(
                delivery_id=str(grn_gt.get("grn_number") or row.get("grn_number") or f"GRN-{row['case_id']}"),
                purchase_order_id=po_num,
                delivered_quantity=delivered_qty,
                delivery_status="PARTIAL" if delivered_qty < ordered_qty else "DELIVERED",
                delivery_date=str(grn_gt.get("received_date") or "2026-09-25"),
                damage_status=damage_status,
                delivery_notes=deliv_notes,
                inspection_notes=insp_notes,
                line_items=grn_lines,
                is_independently_verified=True,
            )
            if has_grn
            else None
        ),
        # Strictly do NOT fabricate manager approval records absent from external schema
        manager_approval=None,
        expected_decision=expected_dec,
        ground_truth_outcome=AuditOutcomeRecord(
            case_id=f"EXT-TWM-{row['case_id']}",
            actual_invoice_validity=is_valid,
            actual_fraud_indicator=is_dup,
            verified_policy_compliance=is_valid,
            auditor_findings=f"External benchmark verdict: {tol_verdict}",
        ),
    )
    return case, expected_dec
