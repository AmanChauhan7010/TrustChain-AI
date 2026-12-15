"""Missing Information Detector.

Strictly enforces independent verification: an invoice claiming a Purchase Order ID or
Vendor ID without an independently verified Purchase Order / Vendor document is flagged
as missing/unverified evidence and never auto-approved or treated as fraud.
"""

from __future__ import annotations

from datetime import datetime

from backend.app.schemas import (
    CaseBundle,
    EvidenceObject,
    MissingInfoItem,
    PolicyRule,
    VerificationStatus,
)


class MissingInformationDetector:
    """Identifies missing, unverified, or outdated evidence required for reliable decisions."""

    def detect(
        self,
        case: CaseBundle,
        evidence_objects: list[EvidenceObject],
        active_policies: list[PolicyRule],
    ) -> tuple[list[MissingInfoItem], float]:
        """Return (missing_items, evidence_completeness_score in [0, 1])."""
        missing: list[MissingInfoItem] = []

        total_required_slots = 6
        satisfied_slots = 0

        if case.scenario_tag == "scanned_pdf_no_ocr":
            missing.append(
                MissingInfoItem(
                    field_name="scanned_document_ocr",
                    category="UNSUPPORTED_FORMAT",
                    required_by_policies=["POL-005", "POL-006"],
                    severity="HIGH",
                    explanation=(
                        "Uploaded PDF contains no extractable machine-readable text (likely scanned or image-only); "
                        "automated OCR is disabled, so evidence cannot be verified automatically."
                    ),
                    recommended_action="Upload a text-based PDF/TXT/JSON/CSV or conduct manual visual review of the scanned document.",
                )
            )

        # 1. Independent Purchase Order Verification (PO ID alone on invoice is NOT proof!)
        po_ok = (
            case.purchase_order is not None
            and case.purchase_order.is_independently_verified
            and case.purchase_order.approved_amount is not None
            and case.purchase_order.ordered_quantity is not None
            and case.purchase_order.authorized_vendor_id is not None
            and case.purchase_order.approval_timestamp is not None
            and case.purchase_order.purchase_order_status is not None
        )
        if po_ok:
            satisfied_slots += 1
        else:
            po_ref = case.invoice.purchase_order_id
            missing.append(
                MissingInfoItem(
                    field_name="purchase_order_verification",
                    category="MISSING_DOCUMENT" if case.purchase_order is None else "UNVERIFIED",
                    required_by_policies=["POL-002", "POL-005"],
                    severity="HIGH",
                    explanation=(
                        f"Invoice asserts PO '{po_ref}', but no independently verified Purchase Order record/document was provided."
                        if po_ref and case.purchase_order is None
                        else "Authorized Purchase Order document or approved amount is missing/unverified."
                    ),
                    recommended_action="Upload or link an independently verified Purchase Order record before approving payment.",
                )
            )

        # 2. Independent Delivery Receipt Verification (requires quantity, status, and damage_status)
        is_bpi = case.data_origin == "real_bpi2019"
        bpi_item_cat = str((case.process_context or {}).get("item_category") or "")
        gr_optional = is_bpi and bpi_item_cat in {"2-way match", "Consignment"}

        dlv_ok = (
            case.delivery_receipt is not None
            and case.delivery_receipt.is_independently_verified
            and case.delivery_receipt.delivered_quantity is not None
            and case.delivery_receipt.delivery_status is not None
            and case.delivery_receipt.damage_status is not None
        )
        if dlv_ok or gr_optional:
            satisfied_slots += 1
        else:
            missing.append(
                MissingInfoItem(
                    field_name="delivery_receipt_verification",
                    category="MISSING_DOCUMENT" if case.delivery_receipt is None else "UNVERIFIED",
                    required_by_policies=["POL-006", "POL-011"],
                    severity="HIGH",
                    explanation=(
                        "Delivery receipt is incomplete (missing status/damage inspection) or was not authenticated against an independent GRN ledger."
                        if case.delivery_receipt is not None
                        else "Delivery Receipt (GRN) is missing prior to invoice receipt; cannot confirm physical receipt of invoiced goods."
                    ),
                    recommended_action="Obtain an independently verified Goods Received Note (GRN) with quantity, status, and damage inspection.",
                )
            )

        # 3. Independent Vendor Registration Verification
        v_ok = (
            case.vendor is not None
            and case.vendor.is_independently_verified
            and case.vendor.vendor_id.upper() != "UNKNOWN"
            and case.vendor.registration_status is not None
        )
        if v_ok:
            satisfied_slots += 1
        else:
            missing.append(
                MissingInfoItem(
                    field_name="vendor_verification",
                    category="MISSING_DOCUMENT" if case.vendor is None else "UNVERIFIED",
                    required_by_policies=["POL-003", "POL-009"],
                    severity="HIGH",
                    explanation=(
                        f"Vendor identity '{case.invoice.vendor_id}' is unverified or missing from the Vendor Master registry."
                    ),
                    recommended_action="Verify vendor identity and active registration in the Vendor Master registry.",
                )
            )

        # 4. Bank verification check (schema-unsupported in BPI 2019 event logs -> non-blocking INFO note)
        if is_bpi and (case.vendor is None or case.vendor.verified_bank_account is None):
            satisfied_slots += 1
        elif case.vendor is not None and case.vendor.verified_bank_account is True:
            satisfied_slots += 1
        else:
            missing.append(
                MissingInfoItem(
                    field_name="vendor_verified_bank_account",
                    category="UNVERIFIED",
                    required_by_policies=["POL-007"],
                    severity="HIGH",
                    explanation="Vendor bank account verification is missing or unverified (not assumed valid or fraudulent).",
                    recommended_action="Complete independent treasury callback verification for vendor bank account.",
                )
            )

        # 5. Manager approval check & invoice header completeness
        if case.invoice.currency is None or case.invoice.item_count is None:
            missing.append(
                MissingInfoItem(
                    field_name="invoice_header_completeness",
                    category="MISSING_FIELD",
                    required_by_policies=["POL-006"],
                    severity="HIGH",
                    explanation="Invoice is missing required currency or item_count field (not defaulted).",
                    recommended_action="Confirm explicit invoice currency and line/item count before processing.",
                )
            )
        if case.manager_approval is not None and (
            case.manager_approval.manager_approval_present is None
            or not case.manager_approval.is_independently_verified
        ):
            missing.append(
                MissingInfoItem(
                    field_name="manager_approval_verification",
                    category="UNVERIFIED",
                    required_by_policies=["POL-001"],
                    severity="HIGH",
                    explanation="Manager approval document lacks explicit approval status or independent server authentication.",
                    recommended_action="Verify documented manager approval against authoritative approval ledger.",
                )
            )

        if case.invoice.invoice_amount > 50000.0:
            mgr_ok = bool(
                case.manager_approval
                and case.manager_approval.manager_approval_present is True
                and case.manager_approval.is_independently_verified
            )
            if mgr_ok:
                satisfied_slots += 1
            else:
                missing.append(
                    MissingInfoItem(
                        field_name="manager_approval_present",
                        category="MISSING_FIELD",
                        required_by_policies=["POL-001"],
                        severity="HIGH",
                        explanation=f"Invoice amount ({case.invoice.currency or 'Unspecified currency'} {case.invoice.invoice_amount:,.2f}) exceeds 50,000 threshold without verified manager approval.",
                        recommended_action="Route to designated procurement manager for documented approval sign-off.",
                    )
                )
        else:
            satisfied_slots += 1

        # 6. Outdated document check (PO > 180 days before invoice or status EXPIRED)
        po_fresh = True
        if case.purchase_order is not None:
            if case.purchase_order.purchase_order_status == "EXPIRED":
                po_fresh = False
            elif case.purchase_order.approval_timestamp and case.invoice.invoice_date:
                try:
                    inv_dt = datetime.fromisoformat(case.invoice.invoice_date[:10])
                    po_dt = datetime.fromisoformat(case.purchase_order.approval_timestamp[:10])
                    if (inv_dt - po_dt).days > 180:
                        po_fresh = False
                except Exception:
                    pass
        if po_fresh:
            satisfied_slots += 1
        else:
            missing.append(
                MissingInfoItem(
                    field_name="purchase_order_validity_window",
                    category="OUTDATED",
                    required_by_policies=["POL-008"],
                    severity="MEDIUM",
                    explanation="Purchase Order is expired or older than 180 days relative to invoice date.",
                    recommended_action="Confirm PO renewal or issue updated purchase order authorization.",
                )
            )

        # Track secondary unverified extracted claims without duplicating primary alerts
        # (Once full 3-way PO + GRN + Vendor Master verification exists, invoice fields are corroborated)
        cross_verified = po_ok and dlv_ok and v_ok
        known_fields = {m.field_name for m in missing}
        for ev in evidence_objects:
            if ev.verification_status == VerificationStatus.UNVERIFIED and ev.field_name not in known_fields:
                if ev.field_name in {"executive_approval_present"} and case.invoice.invoice_amount <= 250000.0:
                    continue
                if ev.field_name in {"unstructured_claim_text", "unstructured_claimed_amount", "purchase_order_id", "delivery_claim_text", "inspection_claim_text"}:
                    continue
                if cross_verified and ev.source_type == "UPLOADED_INVOICE":
                    continue
                missing.append(
                    MissingInfoItem(
                        field_name=ev.field_name,
                        category="UNVERIFIED",
                        required_by_policies=[],
                        severity="LOW",
                        explanation=f"Evidence '{ev.field_name}' from {ev.source_name} is an extracted claim pending independent verification.",
                        recommended_action=f"Verify '{ev.field_name}' against authoritative enterprise records.",
                    )
                )
                known_fields.add(ev.field_name)

        completeness = round(max(0.0, min(1.0, satisfied_slots / total_required_slots)), 4)
        return missing, completeness
