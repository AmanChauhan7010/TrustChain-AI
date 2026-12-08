"""Deterministic Procurement Three-Way Matching & Accounting Verifier (Part A4).

Performs line-item, subtotal/tax/freight arithmetic, duplicate line, unordered SKU,
missing ordered items, accepted-vs-billed quantity, per-SKU unit-price variance, and
currency consistency checks using configurable tolerances without fabricating data.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from backend.app.schemas import (
    CaseBundle,
    ConflictSeverity,
    ContradictionFinding,
    EvidenceObject,
    ResolutionStatus,
)


@dataclass
class ThreeWayTolerances:
    abs_math_tol: float = 0.05
    price_variance_tol_pct: float = 0.02
    qty_overbill_tol_pct: float = 0.0
    total_variance_tol_pct: float = 0.03


class ProcurementThreeWayVerifier:
    """Verifies line-level and total-level accounting consistency across PO, GRN, and Invoice."""

    def __init__(self, tolerances: ThreeWayTolerances | None = None) -> None:
        self.tol = tolerances or ThreeWayTolerances()

    def verify(
        self,
        case: CaseBundle,
        evidence_objects: list[EvidenceObject],
        next_conflict_id: Any,
    ) -> tuple[list[ContradictionFinding], dict[str, Any]]:
        """Run procurement math & line-level 3-way checks. Returns (findings, summary)."""
        findings: list[ContradictionFinding] = []
        by_field = {e.field_name: e for e in evidence_objects}
        anchor_id = (
            by_field.get("invoice_amount").evidence_id
            if "invoice_amount" in by_field
            else (evidence_objects[0].evidence_id if evidence_objects else f"EV-{case.case_id}-001")
        )
        po_anchor_id = (
            by_field.get("po_approved_amount").evidence_id
            if "po_approved_amount" in by_field
            else anchor_id
        )
        dlv_anchor_id = (
            by_field.get("delivered_quantity").evidence_id
            if "delivered_quantity" in by_field
            else anchor_id
        )

        inv = case.invoice
        po = case.purchase_order
        dlv = case.delivery_receipt

        def add_finding(
            field_name: str,
            severity: ConflictSeverity,
            explanation: str,
            ev_a: str = anchor_id,
            ev_b: str | None = None,
            entity_id: str | None = None,
        ) -> None:
            findings.append(
                ContradictionFinding(
                    conflict_id=next_conflict_id(),
                    evidence_a_id=ev_a,
                    evidence_b_id=ev_b or ev_a,
                    conflict_type="DETERMINISTIC",
                    detection_layer="Layer1_ProcurementThreeWay",
                    severity=severity,
                    model_confidence=1.0,
                    explanation=explanation,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    entity_id=entity_id or inv.invoice_id,
                    field_name=field_name,
                )
            )

        # 1. Currency consistency check
        if po is not None and po.currency and inv.currency and po.currency.upper() != inv.currency.upper():
            add_finding(
                "currency_mismatch",
                ConflictSeverity.CRITICAL,
                f"Currency mismatch: invoice is billed in '{inv.currency}' while PO is denominated in '{po.currency}'.",
                anchor_id,
                po_anchor_id,
            )

        # 2. Invoice header arithmetic: subtotal + tax + freight == invoice_amount
        if inv.subtotal_amount is not None:
            tax_v = float(inv.tax_amount or 0.0)
            fr_v = float(inv.freight_amount or 0.0)
            expected_total = float(inv.subtotal_amount) + tax_v + fr_v
            if abs(expected_total - inv.invoice_amount) > max(self.tol.abs_math_tol, 0.002 * max(inv.invoice_amount, 1.0)):
                add_finding(
                    "invoice_math_error",
                    ConflictSeverity.CRITICAL,
                    (
                        f"Invoice header arithmetic error: subtotal ({inv.subtotal_amount:.2f}) + "
                        f"tax ({tax_v:.2f}) + freight ({fr_v:.2f}) = {expected_total:.2f}, "
                        f"which disagrees with billed total {inv.invoice_amount:.2f}."
                    ),
                )

        # 3. Invoice per-line arithmetic & line sum == subtotal
        inv_lines = inv.line_items or []
        if inv_lines:
            line_sum = 0.0
            for idx, ln in enumerate(inv_lines, start=1):
                q = ln.get("qty", ln.get("quantity"))
                up = ln.get("unit_price")
                lt = ln.get("line_total")
                if q is not None and up is not None and lt is not None:
                    calc_lt = float(q) * float(up)
                    if abs(calc_lt - float(lt)) > self.tol.abs_math_tol:
                        add_finding(
                            "invoice_line_math_error",
                            ConflictSeverity.CRITICAL,
                            (
                                f"Invoice line {idx} ({ln.get('sku', 'ITEM')}) arithmetic error: "
                                f"{q} x {up:.2f} = {calc_lt:.2f}, billed line_total = {float(lt):.2f}."
                            ),
                        )
                    line_sum += float(lt)
                elif lt is not None:
                    line_sum += float(lt)
            if inv.subtotal_amount is not None and line_sum > 0 and abs(line_sum - float(inv.subtotal_amount)) > self.tol.abs_math_tol:
                add_finding(
                    "invoice_subtotal_math_error",
                    ConflictSeverity.CRITICAL,
                    f"Invoice sum of line totals ({line_sum:.2f}) disagrees with subtotal ({float(inv.subtotal_amount):.2f}).",
                )

            # Duplicate SKU detection within invoice lines
            sku_counts = Counter(str(ln.get("sku")) for ln in inv_lines if ln.get("sku"))
            dup_skus = sorted(sku for sku, cnt in sku_counts.items() if cnt > 1)
            if dup_skus:
                add_finding(
                    "duplicate_line_item",
                    ConflictSeverity.HIGH,
                    f"Duplicate SKU entries detected on invoice lines: {', '.join(dup_skus)}.",
                )

        # 4. Line-level 3-way matching against PO & GRN lines
        po_lines = (po.line_items if po else []) or []
        dlv_lines = (dlv.line_items if dlv else []) or []

        po_by_sku: dict[str, dict[str, Any]] = {}
        for ln in po_lines:
            sku = str(ln.get("sku") or "")
            if not sku:
                continue
            cur = po_by_sku.setdefault(sku, {"qty": 0.0, "unit_price": float(ln.get("unit_price") or 0.0)})
            cur["qty"] += float(ln.get("qty", ln.get("quantity", 0)) or 0)

        grn_by_sku: dict[str, dict[str, Any]] = {}
        for ln in dlv_lines:
            sku = str(ln.get("sku") or "")
            if not sku:
                continue
            cur = grn_by_sku.setdefault(sku, {"qty_accepted": 0.0, "qty_rejected": 0.0})
            acc = ln.get("qty_accepted", ln.get("qty_received", 0)) or 0
            rej = ln.get("qty_rejected", 0) or 0
            cur["qty_accepted"] += float(acc)
            cur["qty_rejected"] += float(rej)

        inv_by_sku: dict[str, dict[str, Any]] = {}
        for ln in inv_lines:
            sku = str(ln.get("sku") or "")
            if not sku:
                continue
            cur = inv_by_sku.setdefault(sku, {"qty": 0.0, "unit_price": float(ln.get("unit_price") or 0.0)})
            cur["qty"] += float(ln.get("qty", ln.get("quantity", 0)) or 0)

        if po_by_sku and inv_by_sku:
            unordered = sorted(set(inv_by_sku.keys()) - set(po_by_sku.keys()))
            if unordered:
                add_finding(
                    "unordered_sku",
                    ConflictSeverity.HIGH,
                    f"Invoice bills SKU(s) not present on Purchase Order: {', '.join(unordered)}.",
                    anchor_id,
                    po_anchor_id,
                )

            missing_ordered = sorted(set(po_by_sku.keys()) - set(inv_by_sku.keys()))
            for sku, inv_info in inv_by_sku.items():
                if sku not in po_by_sku:
                    continue
                po_info = po_by_sku[sku]
                po_price = po_info["unit_price"]
                inv_price = inv_info["unit_price"]
                if po_price > 0 and abs(inv_price - po_price) / po_price > self.tol.price_variance_tol_pct:
                    pct = (inv_price - po_price) / po_price * 100.0
                    add_finding(
                        "per_sku_price_variance",
                        ConflictSeverity.HIGH,
                        (
                            f"SKU {sku} unit price {inv_price:.2f} deviates from PO price {po_price:.2f} "
                            f"by {pct:+.2f}% (> {self.tol.price_variance_tol_pct * 100:.1f}% tolerance)."
                        ),
                        anchor_id,
                        po_anchor_id,
                    )

                po_qty = po_info["qty"]
                inv_qty = inv_info["qty"]
                if inv_qty > po_qty * (1.0 + self.tol.qty_overbill_tol_pct) + 1e-6:
                    add_finding(
                        "per_sku_qty_over_po",
                        ConflictSeverity.HIGH,
                        f"SKU {sku} billed quantity ({inv_qty:g}) exceeds PO ordered quantity ({po_qty:g}).",
                        anchor_id,
                        po_anchor_id,
                    )
                if grn_by_sku:
                    acc_qty = grn_by_sku.get(sku, {}).get("qty_accepted", 0.0)
                    rej_qty = grn_by_sku.get(sku, {}).get("qty_rejected", 0.0)
                    if inv_qty > acc_qty * (1.0 + self.tol.qty_overbill_tol_pct) + 1e-6:
                        add_finding(
                            "per_sku_qty_over_grn",
                            ConflictSeverity.HIGH,
                            f"SKU {sku} billed quantity ({inv_qty:g}) exceeds GRN accepted quantity ({acc_qty:g}).",
                            anchor_id,
                            dlv_anchor_id,
                        )
                    if rej_qty > 0:
                        add_finding(
                            "grn_quality_rejection",
                            ConflictSeverity.HIGH,
                            f"SKU {sku} has {rej_qty:g} rejected/damaged unit(s) on Goods Received Note.",
                            dlv_anchor_id,
                            anchor_id,
                        )

            summary = {
                "checked": True,
                "missing_ordered_skus": missing_ordered,
                "findings_count": len(findings),
            }
        else:
            summary = {"checked": bool(inv_lines or inv.subtotal_amount is not None), "findings_count": len(findings)}

        return findings, summary
