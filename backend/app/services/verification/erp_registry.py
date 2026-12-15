"""Simulated Server-Side Trusted ERP Verification Registry (P0 Bypass & Partial Verification Prevention).

Note: The included CSV master tables (data/synthetic/vendors.csv, purchase_orders.csv,
delivery_receipts.csv, manager_approvals.csv) operate as a *simulated* authoritative
enterprise ERP registry for verification, contradiction checks, and evaluation.

Never trusts client-supplied `is_independently_verified=True`. Performs field-level
authentication against every available authoritative ERP attribute, prefers trusted
server-side values when discrepancies exist, preserves uploaded claim discrepancies as
contradictions, never marks unchecked/missing fields as independently verified, and never
fabricates ERP values that are absent from the authoritative master tables.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.core.config import get_settings
from backend.app.schemas import CaseBundle


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    s = str(val).strip()
    return s == "" or s.lower() == "nan"


def _values_match(client_val: Any, erp_val: Any, kind: str = "str") -> bool:
    if _is_missing(client_val) or _is_missing(erp_val):
        return False
    if kind == "float":
        try:
            return abs(float(client_val) - float(erp_val)) <= max(0.01, 0.001 * abs(float(erp_val)))
        except Exception:
            return False
    if kind == "int":
        try:
            return int(round(float(client_val))) == int(round(float(erp_val)))
        except Exception:
            return False
    if kind == "bool":
        return bool(client_val) is bool(erp_val)
    if kind == "date":
        return str(client_val).strip()[:10] == str(erp_val).strip()[:10]
    if kind == "timestamp":
        c_str = str(client_val).strip()
        e_str = str(erp_val).strip()
        return c_str == e_str or c_str[:19] == e_str[:19] or c_str[:10] == e_str[:10]
    if kind == "risk_list":
        try:
            erp_parsed = json.loads(erp_val) if isinstance(erp_val, str) else list(erp_val)
        except Exception:
            erp_parsed = []
        return sorted(str(x) for x in (client_val or [])) == sorted(str(x) for x in erp_parsed)
    return str(client_val).strip() == str(erp_val).strip()


class TrustedERPLedger:
    """Simulated authoritative enterprise registry verifying client submissions at field level."""

    def __init__(self, syn_dir: Path | None = None) -> None:
        self.settings = get_settings()
        self.syn_dir = syn_dir or self.settings.SYNTHETIC_DATA_DIR
        self._loaded = False
        self._vendors: dict[str, dict[str, Any]] = {}
        self._pos: dict[str, dict[str, Any]] = {}
        self._deliveries: dict[str, dict[str, Any]] = {}
        self._approvals: dict[str, dict[str, Any]] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        v_path = self.syn_dir / "vendors.csv"
        po_path = self.syn_dir / "purchase_orders.csv"
        dlv_path = self.syn_dir / "delivery_receipts.csv"
        apr_path = self.syn_dir / "manager_approvals.csv"
        if v_path.exists():
            for row in pd.read_csv(v_path).to_dict(orient="records"):
                self._vendors[str(row["vendor_id"])] = row
        if po_path.exists():
            for row in pd.read_csv(po_path).to_dict(orient="records"):
                self._pos[str(row["purchase_order_id"])] = row
        if dlv_path.exists():
            for row in pd.read_csv(dlv_path).to_dict(orient="records"):
                self._deliveries[str(row["delivery_id"])] = row
        if apr_path.exists():
            for row in pd.read_csv(apr_path).to_dict(orient="records"):
                self._approvals[str(row["invoice_id"])] = row
        bpi_master = self.settings.DATA_DIR / "bpi_2019" / "bpi2019_vendor_master.json"
        if bpi_master.exists():
            try:
                raw = json.loads(bpi_master.read_text(encoding="utf-8"))
                for vid, row in (raw.get("vendors") or {}).items():
                    self._vendors.setdefault(str(vid), dict(row))
                for poid, row in (raw.get("purchase_orders") or {}).items():
                    self._pos.setdefault(str(poid), dict(row))
                for _, row in (raw.get("delivery_receipts") or {}).items():
                    did = str(row.get("delivery_id") or "")
                    if did:
                        self._deliveries.setdefault(did, dict(row))
            except Exception:
                pass
        self._loaded = True

    def sanitize_and_authenticate_client_bundle(self, case: CaseBundle) -> tuple[CaseBundle, dict[str, Any]]:
        """Strip client trust flags and authenticate every decision-relevant field against simulated ERP tables."""
        self._ensure_loaded()
        cloned = copy.deepcopy(case)
        cloned.workspace_type = "live"

        # 1. Unconditionally strip client-asserted trust flags and reset field-level metadata
        for sub in (cloned.vendor, cloned.purchase_order, cloned.delivery_receipt, cloned.manager_approval):
            if sub is not None:
                sub.is_independently_verified = False
                sub.verified_fields = {}
                sub.authoritative_values = {}

        # 2. Check cross-document relationship consistency
        conflicts = list(cloned.document_conflicts or [])
        seen_keys = {(str(c.get("field") or c.get("field_name")), str(c.get("doc_a_val")), str(c.get("doc_b_val"))) for c in conflicts}

        def add_conflict(field: str, a_id: str, a_val: Any, b_id: str, b_val: Any, msg: str) -> None:
            sig = (field, str(a_val), str(b_val))
            if sig in seen_keys:
                return
            seen_keys.add(sig)
            conflicts.append(
                {
                    "field": field,
                    "field_name": field,
                    "doc_a_id": a_id,
                    "doc_a_val": a_val,
                    "doc_b_id": b_id,
                    "doc_b_val": b_val,
                    "explanation": msg,
                }
            )

        inv = cloned.invoice
        po = cloned.purchase_order
        dlv = cloned.delivery_receipt
        v = cloned.vendor
        apr = cloned.manager_approval

        if po is not None and inv.purchase_order_id and po.purchase_order_id != inv.purchase_order_id:
            add_conflict(
                "purchase_order_id",
                inv.invoice_id,
                inv.purchase_order_id,
                po.purchase_order_id,
                po.purchase_order_id,
                f"Invoice references PO '{inv.purchase_order_id}', conflicting with attached PO '{po.purchase_order_id}'.",
            )
        if dlv is not None and dlv.purchase_order_id:
            if inv.purchase_order_id and dlv.purchase_order_id != inv.purchase_order_id:
                add_conflict(
                    "delivery_po_reference",
                    inv.invoice_id,
                    inv.purchase_order_id,
                    dlv.delivery_id,
                    dlv.purchase_order_id,
                    f"Delivery Receipt '{dlv.delivery_id}' references PO '{dlv.purchase_order_id}', conflicting with Invoice PO '{inv.purchase_order_id}'.",
                )
            if po is not None and dlv.purchase_order_id != po.purchase_order_id:
                add_conflict(
                    "delivery_po_reference",
                    po.purchase_order_id,
                    po.purchase_order_id,
                    dlv.delivery_id,
                    dlv.purchase_order_id,
                    f"Delivery Receipt '{dlv.delivery_id}' references PO '{dlv.purchase_order_id}', conflicting with PO '{po.purchase_order_id}'.",
                )
        if v is not None and inv.vendor_id and inv.vendor_id.upper() != "UNKNOWN" and v.vendor_id != inv.vendor_id:
            add_conflict(
                "vendor_id",
                inv.invoice_id,
                inv.vendor_id,
                v.vendor_id,
                v.vendor_id,
                f"Vendor record '{v.vendor_id}' conflicts with Invoice vendor '{inv.vendor_id}'.",
            )
        if apr is not None and apr.invoice_id and apr.invoice_id != inv.invoice_id:
            add_conflict(
                "approval_invoice_reference",
                inv.invoice_id,
                inv.invoice_id,
                apr.approval_id or "APPROVAL",
                apr.invoice_id,
                f"Approval record targets Invoice '{apr.invoice_id}', conflicting with Invoice '{inv.invoice_id}'.",
            )

        def _verify_record_fields(
            rec: Any,
            rec_id: str,
            erp_row: dict[str, Any],
            erp_label: str,
            field_specs: list[tuple[str, str, str]],
            extra_unchecked: tuple[str, ...] = (),
        ) -> tuple[bool, int]:
            """Authenticate each field in `field_specs`: (model_attr, erp_col, kind).

            Returns (all_present_matched_with_zero_mismatches, mismatch_count).
            """
            mismatches = 0
            for attr, erp_col, kind in field_specs:
                erp_raw = erp_row.get(erp_col)
                if _is_missing(erp_raw):
                    rec.verified_fields[attr] = False
                    continue

                if kind == "float":
                    erp_typed: Any = float(erp_raw)
                elif kind == "int":
                    erp_typed = int(round(float(erp_raw)))
                elif kind == "bool":
                    erp_typed = bool(erp_raw)
                elif kind == "risk_list":
                    try:
                        erp_typed = json.loads(erp_raw) if isinstance(erp_raw, str) else list(erp_raw)
                    except Exception:
                        erp_typed = []
                else:
                    erp_typed = str(erp_raw).strip()

                rec.authoritative_values[attr] = erp_typed
                client_val = getattr(rec, attr, None)
                if client_val is None or (kind == "risk_list" and client_val == [] and erp_typed == []):
                    if kind == "risk_list" and erp_typed == []:
                        rec.verified_fields[attr] = True
                    else:
                        rec.verified_fields[attr] = False
                    continue

                if _values_match(client_val, erp_typed, kind=kind):
                    rec.verified_fields[attr] = True
                    setattr(rec, attr, erp_typed)
                else:
                    mismatches += 1
                    rec.verified_fields[attr] = False
                    # Prefer authoritative server-side registry value while preserving conflict trace
                    setattr(rec, attr, erp_typed)
                    add_conflict(
                        f"{erp_label.lower()}_{attr}_mismatch",
                        rec_id,
                        client_val,
                        erp_label,
                        erp_typed,
                        f"Uploaded claim {attr}={client_val!r} on '{rec_id}' contradicts {erp_label} authoritative value {erp_typed!r}.",
                    )

            for unf in extra_unchecked:
                rec.verified_fields[unf] = False
            return mismatches == 0, mismatches

        erp_auth_details: dict[str, Any] = {
            "registry_mode": "SIMULATED_TRUSTED_ERP",
            "vendor_authenticated": False,
            "po_authenticated": False,
            "delivery_authenticated": False,
            "approval_authenticated": False,
        }

        # 3a. Vendor field-level verification
        if v is not None and v.vendor_id in self._vendors:
            erp_v = self._vendors[v.vendor_id]
            v_specs = [
                ("vendor_name", "vendor_name", "str"),
                ("registration_status", "registration_status", "str"),
                ("vendor_age_days", "vendor_age_days", "int"),
                ("historical_transaction_count", "historical_transaction_count", "int"),
                ("historical_dispute_rate", "historical_dispute_rate", "float"),
                ("historical_invalid_invoice_rate", "historical_invalid_invoice_rate", "float"),
                ("average_invoice_amount", "average_invoice_amount", "float"),
                ("verified_bank_account", "verified_bank_account", "bool"),
                ("registered_bank_account", "registered_bank_account", "str"),
                ("vendor_risk_indicators", "vendor_risk_indicators", "risk_list"),
            ]
            no_mismatch, _ = _verify_record_fields(v, v.vendor_id, erp_v, "ERP_VENDOR_MASTER", v_specs)
            is_bpi_vendor = v.vendor_id.startswith("vendorID_") or cloned.data_origin == "real_bpi2019"
            required_v = (
                (
                    "registration_status",
                    "vendor_age_days",
                    "historical_transaction_count",
                    "historical_dispute_rate",
                    "historical_invalid_invoice_rate",
                    "average_invoice_amount",
                )
                if is_bpi_vendor and _is_missing(erp_v.get("verified_bank_account"))
                else (
                    "registration_status",
                    "verified_bank_account",
                    "registered_bank_account",
                    "vendor_age_days",
                    "historical_transaction_count",
                    "historical_dispute_rate",
                    "historical_invalid_invoice_rate",
                    "average_invoice_amount",
                )
            )
            if no_mismatch and all(v.verified_fields.get(k) is True for k in required_v):
                v.is_independently_verified = True
                erp_auth_details["vendor_authenticated"] = True

        # 3b. Purchase Order field-level verification
        if po is not None and po.purchase_order_id in self._pos:
            erp_po = self._pos[po.purchase_order_id]
            po_specs = [
                ("purchase_order_status", "purchase_order_status", "str"),
                ("approved_amount", "approved_amount", "float"),
                ("ordered_quantity", "ordered_quantity", "int"),
                ("authorized_vendor_id", "authorized_vendor_id", "str"),
                ("approval_timestamp", "approval_timestamp", "timestamp"),
            ]
            no_mismatch, _ = _verify_record_fields(
                po,
                po.purchase_order_id,
                erp_po,
                "ERP_PO_LEDGER",
                po_specs,
                extra_unchecked=("currency", "line_items", "po_text"),
            )
            required_po = (
                "purchase_order_status",
                "approved_amount",
                "ordered_quantity",
                "authorized_vendor_id",
                "approval_timestamp",
            )
            if no_mismatch and all(po.verified_fields.get(k) is True for k in required_po):
                po.is_independently_verified = True
                erp_auth_details["po_authenticated"] = True

        # 3c. Delivery Receipt field-level verification
        if dlv is not None and dlv.delivery_id in self._deliveries:
            erp_dlv = self._deliveries[dlv.delivery_id]
            dlv_specs = [
                ("purchase_order_id", "purchase_order_id", "str"),
                ("delivered_quantity", "delivered_quantity", "int"),
                ("delivery_status", "delivery_status", "str"),
                ("delivery_date", "delivery_date", "date"),
                ("damage_status", "damage_status", "str"),
                ("delivery_notes", "delivery_notes", "str"),
                ("inspection_notes", "inspection_notes", "str"),
            ]
            no_mismatch, _ = _verify_record_fields(
                dlv,
                dlv.delivery_id,
                erp_dlv,
                "ERP_GRN_LEDGER",
                dlv_specs,
                extra_unchecked=("line_items",),
            )
            required_dlv = (
                "purchase_order_id",
                "delivered_quantity",
                "delivery_status",
                "delivery_date",
                "damage_status",
            )
            if no_mismatch and all(dlv.verified_fields.get(k) is True for k in required_dlv):
                dlv.is_independently_verified = True
                erp_auth_details["delivery_authenticated"] = True

        # 3d. Manager & Executive Approval field-level verification
        if apr is not None and inv.invoice_id in self._approvals:
            erp_apr = self._approvals[inv.invoice_id]
            apr_specs = [
                ("approval_id", "approval_id", "str"),
                ("invoice_id", "invoice_id", "str"),
                ("manager_approval_present", "manager_approval_present", "bool"),
                ("executive_approval_present", "executive_approval_present", "bool"),
                ("approver_role", "approver_role", "str"),
                ("approval_timestamp", "approval_timestamp", "timestamp"),
            ]
            no_mismatch, _ = _verify_record_fields(
                apr,
                apr.approval_id or inv.invoice_id,
                erp_apr,
                "ERP_APPROVAL_LEDGER",
                apr_specs,
                extra_unchecked=("approval_notes",),
            )
            required_apr = ("invoice_id", "manager_approval_present", "executive_approval_present")
            if no_mismatch and all(apr.verified_fields.get(k) is True for k in required_apr):
                apr.is_independently_verified = True
                erp_auth_details["approval_authenticated"] = True

        cloned.document_conflicts = conflicts
        consistency_status = "CONFLICTING" if conflicts else ("CONSISTENT" if (po and dlv and v) else "INCOMPLETE")
        return cloned, {
            "document_consistency_status": consistency_status,
            "erp_authenticated": erp_auth_details,
        }
