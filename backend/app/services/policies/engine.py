"""Configurable Policy Validation Engine.

Loads enterprise policies from YAML, evaluates each rule against extracted evidence
and case context returning PASS / FAIL / UNKNOWN / NOT_APPLICABLE, supports live policy
updates with version tracking, and prevents LLM/ML override of mandatory rules.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from backend.app.core.config import get_settings
from backend.app.schemas import (
    CaseBundle,
    EvidenceObject,
    PolicyEvaluationResult,
    PolicyRule,
    PolicyStatus,
    PolicyUpdateRequest,
)


class PolicyValidationEngine:
    """Evaluates enterprise procurement policies from YAML configuration."""

    def __init__(self, policies_path: Path | None = None) -> None:
        self.settings = get_settings()
        self.policies_path = policies_path or self.settings.POLICIES_PATH
        self.config_version = "1.0.0"
        self.rules: list[PolicyRule] = []
        self.load_policies()

    def load_policies(self) -> None:
        raw = yaml.safe_load(self.policies_path.read_text(encoding="utf-8"))
        self.config_version = str(raw.get("version", "1.0.0"))
        self.rules = [PolicyRule(**p) for p in raw.get("policies", [])]

    def save_policies(self) -> None:
        # Bump patch version cleanly on modification
        parts = self.config_version.split(".")
        if len(parts) == 3 and parts[2].isdigit():
            parts[2] = str(int(parts[2]) + 1)
            self.config_version = ".".join(parts)
        payload = {
            "version": self.config_version,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "policies": [r.model_dump() for r in self.rules],
        }
        try:
            self.policies_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        except OSError:
            fallback_path = self.settings.RUNTIME_DATA_DIR / "policies.yaml"
            fallback_path.parent.mkdir(parents=True, exist_ok=True)
            fallback_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
            self.policies_path = fallback_path

    def get_active_policies(self) -> list[PolicyRule]:
        return [r for r in self.rules if r.active]

    def update_policy(self, policy_id: str, patch: PolicyUpdateRequest) -> PolicyRule:
        for idx, rule in enumerate(self.rules):
            if rule.policy_id == policy_id:
                data = rule.model_dump()
                update_data = patch.model_dump(exclude_none=True)
                cond = update_data.get("condition")
                if isinstance(cond, dict):
                    if "threshold" in cond:
                        val = float(cond["threshold"])
                        if val < 0:
                            raise ValueError("Policy numeric threshold must be non-negative (>= 0).")
                    if "max_relative_diff" in cond:
                        val = float(cond["max_relative_diff"])
                        if not (0.0 <= val <= 1.0):
                            raise ValueError("Policy max_relative_diff tolerance must be between 0.0 and 1.0.")
                    if "min_ratio" in cond:
                        val = float(cond["min_ratio"])
                        if not (0.0 <= val <= 1.0):
                            raise ValueError("Policy min_ratio must be between 0.0 and 1.0.")
                data.update(update_data)
                # Bump minor rule version
                vparts = str(data.get("version", "1.0")).split(".")
                if len(vparts) >= 2 and vparts[-1].isdigit():
                    vparts[-1] = str(int(vparts[-1]) + 1)
                    data["version"] = ".".join(vparts)
                updated = PolicyRule(**data)
                self.rules[idx] = updated
                self.save_policies()
                return updated
        raise KeyError(f"Policy '{policy_id}' not found.")

    def evaluate(
        self, case: CaseBundle, evidence_objects: list[EvidenceObject]
    ) -> list[PolicyEvaluationResult]:
        """Evaluate all active policies against case data and extracted evidence."""
        fields = self._build_field_map(case)
        ev_ids_by_field: dict[str, list[str]] = {}
        for ev in evidence_objects:
            ev_ids_by_field.setdefault(ev.field_name, []).append(ev.evidence_id)

        if case.scenario_tag == "scanned_pdf_no_ocr":
            return [
                PolicyEvaluationResult(
                    policy_id=rule.policy_id,
                    policy_name=rule.policy_name,
                    version=rule.version,
                    status=PolicyStatus.UNKNOWN,
                    severity=rule.severity,
                    is_hard_block=False,
                    recommended_action="MANUAL_REVIEW",
                    explanation="Uploaded PDF contains no extractable text (scanned/image-only without OCR); policy cannot be evaluated automatically.",
                    evidence_ids=[],
                    missing_fields=list(rule.required_evidence),
                )
                for rule in self.get_active_policies()
            ]

        is_bpi = case.data_origin == "real_bpi2019"
        bpi_item_cat = str((case.process_context or {}).get("item_category") or "")

        results: list[PolicyEvaluationResult] = []
        for rule in self.get_active_policies():
            ev_ids: list[str] = []
            missing: list[str] = []
            for req in rule.required_evidence:
                if req in ev_ids_by_field:
                    ev_ids.extend(ev_ids_by_field[req])
                if fields.get(req) is None:
                    missing.append(req)

            if is_bpi and rule.policy_id in {"POL-007", "POL-013"}:
                results.append(
                    PolicyEvaluationResult(
                        policy_id=rule.policy_id,
                        policy_name=rule.policy_name,
                        version=rule.version,
                        status=PolicyStatus.NOT_APPLICABLE,
                        severity=rule.severity,
                        is_hard_block=False,
                        recommended_action="PROCEED",
                        explanation=f"{rule.explanation} [Not applicable: field unavailable in BPI Challenge 2019 SAP event log schema — not fabricated.]",
                        evidence_ids=list(dict.fromkeys(ev_ids)),
                        missing_fields=[],
                    )
                )
                continue

            if is_bpi and rule.policy_id in {"POL-006", "POL-011"} and bpi_item_cat in {"2-way match", "Consignment"}:
                results.append(
                    PolicyEvaluationResult(
                        policy_id=rule.policy_id,
                        policy_name=rule.policy_name,
                        version=rule.version,
                        status=PolicyStatus.NOT_APPLICABLE,
                        severity=rule.severity,
                        is_hard_block=False,
                        recommended_action="PROCEED",
                        explanation=f"{rule.explanation} [Not applicable for SAP category '{bpi_item_cat}' — Goods Receipt not mandatory before IR.]",
                        evidence_ids=list(dict.fromkeys(ev_ids)),
                        missing_fields=[],
                    )
                )
                continue

            status, detail = self._evaluate_condition(rule.condition, fields, missing)
            # Independent-verification gate: a self-asserted PO ID without verified PO evidence
            # cannot satisfy POL-005 (Purchase Order Existence).
            if rule.policy_id == "POL-005" and status == PolicyStatus.PASS and missing:
                status = PolicyStatus.UNKNOWN
                detail = (
                    f"Invoice references '{fields.get('purchase_order_id')}', "
                    f"but independent PO verification fields ({', '.join(missing)}) are missing."
                )
            results.append(
                PolicyEvaluationResult(
                    policy_id=rule.policy_id,
                    policy_name=rule.policy_name,
                    version=rule.version,
                    status=status,
                    severity=rule.severity,
                    is_hard_block=rule.is_hard_block,
                    recommended_action=rule.recommended_action,
                    explanation=f"{rule.explanation} [{detail}]",
                    evidence_ids=list(dict.fromkeys(ev_ids)),
                    missing_fields=missing,
                )
            )
        return results

    @staticmethod
    def _build_field_map(case: CaseBundle) -> dict[str, Any]:
        inv = case.invoice
        v = case.vendor
        po = case.purchase_order
        dlv = case.delivery_receipt
        apr = case.manager_approval
        v_verified = v is not None and v.is_independently_verified
        po_verified = po is not None and po.is_independently_verified
        dlv_verified = dlv is not None and dlv.is_independently_verified
        return {
            "invoice_amount": inv.invoice_amount,
            "invoice_vendor_id": inv.vendor_id if inv.vendor_id.upper() != "UNKNOWN" else None,
            "purchase_order_id": inv.purchase_order_id,
            "invoice_date": inv.invoice_date,
            "item_count": inv.item_count,
            "tax_amount": inv.tax_amount,
            "is_duplicate_invoice": inv.is_duplicate_invoice,
            "bank_account_changed": inv.bank_account_changed,
            "bank_change_approved": inv.bank_change_approved,
            "vendor_registration_status": v.registration_status if v_verified else None,
            "vendor_verified_bank_account": v.verified_bank_account if v_verified else None,
            "po_approved_amount": po.approved_amount if po_verified else None,
            "ordered_quantity": po.ordered_quantity if po_verified else None,
            "po_authorized_vendor_id": po.authorized_vendor_id if po_verified else None,
            "po_approval_timestamp": po.approval_timestamp if po_verified else None,
            "purchase_order_status": po.purchase_order_status if po_verified else None,
            "delivered_quantity": dlv.delivered_quantity if dlv_verified else None,
            "damage_status": dlv.damage_status if dlv_verified else None,
            "manager_approval_present": (
                None
                if (apr is not None and apr.manager_approval_present is None)
                else (bool(apr.manager_approval_present) if (apr and apr.is_independently_verified) else False)
            ),
            "executive_approval_present": (
                None
                if (apr is not None and apr.executive_approval_present is None)
                else (bool(apr.executive_approval_present) if (apr and apr.is_independently_verified) else False)
            ),
        }

    @staticmethod
    def _evaluate_condition(
        cond: dict[str, Any], fields: dict[str, Any], missing: list[str]
    ) -> tuple[PolicyStatus, str]:
        ctype = cond.get("type")

        if ctype == "present":
            val = fields.get(cond["field"])
            if val is None or val == "":
                return PolicyStatus.FAIL, f"Field '{cond['field']}' is missing."
            return PolicyStatus.PASS, f"Field '{cond['field']}' present ({val})."

        if ctype == "threshold_requires_flag":
            val = fields.get(cond["field"])
            if val is None:
                return PolicyStatus.UNKNOWN, f"Field '{cond['field']}' unavailable."
            thresh = float(cond["threshold"])
            op = cond.get("operator", ">")
            triggered = (val > thresh) if op == ">" else (val >= thresh)
            if not triggered:
                return PolicyStatus.NOT_APPLICABLE, f"Amount {val:,.2f} <= {thresh:,.2f} threshold."
            flag_val = fields.get(cond["required_flag"])
            if flag_val is None:
                return PolicyStatus.UNKNOWN, f"Required flag '{cond['required_flag']}' unavailable."
            if bool(flag_val) == bool(cond["expected_flag"]):
                return PolicyStatus.PASS, f"Threshold exceeded ({val:,.2f} > {thresh:,.2f}) and approval verified."
            return PolicyStatus.FAIL, f"Threshold exceeded ({val:,.2f} > {thresh:,.2f}) without '{cond['required_flag']}'."

        if ctype == "relative_diff_max":
            a = fields.get(cond["field_a"])
            b = fields.get(cond["field_b"])
            if a is None or b is None:
                return PolicyStatus.UNKNOWN, f"Cannot compare '{cond['field_a']}' and '{cond['field_b']}' (missing)."
            if b <= 0:
                return PolicyStatus.FAIL, f"Denominator '{cond['field_b']}' is non-positive ({b})."
            diff = abs(float(a) - float(b)) / float(b)
            max_diff = float(cond["max_relative_diff"])
            if diff <= max_diff:
                return PolicyStatus.PASS, f"Relative difference {diff * 100:.2f}% <= {max_diff * 100:.1f}% tolerance."
            return PolicyStatus.FAIL, f"Relative difference {diff * 100:.2f}% exceeds {max_diff * 100:.1f}% tolerance."

        if ctype == "equals":
            val = fields.get(cond["field"])
            if val is None:
                return PolicyStatus.UNKNOWN, f"Field '{cond['field']}' unavailable."
            if val == cond["expected"]:
                return PolicyStatus.PASS, f"{cond['field']} == {val}."
            return PolicyStatus.FAIL, f"{cond['field']} is '{val}', expected '{cond['expected']}'."

        if ctype == "not_equals":
            val = fields.get(cond["field"])
            if val is None:
                return PolicyStatus.UNKNOWN, f"Field '{cond['field']}' unavailable."
            if val != cond["disallowed"]:
                return PolicyStatus.PASS, f"{cond['field']} is '{val}' (not {cond['disallowed']})."
            return PolicyStatus.FAIL, f"{cond['field']} is disallowed state '{val}'."

        if ctype == "ratio_min":
            num = fields.get(cond["numerator"])
            den = fields.get(cond["denominator"])
            if num is None or den is None:
                return PolicyStatus.UNKNOWN, f"Missing '{cond['numerator']}' or '{cond['denominator']}'."
            if den <= 0:
                return PolicyStatus.FAIL, f"Ordered quantity is non-positive ({den})."
            ratio = float(num) / float(den)
            min_r = float(cond["min_ratio"])
            if ratio >= min_r:
                return PolicyStatus.PASS, f"Delivery ratio {ratio * 100:.1f}% >= {min_r * 100:.1f}%."
            return PolicyStatus.FAIL, f"Partial delivery ratio {ratio * 100:.1f}% < {min_r * 100:.1f}%."

        if ctype == "bank_change_verified":
            changed = bool(fields.get(cond["changed_field"]))
            approved = bool(fields.get(cond["approved_field"]))
            verified = fields.get(cond["verified_field"])
            if verified is None:
                return PolicyStatus.UNKNOWN, "Vendor bank verification status unavailable."
            if changed and not approved:
                return PolicyStatus.FAIL, "Bank account modified without independent approval."
            if not bool(verified):
                return PolicyStatus.FAIL, "Vendor bank account is not verified in master registry."
            return PolicyStatus.PASS, "Bank account verified and no unapproved changes."

        if ctype == "fields_match":
            a = fields.get(cond["field_a"])
            b = fields.get(cond["field_b"])
            if a is None or b is None:
                return PolicyStatus.UNKNOWN, f"Missing '{cond['field_a']}' or '{cond['field_b']}'."
            if a == b:
                return PolicyStatus.PASS, f"{cond['field_a']} matches {cond['field_b']} ({a})."
            return PolicyStatus.FAIL, f"Mismatch: {cond['field_a']}='{a}' vs {cond['field_b']}='{b}'."

        if ctype == "date_not_before":
            later = fields.get(cond["later_field"])
            earlier = fields.get(cond["earlier_field"])
            if not later or not earlier:
                return PolicyStatus.UNKNOWN, "Dates unavailable for chronology check."
            try:
                from dateutil import parser as date_parser

                d_later = date_parser.parse(str(later)).date()
                d_earlier = date_parser.parse(str(earlier)).date()
                if d_later >= d_earlier:
                    return PolicyStatus.PASS, f"Invoice date ({d_later}) >= PO date ({d_earlier})."
                return PolicyStatus.FAIL, f"Invoice date ({d_later}) precedes PO date ({d_earlier})."
            except Exception:
                return PolicyStatus.UNKNOWN, "Unparseable date format."

        if ctype == "tax_ratio_range":
            tax = fields.get(cond["tax_field"])
            amt = fields.get(cond["amount_field"])
            if tax is None or amt is None or amt <= 0:
                return PolicyStatus.UNKNOWN, "Tax or invoice amount unavailable."
            ratio = float(tax) / float(amt)
            if float(cond["min_ratio"]) <= ratio <= float(cond["max_ratio"]):
                return PolicyStatus.PASS, f"Tax ratio {ratio * 100:.2f}% within bounds."
            return PolicyStatus.FAIL, f"Tax ratio {ratio * 100:.2f}% outside [{cond['min_ratio']*100:.0f}%, {cond['max_ratio']*100:.0f}%]."

        if ctype == "positive_fields":
            for fname in cond["fields"]:
                val = fields.get(fname)
                if val is None:
                    return PolicyStatus.UNKNOWN, f"Field '{fname}' missing."
                if float(val) <= 0:
                    return PolicyStatus.FAIL, f"Field '{fname}' must be strictly positive (got {val})."
            return PolicyStatus.PASS, "All checked quantities/amounts are positive."

        return PolicyStatus.UNKNOWN, f"Unsupported condition type '{ctype}'."
