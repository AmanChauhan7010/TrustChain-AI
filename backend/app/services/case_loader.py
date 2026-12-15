"""Case Loader for Demo Scenarios and Synthetic Dataset Cases."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Optional

import pandas as pd

from backend.app.core.config import get_settings
from backend.app.schemas import (
    AuditOutcomeRecord,
    CaseBundle,
    CaseSummary,
    DeliveryReceiptRecord,
    InvoiceRecord,
    ManagerApprovalRecord,
    PurchaseOrderRecord,
    VendorRecord,
)


class CaseLoader:
    """Loads real BPI Challenge 2019 cases alongside isolated synthetic/demo scenarios."""

    def __init__(self) -> None:
        self.settings = get_settings()

    @staticmethod
    def _to_summary(c: CaseBundle) -> CaseSummary:
        pc = c.process_context or {}
        return CaseSummary(
            case_id=c.case_id,
            title=c.title,
            scenario_tag=c.scenario_tag,
            data_origin=c.data_origin,
            workspace_type=c.workspace_type,
            invoice_id=c.invoice.invoice_id,
            vendor_id=c.invoice.vendor_id,
            invoice_amount=c.invoice.invoice_amount,
            currency=c.invoice.currency or "EUR",
            expected_decision=c.expected_decision,
            item_category=pc.get("item_category"),
            spend_area=pc.get("spend_area"),
            description=c.description,
        )

    def list_cases(
        self,
        limit: int = 80,
        include_synthetic: bool = True,
        environment: str | None = None,
    ) -> list[CaseSummary]:
        env = (environment or "all").strip().lower()
        summaries: list[CaseSummary] = []

        if env == "real_world":
            # Strictly real BPI Challenge 2019 cases; never silently fall back to synthetic data.
            for c in self._load_bpi2019_cases()[:limit]:
                summaries.append(self._to_summary(c))
            return summaries

        if env in {"synthetic_testing", "demo", "synthetic"}:
            for c in self._load_demo_cases():
                summaries.append(self._to_summary(c))
            if include_synthetic and len(summaries) < limit:
                for c in self._load_synthetic_sample(limit=limit - len(summaries)):
                    summaries.append(self._to_summary(c))
            return summaries[:limit]

        # Default "all": Real BPI 2019 primary procurement cases + interactive demo scenarios
        bpi_cases = self._load_bpi2019_cases()
        demo_cases = self._load_demo_cases()
        bpi_quota = max(0, limit - len(demo_cases))
        for c in bpi_cases[:bpi_quota]:
            summaries.append(self._to_summary(c))
        for c in demo_cases:
            summaries.append(self._to_summary(c))
        if include_synthetic and len(summaries) < limit:
            for c in self._load_synthetic_sample(limit=limit - len(summaries)):
                summaries.append(self._to_summary(c))
        return summaries[:limit]

    def get_case(self, case_id: str) -> Optional[CaseBundle]:
        if case_id.startswith("BPI-"):
            for c in self._load_bpi2019_cases():
                if c.case_id == case_id:
                    return c
            return None
        for c in self._load_demo_cases():
            if c.case_id == case_id:
                return c
        if case_id.startswith("SYN-"):
            inv_id = case_id.replace("SYN-", "", 1)
            return self._load_synthetic_by_invoice_id(inv_id)
        return self._load_synthetic_by_invoice_id(case_id)

    @lru_cache(maxsize=2)
    def _load_bpi2019_cases_cached(self, path_str: str) -> list[CaseBundle]:
        from pathlib import Path

        bpi_file = Path(path_str)
        if not bpi_file.exists():
            return []
        raw = json.loads(bpi_file.read_text(encoding="utf-8"))
        bundles: list[CaseBundle] = []
        for item in raw:
            b = CaseBundle(**item)
            b.is_synthetic = False
            b.data_origin = "real_bpi2019"
            b.workspace_type = "real_world"
            if b.vendor:
                b.vendor.is_independently_verified = True
                b.vendor.source_document_id = b.vendor.source_document_id or f"BPI2019-VND-{b.vendor.vendor_id}"
            if b.purchase_order:
                b.purchase_order.is_independently_verified = True
                b.purchase_order.source_document_id = b.purchase_order.source_document_id or f"BPI2019-{b.purchase_order.purchase_order_id}"
            if b.delivery_receipt:
                b.delivery_receipt.is_independently_verified = True
                b.delivery_receipt.source_document_id = b.delivery_receipt.source_document_id or f"BPI2019-{b.delivery_receipt.delivery_id}"
            if b.manager_approval and b.manager_approval.manager_approval_present:
                b.manager_approval.is_independently_verified = True
                b.manager_approval.source_document_id = b.manager_approval.source_document_id or f"BPI2019-{b.manager_approval.approval_id}"
            bundles.append(b)
        return bundles

    def _load_bpi2019_cases(self) -> list[CaseBundle]:
        bpi_file = self.settings.DATA_DIR / "bpi_2019" / "bpi2019_cases.json"
        return [c.model_copy(deep=True) for c in self._load_bpi2019_cases_cached(str(bpi_file))]

    def get_bpi_dataset_summary(self) -> dict:
        summary_file = self.settings.DATA_DIR / "bpi_2019" / "bpi2019_dataset_summary.json"
        if not summary_file.exists():
            return {}
        return json.loads(summary_file.read_text(encoding="utf-8"))

    def _load_demo_cases(self) -> list[CaseBundle]:
        demo_file = self.settings.DEMO_CASES_DIR / "demo_cases.json"
        if not demo_file.exists():
            return []
        raw = json.loads(demo_file.read_text(encoding="utf-8"))
        bundles = []
        for item in raw:
            b = CaseBundle(**item)
            b.is_synthetic = True
            b.data_origin = "synthetic_sandbox"
            b.workspace_type = "demo"
            if b.vendor:
                b.vendor.is_independently_verified = True
            if b.purchase_order:
                b.purchase_order.is_independently_verified = True
            if b.delivery_receipt:
                b.delivery_receipt.is_independently_verified = True
            if b.manager_approval and b.manager_approval.manager_approval_present:
                b.manager_approval.is_independently_verified = True
            bundles.append(b)
        return bundles

    @lru_cache(maxsize=2)
    def _load_synthetic_tables(self) -> dict[str, pd.DataFrame] | None:
        syn_dir = self.settings.SYNTHETIC_DATA_DIR
        inv_path = syn_dir / "invoices.csv"
        if not inv_path.exists():
            return None
        return {
            "invoices": pd.read_csv(inv_path),
            "vendors": pd.read_csv(syn_dir / "vendors.csv").set_index("vendor_id"),
            "pos": pd.read_csv(syn_dir / "purchase_orders.csv").set_index("purchase_order_id"),
            "deliveries": pd.read_csv(syn_dir / "delivery_receipts.csv").set_index("purchase_order_id"),
            "approvals": pd.read_csv(syn_dir / "manager_approvals.csv").set_index("invoice_id"),
            "outcomes": pd.read_csv(syn_dir / "audit_outcomes.csv").set_index("invoice_id"),
        }

    def _row_to_case(self, inv_row: pd.Series, tables: dict[str, pd.DataFrame]) -> CaseBundle:
        inv_id = str(inv_row["invoice_id"])
        vid = str(inv_row["vendor_id"])
        po_id = None if pd.isna(inv_row["purchase_order_id"]) else str(inv_row["purchase_order_id"])

        v_rec = None
        if vid in tables["vendors"].index:
            vr = tables["vendors"].loc[vid]
            v_rec = VendorRecord(
                vendor_id=vid,
                vendor_name=str(vr["vendor_name"]),
                registration_status=str(vr["registration_status"]),
                vendor_age_days=int(vr["vendor_age_days"]),
                historical_transaction_count=int(inv_row["hist_vendor_tx_count"]),
                historical_dispute_rate=float(inv_row["hist_vendor_dispute_rate"]),
                historical_invalid_invoice_rate=float(inv_row["hist_vendor_invalid_rate"]),
                average_invoice_amount=float(inv_row["hist_vendor_avg_amount"]),
                verified_bank_account=bool(vr["verified_bank_account"]),
                registered_bank_account=str(vr["registered_bank_account"]),
                vendor_risk_indicators=json.loads(str(vr["vendor_risk_indicators"])),
                is_independently_verified=True,
            )

        po_rec = None
        if po_id and po_id in tables["pos"].index:
            pr = tables["pos"].loc[po_id]
            po_rec = PurchaseOrderRecord(
                purchase_order_id=po_id,
                approved_amount=float(pr["approved_amount"]),
                ordered_quantity=int(pr["ordered_quantity"]),
                authorized_vendor_id=str(pr["authorized_vendor_id"]),
                approval_timestamp=str(pr["approval_timestamp"]),
                purchase_order_status=str(pr["purchase_order_status"]),
                is_independently_verified=True,
            )

        dlv_rec = None
        if po_id and po_id in tables["deliveries"].index:
            dr = tables["deliveries"].loc[po_id]
            dlv_rec = DeliveryReceiptRecord(
                delivery_id=str(dr["delivery_id"]),
                purchase_order_id=po_id,
                delivered_quantity=int(dr["delivered_quantity"]),
                delivery_status=str(dr["delivery_status"]),
                delivery_date=str(dr["delivery_date"]),
                damage_status=str(dr["damage_status"]),
                delivery_notes=None if pd.isna(dr["delivery_notes"]) else str(dr["delivery_notes"]),
                inspection_notes=None if pd.isna(dr["inspection_notes"]) else str(dr["inspection_notes"]),
                is_independently_verified=True,
            )

        apr_rec = None
        if inv_id in tables["approvals"].index:
            ar = tables["approvals"].loc[inv_id]
            apr_rec = ManagerApprovalRecord(
                approval_id=str(ar["approval_id"]),
                invoice_id=inv_id,
                manager_approval_present=bool(ar["manager_approval_present"]),
                executive_approval_present=bool(ar["executive_approval_present"]),
                approver_role=None if pd.isna(ar["approver_role"]) else str(ar["approver_role"]),
                approval_timestamp=None if pd.isna(ar["approval_timestamp"]) else str(ar["approval_timestamp"]),
                is_independently_verified=bool(ar["manager_approval_present"]),
            )
        else:
            apr_rec = ManagerApprovalRecord(invoice_id=inv_id, manager_approval_present=False, executive_approval_present=False)

        gt_rec = None
        if inv_id in tables["outcomes"].index:
            orr = tables["outcomes"].loc[inv_id]
            gt_rec = AuditOutcomeRecord(
                decision_id=str(orr["decision_id"]),
                case_id=f"SYN-{inv_id}",
                actual_invoice_validity=bool(orr["actual_invoice_validity"]),
                actual_fraud_indicator=bool(orr["actual_fraud_indicator"]),
                verified_policy_compliance=bool(orr["verified_policy_compliance"]),
                auditor_findings=str(orr["auditor_findings"]),
                actual_outcome_timestamp=str(orr["actual_outcome_timestamp"]),
                confirmed_error_category=str(orr["confirmed_error_category"]),
            )

        return CaseBundle(
            case_id=f"SYN-{inv_id}",
            title=f"Synthetic Case {inv_id} ({inv_row['scenario_label']})",
            scenario_tag=str(inv_row["scenario_label"]),
            description=f"Synthetic chronological procurement case ({inv_row['split']} split).",
            is_synthetic=True,
            invoice=InvoiceRecord(
                invoice_id=inv_id,
                vendor_id=vid,
                purchase_order_id=po_id,
                invoice_amount=float(inv_row["invoice_amount"]),
                invoice_date=str(inv_row["invoice_date"]),
                currency=str(inv_row["currency"]),
                item_count=int(inv_row["item_count"]),
                tax_amount=float(inv_row["tax_amount"]),
                payment_terms=str(inv_row["payment_terms"]),
                bank_account_identifier=str(inv_row["bank_account_identifier"]),
                is_duplicate_invoice=bool(inv_row["is_duplicate_invoice"]),
                bank_account_changed=bool(inv_row["bank_account_changed"]),
                bank_change_approved=bool(inv_row["bank_change_approved"]),
            ),
            vendor=v_rec,
            purchase_order=po_rec,
            delivery_receipt=dlv_rec,
            manager_approval=apr_rec,
            historical_payments_count=int(inv_row["hist_vendor_tx_count"]),
            ground_truth_outcome=gt_rec,
        )

    def _load_synthetic_sample(self, limit: int = 30) -> list[CaseBundle]:
        tables = self._load_synthetic_tables()
        if tables is None:
            return []
        test_df = tables["invoices"][tables["invoices"]["split"] == "test"].head(limit)
        return [self._row_to_case(row, tables) for _, row in test_df.iterrows()]

    def _load_synthetic_by_invoice_id(self, inv_id: str) -> Optional[CaseBundle]:
        tables = self._load_synthetic_tables()
        if tables is None:
            return None
        matches = tables["invoices"][tables["invoices"]["invoice_id"] == inv_id]
        if matches.empty:
            return None
        return self._row_to_case(matches.iloc[0], tables)
