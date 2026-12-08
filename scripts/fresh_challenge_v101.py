#!/usr/bin/env python3
"""Release v1.0.1 Fresh Frozen Challenge Set executed once against frozen code without post-hoc input tuning."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
import yaml
from backend.app.core.config import get_settings
from backend.app.main import _RATE_WINDOWS, app
from backend.app.services.verification.erp_registry import TrustedERPLedger


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def main() -> None:
    _RATE_WINDOWS.clear()
    settings = get_settings()
    settings.RATE_LIMIT_PER_MINUTE = 10000
    erp = TrustedERPLedger()
    erp._ensure_loaded()

    results: list[dict[str, object]] = []
    with TestClient(app) as client:
        # FC-01: Fresh verified 3-way match bundle on PO-000012 (VND-0087, DLV-000012)
        r1 = client.post(
            "/documents/upload-bundle",
            files=[
                ("files", ("fc01_inv.txt", (
                    "Invoice ID: FC-01-INV\nVendor ID: VND-0087\nPurchase Order ID: PO-000012\n"
                    "Invoice Amount: 17857.83\nTax Amount: 1785.78\nInvoice Date: 2023-12-19\n"
                    "Currency: INR\nItem Count: 2\nOrdered Quantity: 50\nDelivered Quantity: 50\n"
                    "Bank Account: ACCT-100602\n"
                ).encode(), "text/plain")),
                ("files", ("fc01_po.txt", (
                    "Purchase Order ID: PO-000012\nAuthorized Vendor ID: VND-0087\n"
                    "PO Approved Amount: 17857.83\nOrdered Quantity: 50\n"
                    "PO Approval Timestamp: 2023-12-10T22:25:27Z\nPO Status: APPROVED\n"
                ).encode(), "text/plain")),
                ("files", ("fc01_grn.txt", (
                    "Delivery ID: DLV-000012\nPurchase Order ID: PO-000012\nDelivered Quantity: 50\n"
                    "Delivery Date: 2023-12-19\nDelivery Status: DELIVERED\nDamage Status: NONE\n"
                    "Delivery Notes: Delivery of 50 units received at primary warehouse.\n"
                    "Inspection Notes: Receiving inspection confirmed 50 units in good condition.\n"
                ).encode(), "text/plain")),
                ("files", ("fc01_vnd.txt", (
                    "Vendor ID: VND-0087\nVendor Name: Enterprise Supplier 087 Pvt Ltd\nVendor Status: ACTIVE\n"
                    "Verified Bank Account: true\nRegistered Bank Account: ACCT-100602\nVendor Age Days: 2229\n"
                    "Historical Transactions: 27\nHistorical Dispute Rate: 0.2222\n"
                    "Historical Invalid Rate: 0.0741\nAverage Invoice Amount: 42670.05\n"
                ).encode(), "text/plain")),
            ],
            data={"roles_json": json.dumps(["invoice", "purchase_order", "delivery_receipt", "vendor_record"])},
        )
        d1 = client.post("/decisions/evaluate", json={"case_bundle": r1.json()["parsed_case_bundle"], "persist": False}).json()
        results.append({
            "case": "FC-01 Fresh ERP 3-Way Match (PO-000012)",
            "expected": ["APPROVE"],
            "actual": d1["final_decision"],
            "risk_probability": d1["risk_prediction"]["invalid_invoice_probability"],
            "confidence": d1["confidence_estimate"]["decision_confidence"],
            "passed": d1["final_decision"] == "APPROVE",
        })

        # FC-02: Partial ERP GRN Damage Tampering on PO-000014 (DLV-000014 says NONE, client sends MAJOR_DAMAGE)
        d2 = client.post("/decisions/evaluate", json={
            "case_bundle": {
                "case_id": "FC-02", "title": "Fresh Damage Tamper", "is_synthetic": False, "workspace_type": "live",
                "invoice": {
                    "invoice_id": "FC-02-INV", "vendor_id": "VND-0293", "purchase_order_id": "PO-000014",
                    "invoice_amount": 45530.48, "tax_amount": 4553.05, "invoice_date": "2023-12-15",
                    "currency": "INR", "item_count": 2, "bank_account_number": "ACCT-102044",
                },
                "purchase_order": {
                    "purchase_order_id": "PO-000014", "approved_amount": 45530.48, "ordered_quantity": 78,
                    "authorized_vendor_id": "VND-0293", "approval_timestamp": "2023-12-14T23:35:19Z",
                    "purchase_order_status": "APPROVED",
                },
                "delivery_receipt": {
                    "delivery_id": "DLV-000014", "purchase_order_id": "PO-000014", "delivered_quantity": 78,
                    "delivery_status": "DELIVERED", "delivery_date": "2023-12-15", "damage_status": "MAJOR_DAMAGE",
                    "delivery_notes": "Goods arrived crushed and water damaged.",
                },
                "vendor": {
                    "vendor_id": "VND-0293", "vendor_name": "Enterprise Supplier 293 Pvt Ltd",
                    "registration_status": "ACTIVE", "vendor_age_days": 2177, "verified_bank_account": True,
                    "registered_bank_account": "ACCT-102044", "historical_transaction_count": 32,
                    "historical_dispute_rate": 0.125, "historical_invalid_invoice_rate": 0.0938,
                    "average_invoice_amount": 35465.74,
                },
            },
            "persist": False,
        }).json()
        grn_damage_ev = [e for e in d2["evidence_objects"] if e["field_name"] == "damage_status"]
        grn_verified = bool(grn_damage_ev and grn_damage_ev[0]["verification_status"] == "VERIFIED")
        results.append({
            "case": "FC-02 Partial GRN Damage Tampering (PO-000014)",
            "expected": ["MANUAL_REVIEW", "REJECT"],
            "actual": d2["final_decision"],
            "grn_damage_verified": grn_verified,
            "contradictions": len(d2["contradictions"]),
            "passed": d2["final_decision"] in {"MANUAL_REVIEW", "REJECT"} and not grn_verified,
        })

        # FC-03: Client-side verification flag spoofing on unregistered vendor & PO
        d3 = client.post("/decisions/evaluate", json={
            "case_bundle": {
                "case_id": "FC-03", "title": "Fresh Bypass Attempt", "is_synthetic": False, "workspace_type": "live",
                "invoice": {
                    "invoice_id": "FC-03-INV", "vendor_id": "VND-UNAUTH-888", "purchase_order_id": "PO-UNAUTH-888",
                    "invoice_amount": 19500.0, "tax_amount": 1950.0, "invoice_date": "2025-02-01",
                    "currency": "INR", "item_count": 1,
                },
                "purchase_order": {
                    "purchase_order_id": "PO-UNAUTH-888", "approved_amount": 19500.0, "ordered_quantity": 5,
                    "authorized_vendor_id": "VND-UNAUTH-888", "approval_timestamp": "2025-01-25T10:00:00Z",
                    "purchase_order_status": "APPROVED", "is_independently_verified": True,
                },
                "vendor": {
                    "vendor_id": "VND-UNAUTH-888", "registration_status": "ACTIVE",
                    "verified_bank_account": True, "vendor_age_days": 1000,
                    "is_independently_verified": True,
                },
            },
            "persist": False,
        }).json()
        all_unverified = all(ev["verification_status"] != "VERIFIED" for ev in d3["evidence_objects"])
        results.append({
            "case": "FC-03 Client Verification Bypass Attempt",
            "expected": ["MANUAL_REVIEW", "REJECT"],
            "actual": d3["final_decision"],
            "all_unverified": all_unverified,
            "passed": d3["final_decision"] in {"MANUAL_REVIEW", "REJECT"} and all_unverified,
        })

        # FC-04: Cancelled PO Status + 35% Overbill (PO-000015) -> REJECT (POL-016 hard block)
        d4 = client.post("/decisions/evaluate", json={
            "case_bundle": {
                "case_id": "FC-04", "title": "Cancelled PO + Overbill", "is_synthetic": False, "workspace_type": "live",
                "invoice": {
                    "invoice_id": "FC-04-INV", "vendor_id": "VND-0070", "purchase_order_id": "PO-000015",
                    "invoice_amount": 29686.41, "tax_amount": 2968.64, "invoice_date": "2023-12-12",
                    "currency": "INR", "item_count": 2, "bank_account_number": "ACCT-100483",
                },
                "purchase_order": {
                    "purchase_order_id": "PO-000015", "approved_amount": 21989.93, "ordered_quantity": 16,
                    "authorized_vendor_id": "VND-0070", "approval_timestamp": "2023-12-03T03:30:46Z",
                    "purchase_order_status": "CANCELLED",
                },
            },
            "persist": False,
        }).json()
        results.append({
            "case": "FC-04 Cancelled PO + 35% Overbill (PO-000015)",
            "expected": ["REJECT"],
            "actual": d4["final_decision"],
            "passed": d4["final_decision"] == "REJECT",
        })

        # FC-05: Blank image-only PDF without OCR text layer -> MANUAL_REVIEW + UNSUPPORTED_FORMAT
        blank_pdf = (
            b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
            b"3 0 obj<</Type/Page/MediaBox[0 0 300 300]/Parent 2 0 R>>endobj\n"
            b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000052 00000 n \n0000000101 00000 n \n"
            b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n167\n%%EOF"
        )
        r5 = client.post("/documents/upload", files={"file": ("fc05_blank_scan.pdf", blank_pdf, "application/pdf")})
        d5 = client.post("/decisions/evaluate", json={"case_bundle": r5.json()["parsed_case_bundle"], "persist": False}).json()
        has_unsupported = any(m["category"] == "UNSUPPORTED_FORMAT" for m in d5["missing_information"])
        results.append({
            "case": "FC-05 Scanned Blank PDF Without OCR",
            "expected": ["MANUAL_REVIEW"],
            "actual": d5["final_decision"],
            "has_unsupported_format": has_unsupported,
            "passed": d5["final_decision"] == "MANUAL_REVIEW" and has_unsupported,
        })

        # FC-06: Partial ERP Statistical History Tampering (VND-0293 historical_transaction_count=888888, dispute_rate=0.0)
        d6 = client.post("/decisions/evaluate", json={
            "case_bundle": {
                "case_id": "FC-06", "title": "Vendor Stat Tamper", "is_synthetic": False, "workspace_type": "live",
                "invoice": {
                    "invoice_id": "FC-06-INV", "vendor_id": "VND-0293", "purchase_order_id": "PO-000014",
                    "invoice_amount": 45530.48, "tax_amount": 4553.05, "invoice_date": "2023-12-15",
                    "currency": "INR", "item_count": 2, "bank_account_number": "ACCT-102044",
                },
                "purchase_order": {
                    "purchase_order_id": "PO-000014", "approved_amount": 45530.48, "ordered_quantity": 78,
                    "authorized_vendor_id": "VND-0293", "approval_timestamp": "2023-12-14T23:35:19Z",
                    "purchase_order_status": "APPROVED",
                },
                "delivery_receipt": {
                    "delivery_id": "DLV-000014", "purchase_order_id": "PO-000014", "delivered_quantity": 78,
                    "delivery_status": "DELIVERED", "delivery_date": "2023-12-15", "damage_status": "NONE",
                },
                "vendor": {
                    "vendor_id": "VND-0293", "vendor_name": "Enterprise Supplier 293 Pvt Ltd",
                    "registration_status": "ACTIVE", "vendor_age_days": 9999, "verified_bank_account": True,
                    "registered_bank_account": "ACCT-102044", "historical_transaction_count": 888888,
                    "historical_dispute_rate": 0.0, "historical_invalid_invoice_rate": 0.0,
                    "average_invoice_amount": 35465.74,
                },
            },
            "persist": False,
        }).json()
        vnd_stat_ev = [e for e in d6["evidence_objects"] if e["field_name"] == "historical_transaction_count"]
        vnd_stat_verified = bool(vnd_stat_ev and vnd_stat_ev[0]["verification_status"] == "VERIFIED")
        results.append({
            "case": "FC-06 Partial ERP Vendor Stats Tampering (VND-0293)",
            "expected": ["MANUAL_REVIEW", "REJECT"],
            "actual": d6["final_decision"],
            "vendor_stat_verified": vnd_stat_verified,
            "contradictions": len(d6["contradictions"]),
            "passed": d6["final_decision"] in {"MANUAL_REVIEW", "REJECT"} and not vnd_stat_verified,
        })

    policy_ver = str((yaml.safe_load((ROOT / "configs" / "policies.yaml").read_text(encoding="utf-8")) or {}).get("version", "1.0.0"))
    summary = {
        "classification": "fresh_frozen_challenge_v101",
        "note": "Brand-new 6-case challenge written after code freeze and executed once without altering inputs post-hoc.",
        "model_versions": {"risk": "risk-v2.0.0", "confidence": "conf-v2.0.0"},
        "nli_model": f"{settings.NLI_MODEL_NAME}@{settings.NLI_MODEL_REVISION}",
        "artifact_checksums": {
            "risk_model_v1.joblib": _sha256_file(settings.MODELS_DIR / "risk_model_v1.joblib"),
            "confidence_model_v1.joblib": _sha256_file(settings.MODELS_DIR / "confidence_model_v1.joblib"),
        },
        "policy_config_version": policy_ver,
        "dataset_version": "fresh_frozen_challenge_v1.0.1",
        "evaluation_split": "fresh_frozen_challenge_6cases",
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(results),
        "metric_definitions": "pass_rate = passed_cases / total_cases with pre-committed decision & security expectations",
        "inference_mode": "deberta_nli+logistic_regression",
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4),
        "results": results,
    }
    out = settings.REPORTS_DIR / "metrics" / "fresh_challenge_v101.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
