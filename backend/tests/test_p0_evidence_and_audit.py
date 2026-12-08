"""Mandatory P0 Regression Tests for Zero Fabricated Defaults, Bypass Prevention & Protected Audit History."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.core.security import resolve_within_directory
from backend.app.database.models import DecisionRecordORM
from backend.app.database.session import DemoSessionLocal, SessionLocal
from backend.app.main import app
from backend.app.schemas import DecisionAuditRecord, DecisionType, PolicyStatus, VerificationStatus
from backend.app.services.audit.repository import AuditRepository
from backend.app.services.decision.orchestrator import DecisionOrchestrator
from backend.app.services.ingestion.document_ingestor import DocumentIngestionEngine
from backend.app.services.verification.erp_registry import TrustedERPLedger


def test_p0_incomplete_single_invoice_no_fabricated_evidence_triggers_manual_review():
    """Exact TEST-1 case: UNKNOWN vendor & unverified PO-123 claim triggers MANUAL_REVIEW with zero fabricated defaults."""
    ingestor = DocumentIngestionEngine()
    raw_text = (
        "Invoice ID: TEST-1\n"
        "Vendor ID: UNKNOWN\n"
        "Purchase Order ID: PO-123\n"
        "Invoice Amount: 1000\n"
        "Invoice Date: 2026-12-01\n"
        "Item Count: 5\n"
        "Delivered Quantity: 5\n"
    ).encode("utf-8")

    upload_resp = ingestor.ingest_bytes("test_1.txt", raw_text, document_role="invoice")
    case = upload_resp.parsed_case_bundle
    assert case is not None
    assert case.purchase_order is None
    assert case.vendor is None
    assert case.delivery_receipt is None or case.delivery_receipt.is_independently_verified is False
    assert case.manager_approval is None
    assert case.invoice.tax_amount is None
    assert case.invoice.currency is None  # Never fabricated as INR

    record = DecisionOrchestrator().evaluate(case)
    assert record.final_decision == DecisionType.MANUAL_REVIEW
    assert record.provisional_decision == DecisionType.MANUAL_REVIEW

    missing_fields = {m.field_name for m in record.missing_information}
    assert "purchase_order_verification" in missing_fields
    assert "vendor_verification" in missing_fields
    assert "delivery_receipt_verification" in missing_fields
    assert "invoice_header_completeness" in missing_fields

    pol5 = next(p for p in record.policy_evaluations if p.policy_id == "POL-005")
    assert pol5.status != PolicyStatus.PASS

    for ev in record.evidence_objects:
        if ev.field_name in {"purchase_order_id", "invoice_amount", "item_count"}:
            assert ev.verification_status == VerificationStatus.UNVERIFIED
            assert ev.evidence_origin == "EXTRACTED_CLAIM"
            assert ev.document_sha256 == upload_resp.sha256


def test_p0_incomplete_supporting_documents_never_fabricate_status_or_approval():
    """Supporting docs omitting PO Status, Delivery Status, Damage Status, Currency, Item Count, or Approval remain None."""
    ingestor = DocumentIngestionEngine()
    _, case = ingestor.ingest_bundle(
        [
            (
                "inv_min.txt",
                b"Invoice ID: INV-MIN-1\nVendor ID: VND-0337\nPurchase Order ID: PO-000001\nInvoice Amount: 10000\nInvoice Date: 2026-12-01\n",
                "invoice",
            ),
            (
                "po_min.txt",
                b"Purchase Order ID: PO-000001\nAuthorized Vendor ID: VND-0337\nPO Approved Amount: 10000\nOrdered Quantity: 5\n",
                "purchase_order",
            ),
            (
                "grn_min.txt",
                b"Delivery ID: DLV-MIN-1\nPurchase Order ID: PO-000001\nDelivered Quantity: 5\n",
                "delivery_receipt",
            ),
            (
                "apr_min.txt",
                b"Approval ID: APR-MIN-1\nInvoice ID: INV-MIN-1\nApprover Role: Finance Director\n",
                "approval",
            ),
        ]
    )
    assert case.invoice.currency is None
    assert case.invoice.item_count is None
    assert case.purchase_order is not None and case.purchase_order.purchase_order_status is None
    assert case.delivery_receipt is not None and case.delivery_receipt.delivery_status is None
    assert case.delivery_receipt.damage_status is None
    assert case.manager_approval is not None and case.manager_approval.manager_approval_present is None

    rec = DecisionOrchestrator().evaluate(case)
    assert rec.final_decision == DecisionType.MANUAL_REVIEW
    assert any(p.status == PolicyStatus.UNKNOWN for p in rec.policy_evaluations)


def test_p0_conflicting_document_identifiers_escalated_or_rejected():
    """Conflicting PO, Delivery, Vendor, and Approval IDs are flagged and never approved."""
    ingestor = DocumentIngestionEngine()
    _, case = ingestor.ingest_bundle(
        [
            (
                "inv.txt",
                b"Invoice ID: INV-100\nVendor ID: VND-100\nPurchase Order ID: PO-100\nCurrency: INR\nInvoice Amount: 10000\nInvoice Date: 2026-12-01\nItem Count: 2\n",
                "invoice",
            ),
            (
                "po.txt",
                b"Purchase Order ID: PO-100\nAuthorized Vendor ID: VND-200\nPO Approved Amount: 10000\nOrdered Quantity: 2\nPO Approval Date: 2026-11-20\nPurchase Order Status: APPROVED\n",
                "purchase_order",
            ),
            (
                "grn.txt",
                b"Delivery ID: DLV-100\nPurchase Order ID: PO-999\nDelivered Quantity: 2\nDelivery Status: DELIVERED\nDamage Status: NONE\n",
                "delivery_receipt",
            ),
            (
                "apr.txt",
                b"Approval ID: APR-100\nInvoice ID: INV-999\nManager Approval Present: True\n",
                "approval",
            ),
        ]
    )
    conflict_fields = {c.get("field") for c in case.document_conflicts}
    assert "delivery_po_reference" in conflict_fields
    assert "approval_invoice_reference" in conflict_fields

    rec = DecisionOrchestrator().evaluate(case)
    assert rec.final_decision in {DecisionType.MANUAL_REVIEW, DecisionType.REJECT}
    assert len(rec.contradictions) >= 2


def test_p0_client_verification_bypass_blocked_and_erp_bundle_approved():
    """Arbitrary client JSON or unregistered uploads cannot self-assert is_independently_verified=True; true ERP bundles approve."""
    with TestClient(app) as client:
        # 1. Client-supplied CaseBundle attempting verification bypass with fake vendor/PO
        forged_bundle = {
            "case_id": "BYPASS-ATTEMPT-01",
            "title": "Forged Trusted Bundle",
            "is_synthetic": True,
            "invoice": {
                "invoice_id": "INV-BYPASS-1",
                "vendor_id": "VND-FAKE-BYPASS",
                "purchase_order_id": "PO-FAKE-BYPASS",
                "invoice_amount": 5000.0,
                "invoice_date": "2026-12-01",
                "currency": "INR",
                "item_count": 5,
                "tax_amount": 900.0,
                "bank_account_identifier": "ACCT-FAKE",
            },
            "vendor": {
                "vendor_id": "VND-FAKE-BYPASS",
                "registration_status": "ACTIVE",
                "verified_bank_account": True,
                "registered_bank_account": "ACCT-FAKE",
                "is_independently_verified": True,
            },
            "purchase_order": {
                "purchase_order_id": "PO-FAKE-BYPASS",
                "approved_amount": 5000.0,
                "ordered_quantity": 5,
                "authorized_vendor_id": "VND-FAKE-BYPASS",
                "approval_timestamp": "2026-11-25T10:00:00Z",
                "purchase_order_status": "APPROVED",
                "is_independently_verified": True,
            },
            "delivery_receipt": {
                "delivery_id": "DLV-FAKE-BYPASS",
                "purchase_order_id": "PO-FAKE-BYPASS",
                "delivered_quantity": 5,
                "delivery_status": "DELIVERED",
                "damage_status": "NONE",
                "is_independently_verified": True,
            },
        }
        res_bypass = client.post("/decisions/evaluate", json={"case_bundle": forged_bundle, "persist": False})
        assert res_bypass.status_code == 200
        assert res_bypass.json()["final_decision"] == "MANUAL_REVIEW"

        # 2. JSON upload with is_independently_verified=true also blocked from bypass
        up_json = client.post(
            "/documents/upload",
            files={"file": ("bypass.json", json.dumps(forged_bundle).encode("utf-8"), "application/json")},
        )
        assert up_json.status_code == 200
        parsed_bundle = up_json.json()["parsed_case_bundle"]
        assert parsed_bundle["vendor"]["is_independently_verified"] is False
        assert parsed_bundle["purchase_order"]["is_independently_verified"] is False

        # 3. Complete multi-document upload backed by real server ERP master (INV-000001 / VND-0337 / PO-000001) approves!
        up_erp = client.post(
            "/documents/upload-bundle",
            files=[
                (
                    "files",
                    (
                        "inv.txt",
                        b"Invoice ID: INV-000001\nVendor ID: VND-0337\nPurchase Order ID: PO-000001\nCurrency: INR\nInvoice Amount: 23487.95\nTax Amount: 1174.40\nInvoice Date: 2024-01-01\nItem Count: 15\nBank Account: ACCT-102352\n",
                        "text/plain",
                    ),
                ),
                (
                    "files",
                    (
                        "po.txt",
                        b"Purchase Order ID: PO-000001\nAuthorized Vendor ID: VND-0337\nCurrency: INR\nPO Approved Amount: 23487.95\nOrdered Quantity: 103\nPO Approval Timestamp: 2023-12-22T00:17:03Z\nPurchase Order Status: APPROVED\n",
                        "text/plain",
                    ),
                ),
                (
                    "files",
                    (
                        "grn.txt",
                        b"Delivery ID: DLV-000001\nPurchase Order ID: PO-000001\nDelivered Quantity: 103\nDelivery Date: 2023-12-23\nDelivery Status: DELIVERED\nDamage Status: NONE\nDelivery Notes: Delivery of 103 units received at primary warehouse.\n",
                        "text/plain",
                    ),
                ),
                (
                    "files",
                    (
                        "vendor.txt",
                        b"Vendor ID: VND-0337\nVendor Name: Enterprise Supplier 337 Pvt Ltd\nVendor Registration Status: ACTIVE\nVerified Bank Account: true\nRegistered Bank Account: ACCT-102352\nVendor Age Days: 2088\nHistorical Transactions: 22\nHistorical Dispute Rate: 0.1818\nHistorical Invalid Rate: 0.0455\nAverage Invoice Amount: 41156.67\n",
                        "text/plain",
                    ),
                ),
            ],
            data={"roles_json": json.dumps(["invoice", "purchase_order", "delivery_receipt", "vendor_record"])},
        )
        assert up_erp.status_code == 200
        erp_bundle = up_erp.json()["parsed_case_bundle"]
        assert erp_bundle["vendor"]["is_independently_verified"] is True
        assert erp_bundle["purchase_order"]["is_independently_verified"] is True
        assert erp_bundle["delivery_receipt"]["is_independently_verified"] is True

        rec_ok = client.post("/decisions/evaluate", json={"case_bundle": erp_bundle, "persist": False})
        assert rec_ok.status_code == 200
        assert rec_ok.json()["final_decision"] == "APPROVE"


def test_p0_demo_reset_preserves_live_audit_and_verifies_uploaded_file_sha256():
    """Demo reset must never delete live records, and audit verification checks uploaded file bytes on disk."""
    settings = get_settings()
    with TestClient(app) as client:
        up = client.post(
            "/documents/upload",
            files={"file": ("live_doc.txt", b"Invoice ID: LIVE-PROTECT-1\nVendor ID: UNKNOWN\nInvoice Amount: 500\nInvoice Date: 2026-12-01\n", "text/plain")},
        )
        assert up.status_code == 200
        up_data = up.json()

        ev = client.post(
            "/decisions/evaluate",
            json={"case_bundle": up_data["parsed_case_bundle"], "persist": True},
        )
        assert ev.status_code == 200
        live_dec_id = ev.json()["decision_id"]
        live_hash = ev.json()["record_hash"]

        # Reset demo workspace (including attempting legacy full_reset param) -> live record untouched!
        rst = client.post("/workspace/reset-demo?full_reset=true")
        assert rst.status_code == 200
        assert rst.json()["preserved_live_records"] >= 1

        check_live = client.get(f"/decisions/{live_dec_id}")
        assert check_live.status_code == 200
        assert check_live.json()["record_hash"] == live_hash

        v_clean = client.post("/audit/verify").json()
        assert v_clean["chain_valid"] is True
        assert v_clean["live_chain_valid"] is True
        assert v_clean["document_files_verified"] >= 1
        assert v_clean["document_files_corrupted"] == 0

        # Tamper uploaded file bytes on disk -> verify catches file content mismatch!
        disk_file = resolve_within_directory(settings.UPLOAD_DIR, up_data["filename"])
        orig_bytes = disk_file.read_bytes()
        try:
            disk_file.write_bytes(orig_bytes + b"\nTAMPERED_AMOUNT=999999")
            v_tampered = client.post("/audit/verify").json()
            assert v_tampered["chain_valid"] is False
            assert v_tampered["document_files_corrupted"] >= 1
        finally:
            disk_file.write_bytes(orig_bytes)


def test_p0_full_payload_integrity_detects_field_level_tampering():
    """Verify hash schema 2.0 catches tampering on immutable fields while keeping feedback separate."""
    with TestClient(app) as client:
        eval_res = client.post(
            "/decisions/evaluate",
            json={"case_id": "DEMO-001", "persist": True},
        )
        assert eval_res.status_code == 200
        dec_id = eval_res.json()["decision_id"]

        v0 = client.post("/audit/verify").json()
        assert v0["chain_valid"] is True
        assert "2.0" in v0["hash_schema_versions"]
        assert v0["provenance_corrupted_count"] == 0

        # DEMO-001 must persist strictly to the isolated demo DB, NEVER live DB
        live_db = SessionLocal()
        assert live_db.query(DecisionRecordORM).filter(DecisionRecordORM.decision_id == dec_id).first() is None
        live_db.close()

        db = DemoSessionLocal()
        try:
            row = db.query(DecisionRecordORM).filter(DecisionRecordORM.decision_id == dec_id).first()
            assert row is not None
            orig_json = row.record_json

            tamper_mutations = [
                ("evidence_value", lambda d: d["evidence_objects"][0].__setitem__("extracted_value", 9999999)),
                ("audit_findings", lambda d: d["audit_findings"].__setitem__("audit_passed", not d["audit_findings"]["audit_passed"])),
                ("policy_status", lambda d: d["policy_evaluations"][0].__setitem__("status", "UNKNOWN")),
                ("confidence_value", lambda d: d["confidence_estimate"].__setitem__("decision_confidence", 0.1234)),
                ("rationale", lambda d: d["decision_rationale"].append("TAMPERED_CLAIM")),
            ]

            repo = AuditRepository()
            for label, mutator in tamper_mutations:
                data = json.loads(orig_json)
                mutator(data)
                row.record_json = json.dumps(data)
                db.commit()
                res = repo.verify_integrity(live_db_dummy := SessionLocal(), demo_db=db)
                live_db_dummy.close()
                assert not res.chain_valid, f"Tamper mutation '{label}' went undetected!"
                assert any(c["decision_id"] == dec_id for c in res.corrupted_records)
                if label == "evidence_value":
                    assert res.provenance_corrupted_count >= 1

            row.record_json = orig_json
            db.commit()
            clean_rec = DecisionAuditRecord(**json.loads(orig_json))
            legacy_h = DecisionOrchestrator.compute_record_hash(clean_rec, schema_version="1.0")
            assert len(legacy_h) == 64
            live_db_dummy = SessionLocal()
            assert repo.verify_integrity(live_db_dummy, demo_db=db).chain_valid is True
            live_db_dummy.close()
        finally:
            db.close()


def test_p0_demo_simulation_and_fault_injection_isolation_from_live_db():
    """Verify DEMO-*, simulation overrides, and fault-injection NEVER leak into live DB or live recalibration,
    and verify overridden sub-records strip independent verification."""
    with TestClient(app) as client:
        live_db = SessionLocal()
        live_count_before = live_db.query(DecisionRecordORM).count()
        live_db.close()

        # 1. Explicit attempt to relabel DEMO-001 as live must be rejected with 400
        bad_relabel = client.post(
            "/decisions/evaluate",
            json={"case_id": "DEMO-001", "workspace_type": "live", "persist": True},
        )
        assert bad_relabel.status_code == 400

        # 2. DEMO-001 evaluation with persist=True lands in demo DB ONLY, never live DB
        demo_eval = client.post(
            "/decisions/evaluate",
            json={"case_id": "DEMO-001", "workspace_type": "demo", "persist": True},
        )
        assert demo_eval.status_code == 200
        assert demo_eval.json()["workspace_type"] == "demo"

        live_db = SessionLocal()
        assert live_db.query(DecisionRecordORM).count() == live_count_before
        live_db.close()

        # 3. Default persist=False for what-if overrides + strip is_independently_verified on modified records
        sim_eval = client.post(
            "/decisions/evaluate",
            json={
                "case_id": "DEMO-001",
                "overrides": {"po_approved_amount": 99999.0, "vendor_verified_bank_account": True},
            },
        )
        assert sim_eval.status_code == 200
        sim_rec = sim_eval.json()
        assert sim_rec["is_sensitivity_run"] is True
        assert sim_rec["workspace_type"] == "simulation"
        assert sim_rec["previous_record_hash"] == "EPHEMERAL"

        po_ev = [e for e in sim_rec["evidence_objects"] if e["field_name"] == "po_approved_amount"][0]
        assert po_ev["verification_status"] == "UNVERIFIED"
        assert po_ev["evidence_origin"] == "SIMULATED_OVERRIDE"
        v_ev = [e for e in sim_rec["evidence_objects"] if e["field_name"] == "vendor_verified_bank_account"][0]
        assert v_ev["verification_status"] == "UNVERIFIED"
        assert v_ev["evidence_origin"] == "SIMULATED_OVERRIDE"

        # 4. Fault-injection run also isolates to demo_db even if persist=True requested
        fault_eval = client.post(
            "/decisions/evaluate",
            json={"case_id": "DEMO-001", "inject_fault_mode": "improper_provisional_approve", "persist": True},
        )
        assert fault_eval.status_code == 200
        assert fault_eval.json()["workspace_type"] == "fault_injection"

        live_db = SessionLocal()
        assert live_db.query(DecisionRecordORM).count() == live_count_before
        live_db.close()


import pytest


@pytest.mark.parametrize(
    "entity_attr,field_attr,bad_value",
    [
        ("purchase_order", "purchase_order_status", "EXPIRED"),
        ("purchase_order", "approved_amount", 99999.0),
        ("purchase_order", "ordered_quantity", 500),
        ("purchase_order", "authorized_vendor_id", "VND-OTHER"),
        ("purchase_order", "approval_timestamp", "2020-01-01T00:00:00Z"),
        ("vendor", "historical_transaction_count", 999999),
        ("vendor", "historical_dispute_rate", 0.0),
        ("vendor", "historical_invalid_invoice_rate", 0.0),
        ("vendor", "vendor_age_days", 1),
        ("vendor", "registration_status", "SUSPENDED"),
        ("vendor", "registered_bank_account", "ACCT-TAMPERED"),
        ("vendor", "verified_bank_account", False),
        ("delivery_receipt", "damage_status", "MAJOR_DAMAGE"),
        ("delivery_receipt", "delivery_status", "PARTIAL"),
        ("delivery_receipt", "delivered_quantity", 10),
        ("delivery_receipt", "delivery_date", "2020-01-01"),
        ("delivery_receipt", "purchase_order_id", "PO-999999"),
        ("manager_approval", "manager_approval_present", False),
        ("manager_approval", "executive_approval_present", True),
    ],
)
def test_p0_partial_erp_field_modifications_never_inherit_verified_and_block_approve(
    entity_attr: str, field_attr: str, bad_value
):
    """P0 regression: modifying ANY decision-relevant ERP field (safe or unsafe) must:
    1) Strip record-level is_independently_verified=True,
    2) Mark the field verified_fields[field]=False,
    3) Preserve discrepancy as a contradiction,
    4) Block auto-approval while preserving unchecked fields as unverified.
    """
    from backend.app.services.case_loader import CaseLoader

    base = CaseLoader().get_case("SYN-INV-000001")
    assert base is not None
    # Align base vendor snapshot to authoritative ERP master before testing single-field mutations
    erp = TrustedERPLedger()
    erp._ensure_loaded()
    erp_v = erp._vendors[base.vendor.vendor_id]
    mutated = base.model_copy(deep=True)
    mutated.is_synthetic = False
    mutated.workspace_type = "live"
    mutated.vendor.historical_transaction_count = int(erp_v["historical_transaction_count"])
    mutated.vendor.historical_dispute_rate = float(erp_v["historical_dispute_rate"])
    mutated.vendor.historical_invalid_invoice_rate = float(erp_v["historical_invalid_invoice_rate"])
    mutated.vendor.average_invoice_amount = float(erp_v["average_invoice_amount"])
    for rec_name in ("vendor", "purchase_order", "delivery_receipt", "manager_approval"):
        rec = getattr(mutated, rec_name)
        if rec is not None:
            rec.is_independently_verified = True

    target_rec = getattr(mutated, entity_attr)
    assert target_rec is not None
    setattr(target_rec, field_attr, bad_value)
    if entity_attr == "purchase_order":
        target_rec.currency = "INR"
        target_rec.line_items = [{"sku": "SKU-1", "qty": 103}]

    sanitized, meta = TrustedERPLedger().sanitize_and_authenticate_client_bundle(mutated)
    sanitized_rec = getattr(sanitized, entity_attr)
    assert sanitized_rec.is_independently_verified is False
    assert sanitized_rec.verified_fields.get(field_attr) is False
    if entity_attr == "purchase_order":
        assert sanitized_rec.verified_fields.get("currency") is False
        assert sanitized_rec.verified_fields.get("line_items") is False
    assert len(sanitized.document_conflicts) >= 1

    rec = DecisionOrchestrator().evaluate(sanitized, use_nli=False)
    assert rec.final_decision != DecisionType.APPROVE
    assert len(rec.contradictions) >= 1


def test_p0_clean_erp_bundle_still_approves_and_does_not_fabricate_unchecked_fields():
    """Verify unmodified ERP-matched SYN-INV-000001 client bundle authenticates cleanly and evaluates APPROVE without NLI."""
    from backend.app.services.case_loader import CaseLoader

    base = CaseLoader().get_case("SYN-INV-000001")
    assert base is not None
    erp = TrustedERPLedger()
    erp._ensure_loaded()
    erp_v = erp._vendors[base.vendor.vendor_id]
    clean_client = base.model_copy(deep=True)
    clean_client.is_synthetic = False
    clean_client.workspace_type = "live"
    clean_client.vendor.historical_transaction_count = int(erp_v["historical_transaction_count"])
    clean_client.vendor.historical_dispute_rate = float(erp_v["historical_dispute_rate"])
    clean_client.vendor.historical_invalid_invoice_rate = float(erp_v["historical_invalid_invoice_rate"])
    clean_client.vendor.average_invoice_amount = float(erp_v["average_invoice_amount"])

    sanitized, meta = erp.sanitize_and_authenticate_client_bundle(clean_client)
    assert sanitized.vendor.is_independently_verified is True
    assert sanitized.purchase_order.is_independently_verified is True
    assert sanitized.delivery_receipt.is_independently_verified is True
    assert sanitized.purchase_order.verified_fields.get("line_items") is False

    rec = DecisionOrchestrator().evaluate(sanitized, use_nli=False)
    assert rec.final_decision == DecisionType.APPROVE
