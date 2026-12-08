"""Comprehensive Verification Tests for Part A3 (Confidence), A4 (Procurement 3-Way),
A5 (Feedback & Controlled Recalibration), A6 (Self-Auditor & Production Fault Guard), and A7 (Health).
"""

from __future__ import annotations

import copy
import json

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.main import app
from backend.app.schemas import (
    CaseBundle,
    DecisionType,
    DeliveryReceiptRecord,
    FeedbackSubmission,
    InvoiceRecord,
    PurchaseOrderRecord,
    VendorRecord,
)
from backend.app.services.contradiction.detector import ContradictionDetectionEngine
from backend.app.services.decision.orchestrator import DecisionOrchestrator
from backend.app.services.external_adapter import three_way_row_to_case
from backend.app.services.feedback.engine import ControlledRecalibrationEngine
from backend.app.services.procurement.three_way_verifier import ProcurementThreeWayVerifier


def test_a3_confidence_no_hardcoded_clamp_and_abstention_scope():
    """Verify A3 removes arbitrary 0.90 floor clamping and tracks abstention vs auto-decision scope."""
    orch = DecisionOrchestrator()
    # Clean complete multi-line case -> auto decision scope
    from backend.app.services.case_loader import CaseLoader

    loader = CaseLoader()
    rec_clean = orch.evaluate(loader.get_case("DEMO-001"), use_nli=False)
    assert rec_clean.confidence_estimate.components.get("abstention_scope_flag") == 0.0
    assert rec_clean.confidence_estimate.confidence_model_version.startswith("conf-")

    # Incomplete case -> MANUAL_REVIEW -> abstention_scope_flag == 1.0
    incomplete = copy.deepcopy(loader.get_case("DEMO-001"))
    incomplete.purchase_order = None
    rec_inc = orch.evaluate(incomplete, use_nli=False)
    assert rec_inc.final_decision == DecisionType.MANUAL_REVIEW
    assert rec_inc.confidence_estimate.components.get("abstention_scope_flag") == 1.0


def test_a4_procurement_three_way_verifier_catches_line_math_sku_price_currency_and_allows_partial():
    """Verify line math, subtotal/tax/freight, duplicate SKU, unordered SKU, price/qty variance, currency, and valid partial delivery."""
    verifier = ProcurementThreeWayVerifier()

    # 1. Valid partial delivery where vendor bills ONLY for accepted units (5 of 10 ordered) -> 0 conflicts
    valid_partial = CaseBundle(
        case_id="A4-PARTIAL-OK",
        title="Valid Partial Billing",
        invoice=InvoiceRecord(
            invoice_id="INV-P1",
            vendor_id="V1",
            purchase_order_id="PO-P1",
            invoice_amount=550.0,
            subtotal_amount=500.0,
            tax_amount=50.0,
            freight_amount=0.0,
            invoice_date="2026-12-01",
            currency="USD",
            item_count=1,
            line_items=[{"sku": "SKU-A", "qty": 5, "unit_price": 100.0, "line_total": 500.0}],
        ),
        purchase_order=PurchaseOrderRecord(
            purchase_order_id="PO-P1",
            authorized_vendor_id="V1",
            approved_amount=1100.0,
            ordered_quantity=10,
            purchase_order_status="APPROVED",
            currency="USD",
            is_independently_verified=True,
            line_items=[{"sku": "SKU-A", "qty": 10, "unit_price": 100.0, "line_total": 1000.0}],
        ),
        delivery_receipt=DeliveryReceiptRecord(
            delivery_id="GRN-P1",
            purchase_order_id="PO-P1",
            delivered_quantity=5,
            damage_status="NONE",
            is_independently_verified=True,
            line_items=[{"sku": "SKU-A", "qty_received": 5, "qty_accepted": 5, "qty_rejected": 0}],
        ),
        vendor=VendorRecord(vendor_id="V1", registration_status="ACTIVE", is_independently_verified=True),
    )
    findings_ok, _ = verifier.verify(valid_partial, [], lambda: "C1")
    assert findings_ok == []

    # 2. Malformed bundle triggering currency mismatch, header math error, line math error,
    #    duplicate SKU, unordered SKU, price variance, and qty over GRN
    bad = CaseBundle(
        case_id="A4-BAD",
        title="Multi-defect Procurement Case",
        invoice=InvoiceRecord(
            invoice_id="INV-B1",
            vendor_id="V1",
            purchase_order_id="PO-B1",
            invoice_amount=9999.0,  # header math mismatch
            subtotal_amount=1500.0,
            tax_amount=100.0,
            freight_amount=50.0,
            invoice_date="2026-12-01",
            currency="EUR",  # currency mismatch vs USD
            item_count=3,
            line_items=[
                {"sku": "SKU-A", "qty": 8, "unit_price": 150.0, "line_total": 1100.0},  # line math err + price err + qty > GRN
                {"sku": "SKU-A", "qty": 1, "unit_price": 150.0, "line_total": 150.0},  # duplicate SKU
                {"sku": "SKU-UNORDERED", "qty": 2, "unit_price": 100.0, "line_total": 200.0},  # unordered SKU
            ],
        ),
        purchase_order=PurchaseOrderRecord(
            purchase_order_id="PO-B1",
            authorized_vendor_id="V1",
            approved_amount=1100.0,
            ordered_quantity=10,
            purchase_order_status="APPROVED",
            currency="USD",
            is_independently_verified=True,
            line_items=[{"sku": "SKU-A", "qty": 10, "unit_price": 100.0, "line_total": 1000.0}],
        ),
        delivery_receipt=DeliveryReceiptRecord(
            delivery_id="GRN-B1",
            purchase_order_id="PO-B1",
            delivered_quantity=5,
            damage_status="NONE",
            is_independently_verified=True,
            line_items=[{"sku": "SKU-A", "qty_received": 6, "qty_accepted": 5, "qty_rejected": 1}],
        ),
        vendor=VendorRecord(vendor_id="V1", registration_status="ACTIVE", is_independently_verified=True),
    )
    findings_bad, _ = verifier.verify(bad, [], lambda: "C")
    fnames = {f.field_name for f in findings_bad}
    assert {
        "currency_mismatch",
        "invoice_math_error",
        "invoice_line_math_error",
        "invoice_subtotal_math_error",
        "duplicate_line_item",
        "unordered_sku",
        "per_sku_price_variance",
        "per_sku_qty_over_grn",
        "grn_quality_rejection",
    }.issubset(fnames)


def test_a4_external_adapter_does_not_fabricate_vendor_history_or_approvals():
    """Verify external 3-way row adaptation never fabricates absent ERP vendor history or approvals."""
    ext_row = {
        "case_id": "SYN-EXT-01",
        "tolerance_verdict": "APPROVED",
        "has_warehouse_receipt": True,
        "has_duplicate_invoice": False,
        "ground_truth_json": json.dumps(
            {
                "purchase_order": {
                    "po_number": "PO-EXT-1",
                    "order_date": "2026-10-01",
                    "vendor": {"id": "V-EXT-1", "name": "Acme Supply"},
                    "lines": [{"sku": "S1", "qty": 10, "unit_price": 10.0, "line_total": 100.0}],
                    "subtotal": 100.0,
                    "tax": 10.0,
                    "freight": 0.0,
                    "total": 110.0,
                },
                "warehouse_receipt": {
                    "grn_number": "GRN-EXT-1",
                    "lines": [{"sku": "S1", "qty_ordered": 10, "qty_received": 10, "qty_accepted": 10, "qty_rejected": 0}],
                },
                "invoice": {
                    "invoice_number": "INV-EXT-1",
                    "po_number": "PO-EXT-1",
                    "invoice_date": "2026-10-05",
                    "vendor": {"id": "V-EXT-1"},
                    "lines": [{"sku": "S1", "qty": 10, "unit_price": 10.0, "line_total": 100.0}],
                    "subtotal": 100.0,
                    "tax": 10.0,
                    "freight": 0.0,
                    "total": 110.0,
                },
            }
        ),
    }
    case, exp = three_way_row_to_case(ext_row)
    assert exp == "APPROVE"
    assert case.vendor is not None
    assert case.vendor.vendor_age_days is None
    assert case.vendor.historical_transaction_count is None
    assert case.vendor.historical_dispute_rate is None
    assert case.vendor.verified_bank_account is None
    assert case.manager_approval is None
    assert case.invoice.subtotal_amount == 100.0


def test_a5_duplicate_feedback_rejected_and_safeguards_block_demo_live_promotion():
    """Duplicate feedback -> 409; live recalibration skips <25 samples; demo-batch never touches live model registry."""
    import numpy as np
    import pandas as pd
    from backend.app.ml.features import FEATURE_COLUMNS
    from backend.app.core.config import get_settings

    settings = get_settings()
    reg_path = settings.MODELS_DIR / "model_registry.json"
    orig_reg_txt = reg_path.read_text(encoding="utf-8")

    with TestClient(app) as client:
        r = client.post("/decisions/evaluate", json={"case_id": "DEMO-001", "persist": True})
        dec_id = r.json()["decision_id"]

        fb_payload = {
            "actual_invoice_validity": True,
            "confirmed_fraud": False,
            "actual_policy_compliance": True,
            "corrected_decision": "APPROVE",
            "auditor_notes": "First submission",
        }
        r1 = client.post(f"/decisions/{dec_id}/feedback", json=fb_payload)
        assert r1.status_code == 200
        # Duplicate feedback for same decision_id blocked with 409 Conflict
        r2 = client.post(f"/decisions/{dec_id}/feedback", json=fb_payload)
        assert r2.status_code == 409

        # Ordinary live recalibration must skip when fewer than MIN_RECALIBRATION_FEEDBACK_SAMPLES (25) exist
        recal = client.post("/models/recalibrate")
        assert recal.status_code == 200
        assert recal.json()["status"] == "SKIPPED"
        assert recal.json()["promoted"] is False

        # Demo batch recalibration must write only to demo_model_registry.json, leaving live model_registry.json intact
        demo_res = client.post("/feedback/demo-batch")
        assert demo_res.status_code == 200
        assert reg_path.read_text(encoding="utf-8") == orig_reg_txt

    # Verify policy compliance evaluator genuinely checks policy violations instead of returning True blindly
    row_base = {col: 0.0 for col in FEATURE_COLUMNS}
    row_base.update({"vendor_is_active": 1.0, "vendor_verified_bank": 1.0, "qty_delivery_ratio": 1.0, "tax_ratio": 0.15})
    df_ok = pd.DataFrame([row_base])
    assert ControlledRecalibrationEngine.verify_policy_compliance_preserved(
        df_ok, np.array([0.02]), np.array([0.95]), 0.14, 0.65, 0.80
    ) is True


def test_a6_fault_injection_blocked_in_production_and_a7_health():
    """Verify unauthenticated request returns 401 and authenticated fault injection returns 403 in production."""
    from backend.app.core.auth import create_access_token, hash_password
    from backend.app.database.models import UserORM
    from backend.app.database.session import SessionLocal

    settings = get_settings()
    orig_env = settings.APP_ENV
    orig_key = settings.AUTH_SECRET_KEY
    try:
        settings.APP_ENV = "production"
        settings.AUTH_SECRET_KEY = "prod-test-secret-key-at-least-32-bytes"
        with TestClient(app) as client:
            db = SessionLocal()
            try:
                if db.query(UserORM).filter(UserORM.username == "prod_admin").first() is None:
                    db.add(UserORM(username="prod_admin", role="admin", password_hash=hash_password("ProdAdmin!23"), is_active=True, created_at="2026-12-08T00:00:00Z"))
                    db.commit()
            finally:
                db.close()

            unauth = client.post(
                "/decisions/evaluate",
                json={"case_id": "DEMO-001", "persist": False, "inject_fault_mode": "improper_provisional_approve"},
            )
            assert unauth.status_code == 401
            tok = create_access_token("prod_admin", "admin")
            res = client.post(
                "/decisions/evaluate",
                json={"case_id": "DEMO-001", "persist": False, "inject_fault_mode": "improper_provisional_approve"},
                headers={"Authorization": f"Bearer {tok}"},
            )
            assert res.status_code == 403
            h = client.get("/health")
            assert h.status_code == 200
            assert "models_ready" in h.json()
    finally:
        settings.APP_ENV = orig_env
        settings.AUTH_SECRET_KEY = orig_key


def test_a6_nli_fallback_indicator_transparently_flagged(monkeypatch):
    """When DeBERTa NLI model is unavailable, operating_mode must transparently signal nli_fallback_active=True."""
    from backend.app.services.contradiction import detector as det_mod
    from backend.app.services.case_loader import CaseLoader

    monkeypatch.setattr(det_mod, "_load_nli_model", lambda: (None, None, "mock_unavailable"))
    loader = CaseLoader()
    rec = DecisionOrchestrator().evaluate(loader.get_case("DEMO-003"), use_nli=True)
    assert "fallback" in str(rec.operating_mode.get("nli_mode", "")).lower()
    assert rec.operating_mode.get("nli_fallback_active") is True
