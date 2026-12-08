"""Comprehensive Phase 2 parameterized unit and integration tests for TrustChain AI."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.database.models import DecisionRecordORM
from backend.app.database.session import DemoSessionLocal
from backend.app.main import app
from backend.app.schemas import (
    DecisionType,
    FeedbackSubmission,
    PolicyStatus,
)
from backend.app.services.case_loader import CaseLoader
from backend.app.services.contradiction.detector import (
    ContradictionDetectionEngine,
    reset_nli_cache,
)
from backend.app.services.decision.orchestrator import DecisionOrchestrator
from backend.app.services.external_adapter import three_way_row_to_case
from backend.app.services.feedback.engine import ControlledRecalibrationEngine

ROOT_DIR = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "fault_mode",
    [
        "improper_provisional_approve",
        "corrupted_provenance_hash",
        "invalid_evidence_reference",
        "contradictory_explanation",
        "policy_version_mismatch",
        "corrupted_model_output",
        "corrupted_confidence_metadata",
        "decision_time_leakage",
        "stale_document",
        "missing_evidence_bypass",
        "unsupported_reject",
    ],
)
def test_self_auditor_intercepts_all_fault_classes(fault_mode: str):
    loader = CaseLoader()
    orch = DecisionOrchestrator()
    # Use DEMO-002 for improper_provisional_approve (policy fail present), DEMO-001 for others
    base_id = "DEMO-002" if fault_mode == "improper_provisional_approve" else "DEMO-001"
    case = copy.deepcopy(loader.get_case(base_id))
    if fault_mode == "missing_evidence_bypass":
        case.purchase_order = None
        case.delivery_receipt = None

    rec = orch.evaluate(case, use_nli=False, inject_fault_mode=fault_mode)
    assert rec.audit_findings.audit_passed is False
    assert rec.audit_findings.override_applied is True
    assert rec.audit_findings.fault_injected == fault_mode
    if fault_mode != "unsupported_reject":
        assert rec.final_decision != DecisionType.APPROVE
    else:
        assert rec.final_decision == DecisionType.MANUAL_REVIEW


def test_confidence_threshold_boundaries_trigger_abstention():
    loader = CaseLoader()
    orch = DecisionOrchestrator()
    case = copy.deepcopy(loader.get_case("DEMO-001"))
    rec_base = orch.evaluate(case, use_nli=False)

    # Just below threshold (0.819 < 0.82) must be rejected by self-auditor if provisional APPROVE
    conf_low = copy.deepcopy(rec_base.confidence_estimate)
    conf_low.decision_confidence = 0.819
    conf_low.confidence_band = "MODERATE"
    conf_low.abstention_recommended = True
    audit_low = orch.self_auditor.audit(
        case=case,
        evidence_objects=rec_base.evidence_objects,
        contradictions=rec_base.contradictions,
        missing_info=rec_base.missing_information,
        policy_results=rec_base.policy_evaluations,
        risk_prediction=rec_base.risk_prediction,
        confidence_estimate=conf_low,
        provisional_decision=DecisionType.APPROVE,
        rationale=rec_base.decision_rationale,
    )
    assert audit_low.override_applied is True
    assert audit_low.audited_decision == DecisionType.MANUAL_REVIEW


def _make_fake_nli_components(logits_rows: list[list[float]] | None = None, raise_on_infer: Exception | None = None):
    import torch

    class _FakeTokenizer:
        def __call__(self, premises, hypotheses, **_kwargs):
            return {"input_ids": [[1] * len(premises)], "attention_mask": [[1] * len(hypotheses)]}

    class _FakeModel:
        config = SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})

        def eval(self):
            return self

        def __call__(self, **_kwargs):
            if raise_on_infer is not None:
                raise raise_on_infer
            rows = logits_rows or [[4.0, -2.0, -2.0], [-2.0, -2.0, 4.0]]
            return SimpleNamespace(logits=torch.tensor(rows, dtype=torch.float32))

    return _FakeTokenizer(), _FakeModel()


def test_nli_vs_offline_fallback_modes(monkeypatch):
    detector = ContradictionDetectionEngine()
    pairs = [
        ("All 20 ordered sensors were delivered in full.", "Five sensors remain undelivered and backordered."),
        ("The invoice carries Net 30 payment terms.", "The vendor headquarters is in Mumbai."),
    ]

    # 1. NLI-enabled execution path using mocked transformer inference interface
    monkeypatch.setenv("ENABLE_NLI_MODEL", "true")
    get_settings.cache_clear()
    reset_nli_cache()
    fake_tok, fake_mod = _make_fake_nli_components()
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: fake_tok)
    monkeypatch.setattr("transformers.AutoModelForSequenceClassification.from_pretrained", lambda *a, **k: fake_mod)

    res_nli, mode_nli = detector.classify_text_pairs(pairs)
    assert mode_nli == "deberta_nli"
    assert res_nli[0]["label"] == "CONTRADICTION"
    assert res_nli[0]["layer"] == "Layer2_DeBERTa_NLI"
    assert res_nli[0]["contradiction_prob"] > 0.9
    assert res_nli[1]["label"] == "NEUTRAL"
    assert res_nli[1]["layer"] == "Layer2_DeBERTa_NLI"
    assert res_nli[1]["neutral_prob"] > 0.9

    # 2. NLI-disabled execution path using genuine deterministic heuristic fallback
    monkeypatch.setenv("ENABLE_NLI_MODEL", "false")
    get_settings.cache_clear()
    reset_nli_cache()

    res_off, mode_off = detector.classify_text_pairs(pairs)
    assert "offline_heuristic_fallback" in mode_off
    assert "NLI model disabled by configuration." in mode_off
    assert mode_off != "deberta_nli"
    assert res_off[0]["label"] == "CONTRADICTION"
    assert res_off[0]["layer"] == "Layer2_Fallback"
    assert res_off[1]["label"] == "NEUTRAL"
    assert res_off[1]["layer"] == "Layer2_Fallback"


def test_nli_load_failure_and_inference_failure_fallback(monkeypatch):
    detector = ContradictionDetectionEngine()
    pairs = [
        ("All 20 ordered sensors were delivered in full.", "Five sensors remain undelivered and backordered."),
        ("The invoice carries Net 30 payment terms.", "The vendor headquarters is in Mumbai."),
    ]

    # 1. Model-loading failure -> explicit fallback reason preserved, never masquerades as DeBERTa
    monkeypatch.setenv("ENABLE_NLI_MODEL", "true")
    get_settings.cache_clear()
    reset_nli_cache()

    def _raise_load(*_args, **_kwargs):
        raise OSError("Local HF snapshot missing")

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", _raise_load)
    monkeypatch.setattr("transformers.AutoModelForSequenceClassification.from_pretrained", _raise_load)

    res_load_fail, mode_load_fail = detector.classify_text_pairs(pairs)
    assert mode_load_fail.startswith("offline_heuristic_fallback")
    assert "Local HF snapshot missing" in mode_load_fail
    assert mode_load_fail != "deberta_nli"
    assert res_load_fail[0]["label"] == "CONTRADICTION"
    assert res_load_fail[0]["layer"] == "Layer2_Fallback"
    assert res_load_fail[1]["label"] == "NEUTRAL"
    assert res_load_fail[1]["layer"] == "Layer2_Fallback"

    # 2. Batch inference failure -> explicit inference error fallback metadata preserved
    reset_nli_cache()
    fake_tok, failing_mod = _make_fake_nli_components(raise_on_infer=RuntimeError("Inference timeout"))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: fake_tok)
    monkeypatch.setattr("transformers.AutoModelForSequenceClassification.from_pretrained", lambda *a, **k: failing_mod)

    res_inf_fail, mode_inf_fail = detector.classify_text_pairs(pairs)
    assert mode_inf_fail.startswith("offline_heuristic_fallback")
    assert "NLI inference error: Inference timeout" in mode_inf_fail
    assert mode_inf_fail != "deberta_nli"
    assert res_inf_fail[0]["label"] == "CONTRADICTION"
    assert res_inf_fail[0]["layer"] == "Layer2_Fallback"
    assert res_inf_fail[1]["label"] == "NEUTRAL"
    assert res_inf_fail[1]["layer"] == "Layer2_Fallback"


@pytest.mark.integration
def test_genuine_deberta_nli_integration():
    """Optional integration test for genuine pretrained DeBERTa NLI inference when cached locally."""
    settings = get_settings()
    if not settings.ENABLE_NLI_MODEL:
        pytest.skip("Skipping genuine DeBERTa integration test while ENABLE_NLI_MODEL=false.")
    hf_hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    snap = hf_hub / "models--cross-encoder--nli-deberta-v3-xsmall" / "snapshots" / settings.NLI_MODEL_REVISION
    if not (snap.exists() and (snap / "model.safetensors").exists()):
        pytest.skip("Skipping genuine DeBERTa integration test: pinned HF cache not present locally.")

    reset_nli_cache()
    detector = ContradictionDetectionEngine()
    pairs = [
        ("All 20 ordered sensors were delivered in full.", "Five sensors remain undelivered and backordered."),
        ("The invoice carries Net 30 payment terms.", "The vendor headquarters is in Mumbai."),
    ]
    res, mode = detector.classify_text_pairs(pairs)
    assert mode == "deberta_nli"
    assert res[0]["label"] == "CONTRADICTION"
    assert res[0]["layer"] == "Layer2_DeBERTa_NLI"
    assert res[1]["layer"] == "Layer2_DeBERTa_NLI"


def test_unseen_uploaded_document_drives_decision_independently():
    unseen_invoice_txt = (
        "Invoice ID: INV-UNSEEN-901\n"
        "Vendor ID: VND-UNSEEN-777\n"
        "Purchase Order ID: PO-UNSEEN-901\n"
        "Invoice Amount: INR 84000.00\n"
        "Tax Amount: INR 15120.00\n"
        "Invoice Date: 2026-12-05\n"
        "Item Count: 12\n"
        "Bank Account: ACCT-UNSEEN-01\n"
    ).encode("utf-8")
    unseen_po_txt = (
        "Purchase Order ID: PO-UNSEEN-901\n"
        "Authorized Vendor ID: VND-UNSEEN-777\n"
        "PO Approved Amount: INR 60000.00\n"
        "Ordered Quantity: 12\n"
        "PO Approval Date: 2026-11-25\n"
        "Purchase Order Status: APPROVED\n"
    ).encode("utf-8")
    unseen_dlv_txt = (
        "Delivery ID: DLV-UNSEEN-901\n"
        "Purchase Order ID: PO-UNSEEN-901\n"
        "Delivered Quantity: 12\n"
        "Delivery Notes: All 12 industrial pumps delivered.\n"
    ).encode("utf-8")
    unseen_insp_txt = (
        "Delivery ID: DLV-UNSEEN-901\n"
        "Inspection Notes: 4 industrial pumps remain undelivered and damaged.\n"
    ).encode("utf-8")

    with TestClient(app) as client:
        # 1. Single invoice upload alone cannot fabricate PO -> MANUAL_REVIEW
        single_up = client.post(
            "/documents/upload",
            files={"file": ("unseen_vendor_invoice.txt", unseen_invoice_txt, "text/plain")},
        )
        assert single_up.status_code == 200
        single_bundle = single_up.json()["parsed_case_bundle"]
        assert single_bundle["purchase_order"] is None
        single_eval = client.post("/decisions/evaluate", json={"case_bundle": single_bundle, "persist": False})
        assert single_eval.status_code == 200
        assert single_eval.json()["final_decision"] == "MANUAL_REVIEW"

        # 2. Multi-document upload with overbilling (+40% over PO) + delivery vs inspection conflict -> never APPROVE
        up = client.post(
            "/documents/upload-bundle",
            files=[
                ("files", ("inv.txt", unseen_invoice_txt, "text/plain")),
                ("files", ("po.txt", unseen_po_txt, "text/plain")),
                ("files", ("dlv.txt", unseen_dlv_txt, "text/plain")),
                ("files", ("insp.txt", unseen_insp_txt, "text/plain")),
            ],
            data={"roles_json": json.dumps(["invoice", "purchase_order", "delivery_receipt", "inspection_report"])},
        )
        assert up.status_code == 200
        up_json = up.json()
        bundle = up_json["parsed_case_bundle"]
        assert bundle is not None
        assert bundle["invoice"]["invoice_id"] == "INV-UNSEEN-901"
        assert bundle["invoice"]["invoice_amount"] == 84000.0

        # Evaluate directly using the uploaded multi-doc CaseBundle (NOT a pre-generated case_id!)
        eval_res = client.post(
            "/decisions/evaluate",
            json={"case_bundle": bundle, "persist": True},
        )
        assert eval_res.status_code == 200
        dec = eval_res.json()
        assert dec["case_id"].startswith("UPLOAD-")
        # Unauthenticated external PO overbill + inspection conflict must never approve (escalates to MANUAL_REVIEW or REJECT)
        assert dec["final_decision"] in {"MANUAL_REVIEW", "REJECT"}
        assert len(dec["contradictions"]) >= 2


def test_feedback_preserves_immutable_audit_record_and_supports_batch_demo():
    with TestClient(app) as client:
        eval_res = client.post(
            "/decisions/evaluate",
            json={"case_id": "DEMO-006", "persist": True},
        )
        dec_id = eval_res.json()["decision_id"]

        db = DemoSessionLocal()
        row_before = db.query(DecisionRecordORM).filter(DecisionRecordORM.decision_id == dec_id).first()
        assert row_before is not None
        orig_json_before = row_before.record_json
        orig_hash_before = row_before.record_hash
        db.close()

        fb_res = client.post(
            f"/decisions/{dec_id}/feedback",
            json={
                "actual_invoice_validity": True,
                "confirmed_fraud": False,
                "actual_policy_compliance": True,
                "corrected_decision": "APPROVE",
                "auditor_notes": "Freight addendum verified in post-audit.",
            },
        )
        assert fb_res.status_code == 200

        db = DemoSessionLocal()
        row_after = db.query(DecisionRecordORM).filter(DecisionRecordORM.decision_id == dec_id).first()
        assert row_after.record_json == orig_json_before
        assert row_after.record_hash == orig_hash_before
        assert row_after.outcome_status == "VERIFIED"
        db.close()

        # Verify integrity passes after feedback
        assert client.post("/audit/verify").json()["chain_valid"] is True

        # Verify batch feedback learning endpoint (preserve original model registry state)
        reg_path = ROOT_DIR / "models" / "model_registry.json"
        orig_reg = reg_path.read_text(encoding="utf-8") if reg_path.exists() else None
        try:
            batch_res = client.post("/feedback/demo-batch")
            assert batch_res.status_code == 200
            assert "recalibration" in batch_res.json()
        finally:
            if orig_reg is not None:
                reg_path.write_text(orig_reg, encoding="utf-8")


def test_recalibration_rejects_degrading_update():
    engine = ControlledRecalibrationEngine()
    # Insufficient feedback -> SKIPPED
    skip_res = engine.recalibrate([], min_feedback_samples=1)
    assert skip_res.status == "SKIPPED"
    assert skip_res.promoted is False

    # Inject corrupted feedback matching clean validation distribution so candidate calibration & coverage degrade
    bad_fb = [
        {
            "feedback_id": f"POISON-INV-{i}",
            "decision_was_correct": False,
            "confidence_components": {
                "base_risk_prob": 0.03 + (i % 5) * 0.01,
                "base_uncertainty": 0.06 + (i % 5) * 0.02,
                "evidence_completeness": 1.0,
                "unresolved_conflict_count": 0.0,
                "max_conflict_severity": 0.0,
                "source_reliability": 0.9405,
                "extraction_uncertainty": 0.03,
                "policy_ambiguity": 0.0,
                "hist_vendor_dispute_rate": 0.05,
                "amount_vs_vendor_avg_ratio": 0.2,
                "tax_anomaly_flag": 0.0,
                "hard_policy_fail_count": 0.0,
                "soft_policy_fail_count": 0.0,
                "provisional_is_approve": 1.0,
                "provisional_is_reject": 0.0,
            },
        }
        for i in range(1500)
    ]
    rej_res = engine.recalibrate(bad_fb, min_feedback_samples=1)
    assert rej_res.promoted is False
    assert rej_res.status == "REJECTED_UPDATE"
    assert rej_res.new_version == rej_res.previous_version


def test_external_three_way_matching_schema_adapter():
    ext_file = ROOT_DIR / "data" / "external" / "three_way_matching_test.json"
    if not ext_file.exists():
        pytest.skip("External three-way matching file not acquired.")
    rows = json.loads(ext_file.read_text(encoding="utf-8"))[:10]
    orch = DecisionOrchestrator()
    for row in rows:
        case, exp_dec = three_way_row_to_case(row)
        assert case.case_id.startswith("EXT-TWM-")
        rec = orch.evaluate(case, use_nli=False)
        assert rec.final_decision.value in {"APPROVE", "REJECT", "MANUAL_REVIEW"}
        assert len(rec.evidence_objects) >= 5


def test_fault_injection_blocked_in_production_and_unknown_policy_intercepted():
    loader = CaseLoader()
    orch = DecisionOrchestrator()
    case = loader.get_case("DEMO-001")
    rec = orch.evaluate(case, use_nli=False)
    pols = copy.deepcopy(rec.policy_evaluations)
    pols[0].status = PolicyStatus.UNKNOWN
    finding = orch.self_auditor.audit(
        case=case,
        evidence_objects=rec.evidence_objects,
        contradictions=rec.contradictions,
        missing_info=rec.missing_information,
        policy_results=pols,
        risk_prediction=rec.risk_prediction,
        confidence_estimate=rec.confidence_estimate,
        provisional_decision=DecisionType.APPROVE,
        rationale=rec.decision_rationale,
    )
    assert finding.override_applied is True
    assert finding.audited_decision == DecisionType.MANUAL_REVIEW

    with patch("backend.app.api.routes.get_settings") as mock_set:
        mock_obj = copy.copy(orch.settings)
        mock_obj.APP_ENV = "production"
        mock_set.return_value = mock_obj
        with TestClient(app) as client:
            res = client.post(
                "/decisions/evaluate",
                json={"case_id": "DEMO-001", "inject_fault_mode": "improper_provisional_approve", "persist": False},
            )
            assert res.status_code == 403
