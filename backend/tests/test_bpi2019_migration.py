"""Tests for BPI Challenge 2019 Real-World Dataset Migration, Non-Leaky Features, Models & API Environments."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.database.models import DecisionRecordORM
from backend.app.database.session import SessionLocal
from backend.app.main import app
from backend.app.ml.features import FEATURE_COLUMNS, extract_features_from_case
from backend.app.schemas import DecisionType, PolicyStatus
from backend.app.services.case_loader import CaseLoader
from backend.app.services.decision.orchestrator import DecisionOrchestrator


def test_bpi2019_runtime_fixture_and_zero_fabrication():
    """Verify curated real BPI 2019 cases preserve provenance and never fabricate absent bank/tax fields."""
    settings = get_settings()
    bpi_dir = settings.DATA_DIR / "bpi_2019"
    assert (bpi_dir / "bpi2019_cases.json").exists()
    assert (bpi_dir / "bpi2019_vendor_master.json").exists()
    assert (bpi_dir / "bpi2019_dataset_summary.json").exists()

    summary = json.loads((bpi_dir / "bpi2019_dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["dataset"] == "BPI Challenge 2019"
    assert summary["license"] == "CC BY 4.0"
    assert summary["total_traces"] == 251734
    assert summary["total_events"] == 1595923

    loader = CaseLoader()
    real_cases = loader.list_cases(limit=20, environment="real_world")
    assert len(real_cases) == 20
    assert all(c.case_id.startswith("BPI-") for c in real_cases)
    assert all(c.data_origin == "real_bpi2019" for c in real_cases)

    first_bundle = loader.get_case(real_cases[0].case_id)
    assert first_bundle is not None
    assert first_bundle.is_synthetic is False
    assert first_bundle.data_origin == "real_bpi2019"
    assert first_bundle.invoice.tax_amount is None  # Never fabricated from BPI net worth
    assert first_bundle.vendor is not None and first_bundle.vendor.verified_bank_account is None
    feats = extract_features_from_case(first_bundle)
    assert len(feats) == len(FEATURE_COLUMNS) == 39


def test_bpi2019_models_registry_and_zero_split_leakage():
    """Verify trained BPI 2019 artifacts match unified 39-feature schema and PO-grouped zero-leak audit."""
    settings = get_settings()
    reg = json.loads((settings.MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))
    assert reg["dataset_version"] == "bpi_challenge_2019_v1.0"
    assert reg["feature_schemas"]["risk_features"] == FEATURE_COLUMNS

    audit_path = settings.REPORTS_DIR / "metrics" / "bpi2019_feature_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert audit["purchasing_documents_overlapping_splits"] == 0
        assert audit["chronological_vendor_lag_days_for_outcomes"] == 30


def test_bpi2019_case_loader_isolation():
    """Real-world and synthetic environments stay strictly isolated with zero silent fallback."""
    loader = CaseLoader()
    real_only = loader.list_cases(limit=50, environment="real_world")
    syn_only = loader.list_cases(limit=50, environment="synthetic_testing")

    assert len(real_only) >= 10
    assert all(c.case_id.startswith("BPI-") and c.data_origin == "real_bpi2019" for c in real_only)
    assert any(c.case_id.startswith("DEMO-") for c in syn_only)
    assert all(not c.case_id.startswith("BPI-") for c in syn_only)


def test_bpi2019_orchestrator_and_api_end_to_end_with_live_isolation():
    """Evaluate a real BPI 2019 case end-to-end and verify API endpoints & live DB isolation."""
    loader = CaseLoader()
    real_cases = loader.list_cases(limit=50, environment="real_world")
    clean_bpi = next(
        (loader.get_case(c.case_id) for c in real_cases if c.expected_decision == "APPROVE"),
        None,
    )
    assert clean_bpi is not None

    rec = DecisionOrchestrator().evaluate(clean_bpi, use_nli=False)
    assert rec.workspace_type == "real_world"
    pol7 = next(p for p in rec.policy_evaluations if p.policy_id == "POL-007")
    assert pol7.status == PolicyStatus.NOT_APPLICABLE
    assert rec.final_decision in {DecisionType.APPROVE, DecisionType.MANUAL_REVIEW}

    client = TestClient(app)
    db_before = SessionLocal()
    try:
        live_count_before = db_before.query(DecisionRecordORM).count()
    finally:
        db_before.close()

    r_eval = client.post("/api/decisions/evaluate", json={"case_id": clean_bpi.case_id, "persist": True})
    assert r_eval.status_code == 200
    assert r_eval.json()["workspace_type"] == "real_world"

    db_after = SessionLocal()
    try:
        live_count_after = db_after.query(DecisionRecordORM).count()
    finally:
        db_after.close()
    assert live_count_after == live_count_before

    # Verify new & upgraded endpoints & low latency
    t0 = time.perf_counter()
    r_sum = client.get("/api/dataset/summary")
    r_met = client.get("/api/metrics?workspace_type=real_world")
    r_exp = client.get("/api/experiments/results")
    r_cases = client.get("/api/cases?environment=real_world&limit=20")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert r_sum.status_code == 200
    assert r_sum.json()["summary"]["total_traces"] == 251734
    assert r_met.status_code == 200
    assert r_met.json()["total_decisions"] >= 1
    assert r_exp.status_code == 200
    assert "evaluation_report" in r_exp.json()
    assert r_cases.status_code == 200
    assert all(item["case_id"].startswith("BPI-") for item in r_cases.json())
    assert elapsed_ms < 1500.0
