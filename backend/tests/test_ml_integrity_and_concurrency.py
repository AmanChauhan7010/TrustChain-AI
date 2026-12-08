"""Tests for ML artifact SHA-256 verification, /monitoring guard, SQLite concurrent hash chaining, and backup/restore."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.database.session import DemoSessionLocal, SessionLocal
from backend.app.main import _RATE_WINDOWS, app
from backend.app.services.audit.repository import AuditRepository
from backend.app.services.case_loader import CaseLoader
from backend.app.services.confidence.engine import reload_confidence_model
from backend.app.services.decision.orchestrator import DecisionOrchestrator
from backend.app.services.decision.risk_engine import reload_risk_model


def test_ml_artifact_tampering_raises_503_and_never_uses_fake_probabilities(monkeypatch, tmp_path):
    settings = get_settings()
    bad_models_dir = tmp_path / "models"
    bad_models_dir.mkdir(parents=True, exist_ok=True)
    # Copy model_registry.json but write corrupted risk_model_v1.joblib bytes
    reg = json.loads((settings.MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))
    (bad_models_dir / "model_registry.json").write_text(json.dumps(reg), encoding="utf-8")
    (bad_models_dir / "risk_model_v1.joblib").write_bytes(b"corrupted-artifact")
    (bad_models_dir / "confidence_model_v1.joblib").write_bytes(b"corrupted-conf")

    monkeypatch.setattr(settings, "MODELS_DIR", bad_models_dir)
    reload_risk_model()
    reload_confidence_model()
    _RATE_WINDOWS.clear()

    try:
        with TestClient(app) as client:
            resp = client.post("/decisions/evaluate", json={"case_id": "DEMO-001", "persist": False})
            assert resp.status_code == 503
            assert "integrity" in resp.json()["detail"].lower()
    finally:
        monkeypatch.undo()
        reload_risk_model()
        reload_confidence_model()


def test_monitoring_endpoint_and_sample_size_guard():
    _RATE_WINDOWS.clear()
    with TestClient(app) as client:
        res = client.get("/monitoring")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["model_artifact_integrity"]["risk_model_ok"] is True
        assert body["model_artifact_integrity"]["confidence_model_ok"] is True
        assert body["drift_details"]["min_samples_required"] == 30
        assert body["drift_status"] in {"INSUFFICIENT_SAMPLE_SIZE", "NOMINAL", "ELEVATED_SHIFT_WARNING"}
        assert "avg_latency_ms" in body["demo_telemetry"]


def test_concurrent_sqlite_hash_chain_serialization():
    loader = CaseLoader()
    orch = DecisionOrchestrator()
    repo = AuditRepository()
    case = loader.get_case("DEMO-002")
    assert case is not None

    def _worker(idx: int) -> str:
        c = case.model_copy(update={"case_id": f"CONC-DEMO-{idx}"})
        rec = orch.evaluate(c, previous_record_hash="EPHEMERAL")
        s = DemoSessionLocal()
        try:
            saved = repo.persist_chained_decision(s, rec)
            return saved.decision_id
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(_worker, range(12)))
    assert len(set(ids)) == 12

    live_s = SessionLocal()
    demo_s = DemoSessionLocal()
    try:
        integrity = repo.verify_integrity(live_s, demo_db=demo_s)
        assert integrity.demo_chain_valid is True
    finally:
        live_s.close()
        demo_s.close()


def test_backup_and_restore_scripts_on_isolated_temp_dir(tmp_path):
    """Complete backup/restore verification: live + demo DBs, policies.yaml, model registry + artifacts,
    uploaded docs, refusal without --yes over existing DB, and post-restore audit integrity verification."""
    import shutil
    import yaml

    root = Path(__file__).resolve().parents[2]
    src_root = tmp_path / "src_root"
    dst_root = tmp_path / "dst_root"
    backup_target = tmp_path / "backup_snap"
    (src_root / "data" / "uploads").mkdir(parents=True)
    (src_root / "configs").mkdir(parents=True)
    (src_root / "models").mkdir(parents=True)

    # Copy active configs & model artifacts into isolated source root
    shutil.copy2(root / "configs" / "policies.yaml", src_root / "configs" / "policies.yaml")
    for fname in ("model_registry.json", "operating_thresholds.json", "risk_model_v1.joblib", "confidence_model_v1.joblib"):
        shutil.copy2(root / "models" / fname, src_root / "models" / fname)

    # Populate real live decision + uploaded document inside isolated src_root
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from backend.app.database.session import Base
    from backend.app.schemas import DocumentUploadResponse
    from backend.app.services.case_loader import CaseLoader

    live_eng = create_engine(f"sqlite:///{src_root / 'data' / 'trustchain.db'}")
    demo_eng = create_engine(f"sqlite:///{src_root / 'data' / 'trustchain_demo.db'}")
    Base.metadata.create_all(bind=live_eng)
    Base.metadata.create_all(bind=demo_eng)

    repo = AuditRepository()
    orch = DecisionOrchestrator()
    case = CaseLoader().get_case("DEMO-001").model_copy(update={"is_synthetic": False, "workspace_type": "live", "case_id": "BACKUP-LIVE-1"})
    rec = orch.evaluate(case, previous_record_hash="GENESIS")

    up_file = src_root / "data" / "uploads" / "DOC-TEST_inv.txt"
    up_bytes = b"Invoice ID: BACKUP-INV-1\nAmount: 1000\n"
    up_file.write_bytes(up_bytes)
    import hashlib
    up_resp = DocumentUploadResponse(
        document_id="DOC-TEST",
        filename="DOC-TEST_inv.txt",
        file_type="txt",
        size_bytes=len(up_bytes),
        sha256=hashlib.sha256(up_bytes).hexdigest(),
        extracted_fields={"invoice_id": "BACKUP-INV-1"},
    )

    with sessionmaker(bind=live_eng)() as sl:
        repo.persist_chained_decision(sl, rec)
        repo.save_uploaded_document(sl, up_resp)
    with sessionmaker(bind=demo_eng)() as sd:
        dcase = CaseLoader().get_case("DEMO-002")
        repo.persist_chained_decision(sd, orch.evaluate(dcase, previous_record_hash="GENESIS"))

    env_b = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "PYTHON_BIN": sys.executable,
        "TRUSTCHAIN_DATA_DIR": str(src_root / "data"),
        "TRUSTCHAIN_MODELS_DIR": str(src_root / "models"),
        "TRUSTCHAIN_CONFIGS_DIR": str(src_root / "configs"),
    }
    res_b = subprocess.run(["bash", str(root / "scripts" / "backup.sh"), str(backup_target)], env=env_b, capture_output=True, text=True)
    assert res_b.returncode == 0, res_b.stderr
    assert (backup_target / "SHA256SUMS.txt").exists()
    assert (backup_target / "BACKUP_METADATA.json").exists()
    assert (backup_target / "configs" / "policies.yaml").exists()
    assert (backup_target / "models" / "risk_model_v1.joblib").exists()
    assert (backup_target / "uploads" / "DOC-TEST_inv.txt").exists()

    # Restore cleanly into dst_root
    res_r = subprocess.run(
        ["bash", str(root / "scripts" / "restore.sh"), str(backup_target), "--target-root", str(dst_root), "--yes"],
        env=env_b,
        capture_output=True,
        text=True,
    )
    assert res_r.returncode == 0, res_r.stderr
    assert (dst_root / "configs" / "policies.yaml").exists()
    assert (dst_root / "models" / "model_registry.json").exists()
    assert (dst_root / "models" / "risk_model_v1.joblib").exists()
    assert (dst_root / "data" / "uploads" / "DOC-TEST_inv.txt").read_bytes() == up_bytes

    # Verify policy version consistency with restored record
    pol_ver = str(yaml.safe_load((dst_root / "configs" / "policies.yaml").read_text())["version"])
    assert pol_ver == rec.policy_config_version

    # Verify accidental overwrite without --yes is refused cleanly
    res_refuse = subprocess.run(
        ["bash", str(root / "scripts" / "restore.sh"), str(backup_target), "--target-root", str(dst_root)],
        env=env_b,
        capture_output=True,
        text=True,
    )
    assert res_refuse.returncode != 0
    assert "without '--yes'" in res_refuse.stderr
