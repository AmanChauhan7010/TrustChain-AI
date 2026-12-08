"""Environment, Model Integrity, & Full-AI vs Degraded-Mode Health Check Script."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _check_node() -> dict[str, object]:
    node_bin = shutil.which("node")
    if not node_bin:
        return {"ok": False, "error": "node binary not found in PATH"}
    try:
        out = subprocess.check_output([node_bin, "--version"], text=True).strip()
        major = int(out.lstrip("v").split(".", 1)[0])
        return {"ok": major >= 18, "version": out}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def main() -> int:
    checks: dict[str, dict[str, object]] = {}

    checks["python_runtime"] = {
        "ok": sys.version_info >= (3, 12),
        "version": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
    }
    checks["node_runtime"] = _check_node()

    req_files = [
        "models/risk_model_v1.joblib",
        "models/confidence_model_v1.joblib",
        "models/operating_thresholds.json",
        "models/model_registry.json",
        "configs/policies.yaml",
        "data/demo_cases/demo_cases.json",
    ]
    missing_files = [p for p in req_files if not (ROOT / p).exists()]
    ml_ok = len(missing_files) == 0
    ml_err = None
    if ml_ok:
        try:
            from backend.app.services.confidence.engine import _verify_and_load_confidence_bundle
            from backend.app.services.decision.risk_engine import _verify_and_load_risk_bundle

            _verify_and_load_risk_bundle()
            _verify_and_load_confidence_bundle()
        except Exception as exc:
            ml_ok = False
            ml_err = str(exc)
    checks["ml_artifacts_and_checksums"] = {"ok": ml_ok, "missing": missing_files, "error": ml_err}

    nli_ok = False
    nli_msg = ""
    try:
        from backend.app.services.contradiction.detector import _load_nli_model

        tok, mod, err = _load_nli_model()
        nli_ok = tok is not None and mod is not None
        nli_msg = "ACTIVE_DEBERTA_NLI (local cache verified)" if nli_ok else f"DEGRADED_HEURISTIC_FALLBACK ({err})"
    except Exception as exc:
        nli_msg = f"DEGRADED_HEURISTIC_FALLBACK ({exc})"
    checks["nli_offline_model"] = {"ok": nli_ok, "mode": nli_msg}

    sqlite_ok = False
    try:
        from sqlalchemy import text
        from backend.app.database.session import SessionLocal

        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db.close()
        sqlite_ok = True
    except Exception:
        sqlite_ok = False
    checks["sqlite_connection"] = {"ok": sqlite_ok}

    core_ok = (
        bool(checks["python_runtime"]["ok"])
        and bool(checks["ml_artifacts_and_checksums"]["ok"])
        and bool(checks["sqlite_connection"]["ok"])
    )
    summary = {
        "full_ai_ready": core_ok and nli_ok,
        "degraded_heuristic_mode_ready": core_ok and not nli_ok,
        "checks": checks,
    }
    print(json.dumps(summary, indent=2))
    return 0 if (core_ok and nli_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
