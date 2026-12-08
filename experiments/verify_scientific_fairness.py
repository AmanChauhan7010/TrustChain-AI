"""Scientific Fairness Verification: Retrospective Phase 1 vs Phase 2 Comparison (Phase 3 Req 1).

Evaluates a Phase-1-equivalent baseline (22 Phase-1 features, Phase-1 thresholds)
and the Phase-2 configuration (28 features, cost-optimized thresholds) on the
IDENTICAL 600 locked evaluation cases (seed=202612), plus matched-coverage comparison,
isolating feature/threshold effects from dataset prevalence differences.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import get_settings
from backend.app.ml.features import FEATURE_COLUMNS, build_feature_dataframe
from backend.app.ml.train_models import compute_ece
from backend.app.schemas import DecisionType
from experiments.run_evaluation import _load_cases_from_dir
from backend.app.services.decision.orchestrator import DecisionOrchestrator

PHASE1_FEATURES = [
    "log_invoice_amount",
    "rel_amount_diff",
    "signed_amount_diff",
    "qty_delivery_ratio",
    "tax_ratio",
    "item_count",
    "hist_vendor_tx_count",
    "hist_vendor_dispute_rate",
    "hist_vendor_invalid_rate",
    "amount_vs_vendor_avg_ratio",
    "vendor_age_days",
    "vendor_is_active",
    "vendor_verified_bank",
    "is_duplicate_invoice",
    "bank_account_changed",
    "bank_change_unapproved",
    "missing_po_flag",
    "missing_delivery_flag",
    "po_vendor_mismatch",
    "po_is_expired_or_cancelled",
    "high_value_no_mgr_approval",
    "damage_flag",
]


def _eval_3class_against_gt(preds: list[str], actual_valid: np.ndarray) -> dict[str, Any]:
    dec = np.array(preds)
    auto = dec != "MANUAL_REVIEW"
    cov = float(np.mean(auto))
    gt = np.where(actual_valid, "APPROVE", "REJECT")
    sel_acc = float(np.mean(dec[auto] == gt[auto])) if np.any(auto) else 0.0
    inv = ~actual_valid
    fa_inv = float(np.mean(dec[inv] == "APPROVE")) if np.any(inv) else 0.0
    app = dec == "APPROVE"
    fa_app = float(np.mean(inv[app])) if np.any(app) else 0.0
    fr = float(np.mean(dec[actual_valid] == "REJECT")) if np.any(actual_valid) else 0.0
    # 2x3 matrix: rows=[Valid, Invalid], cols=[APPROVE, REJECT, MANUAL_REVIEW]
    cm = []
    for mask in (actual_valid, inv):
        cm.append([int(np.sum(dec[mask] == c)) for c in ("APPROVE", "REJECT", "MANUAL_REVIEW")])
    return {
        "automation_coverage": round(cov, 4),
        "manual_review_rate": round(1.0 - cov, 4),
        "selective_accuracy": round(sel_acc, 4),
        "false_approval_per_invalid": round(fa_inv, 4),
        "false_approval_per_approved": round(fa_app, 4),
        "false_rejection_rate": round(fr, 4),
        "confusion_matrix_rows_valid_invalid_cols_app_rej_man": cm,
    }


def run_fairness_verification() -> dict[str, Any]:
    settings = get_settings()
    dev_dir = settings.SYNTHETIC_DATA_DIR
    locked_dir = ROOT_DIR / "data" / "locked_final_eval"

    # Load dev dataset for Phase-1-feature training (same training set as Phase 2 model)
    v_dev = pd.read_csv(dev_dir / "vendors.csv")
    i_dev = pd.read_csv(dev_dir / "invoices.csv")
    p_dev = pd.read_csv(dev_dir / "purchase_orders.csv")
    d_dev = pd.read_csv(dev_dir / "delivery_receipts.csv")
    a_dev = pd.read_csv(dev_dir / "manager_approvals.csv")
    o_dev = pd.read_csv(dev_dir / "audit_outcomes.csv")

    X_dev = build_feature_dataframe(i_dev, v_dev, p_dev, d_dev, a_dev)
    y_dev = (~o_dev["actual_invoice_validity"].astype(bool)).astype(int).values
    splits = i_dev["split"].values

    # Train Phase-1-equivalent model (22 features, sigmoid calibration)
    p1_base = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42)),
    ])
    p1_base.fit(X_dev[splits == "train"][PHASE1_FEATURES], y_dev[splits == "train"])
    p1_cal = CalibratedClassifierCV(FrozenEstimator(p1_base), method="sigmoid")
    p1_cal.fit(X_dev[splits == "calibration"][PHASE1_FEATURES], y_dev[splits == "calibration"])

    # Load Phase-2 active model
    p2_bundle = joblib.load(settings.MODELS_DIR / "risk_model_v1.joblib")
    p2_cal = p2_bundle["calibrated_model"]

    # Load IDENTICAL 600 locked cases
    cases = _load_cases_from_dir(locked_dir, limit=600)
    actual_valid = np.array([bool(c.ground_truth_outcome.actual_invoice_validity) for c in cases])
    y_locked_invalid = (~actual_valid).astype(int)

    # Extract feature matrix for locked 600 cases
    from backend.app.ml.features import extract_features_from_case
    X_locked = pd.DataFrame([extract_features_from_case(c) for c in cases])[FEATURE_COLUMNS]

    p1_probs = p1_cal.predict_proba(X_locked[PHASE1_FEATURES])[:, 1]
    p2_probs = p2_cal.predict_proba(X_locked)[:, 1]

    # Run full TrustChain pipeline with Phase-2 vs Phase-1 risk/thresholds on identical 600 cases
    orch = DecisionOrchestrator()
    p2_decs = []
    p1_thresh_decs = []
    p1_matched_decs = []

    for c, p1p in zip(cases, p1_probs):
        rec = orch.evaluate(c, use_nli=True)
        p2_decs.append(rec.final_decision.value)

        # Emulate Phase 1 decision logic (same policy & contradiction rules, Phase 1 risk & 0.30/0.75 cutoffs)
        has_hard = any(p.status.value == "FAIL" and p.is_hard_block for p in rec.policy_evaluations)
        has_soft = any(p.status.value == "FAIL" and not p.is_hard_block for p in rec.policy_evaluations)
        has_miss = any(m.severity == "HIGH" for m in rec.missing_information)
        has_conf = len(rec.contradictions) > 0
        if has_hard:
            d1 = "REJECT"
            d1_m = "REJECT"
        elif has_miss or has_soft or has_conf:
            d1 = "MANUAL_REVIEW"
            d1_m = "MANUAL_REVIEW"
        else:
            d1 = "REJECT" if p1p >= 0.75 else ("APPROVE" if p1p <= 0.30 else "MANUAL_REVIEW")
            d1_m = "REJECT" if p1p >= 0.65 else ("APPROVE" if p1p <= 0.14 else "MANUAL_REVIEW")
        p1_thresh_decs.append(d1)
        p1_matched_decs.append(d1_m)

    p2_eval = _eval_3class_against_gt(p2_decs, actual_valid)
    p1_eval = _eval_3class_against_gt(p1_thresh_decs, actual_valid)
    p1_matched_eval = _eval_3class_against_gt(p1_matched_decs, actual_valid)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "locked_eval_sample_size": len(cases),
        "locked_invalid_prevalence": round(float(y_locked_invalid.mean()), 4),
        "note": (
            "Evaluates Phase-1-equivalent (22 features, 0.30/0.75 thresholds) vs Phase-2 (28 features, "
            "0.14/0.65 thresholds) on the IDENTICAL 600 locked cases (seed=202612). Note that Phase 1's "
            "originally reported 39.36% FA rate came from an earlier synthetic generator with 18.08% "
            "invalid prevalence (~8.3% unobservable baseline noise), whereas Phase 2 generator has 8.62% "
            "prevalence; this table isolates pure model/feature/threshold effects on identical cases."
        ),
        "binary_risk_comparison_on_identical_600": {
            "phase1_22_features": {
                "pr_auc": round(float(average_precision_score(y_locked_invalid, p1_probs)), 4),
                "roc_auc": round(float(roc_auc_score(y_locked_invalid, p1_probs)), 4),
                "brier_score": round(float(brier_score_loss(y_locked_invalid, p1_probs)), 4),
                "ece": round(float(compute_ece(y_locked_invalid, p1_probs)), 4),
            },
            "phase2_28_features": {
                "pr_auc": round(float(average_precision_score(y_locked_invalid, p2_probs)), 4),
                "roc_auc": round(float(roc_auc_score(y_locked_invalid, p2_probs)), 4),
                "brier_score": round(float(brier_score_loss(y_locked_invalid, p2_probs)), 4),
                "ece": round(float(compute_ece(y_locked_invalid, p2_probs)), 4),
            },
        },
        "end_to_end_on_identical_600": {
            "phase1_features_and_phase1_thresholds": p1_eval,
            "phase1_features_with_phase2_thresholds_matched_cov": p1_matched_eval,
            "phase2_features_and_phase2_thresholds": p2_eval,
        },
    }
    out_path = settings.REPORTS_DIR / "metrics" / "scientific_fairness_comparison.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_fairness_verification(), indent=2))
