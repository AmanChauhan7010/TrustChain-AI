"""Reproducible ML Risk Prediction & Calibrated Confidence Training Pipeline.

Trains and compares Logistic Regression, Random Forest, and XGBoost on strict
chronological splits (train / validation / calibration / untouched test), calibrates
probabilities, runs cost-sensitive threshold optimization strictly on validation,
trains an independent Decision Confidence Meta-Model aligned with provisional
decision rules, generates SHAP & evaluation plots, and serializes versioned artifacts.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.ml.confidence_features import (
    CONFIDENCE_FEATURES,
    build_confidence_meta_features_batch,
    extract_live_confidence_meta_batch,
    simulate_provisional_outcomes,
)
from backend.app.ml.features import FEATURE_COLUMNS, build_feature_dataframe

DEFAULT_COST_MATRIX = {
    "approve_invalid": 10.0,
    "reject_valid": 4.0,
    "manual_review": 1.5,
    "correct_auto": 0.0,
}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def _evaluate_binary_model(model: Any, X: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    probs = model.predict_proba(X)[:, 1]
    total_ms = (time.perf_counter() - t0) * 1000.0
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y, preds).tolist()
    return {
        "precision": round(float(precision_score(y, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y, probs)), 4),
        "brier_score": round(float(brier_score_loss(y, probs)), 4),
        "ece": round(float(compute_ece(y, probs)), 4),
        "avg_inference_ms_per_sample": round(total_ms / max(len(X), 1), 4),
        "confusion_matrix": cm,
    }


def _build_confidence_meta_features(
    X_raw: pd.DataFrame,
    probs: np.ndarray,
    y_invalid: np.ndarray,
    tau_approve: float = 0.14,
    tau_reject: float = 0.65,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compatibility wrapper returning (meta_df, is_correct) via shared confidence_features."""
    meta_df, is_correct, _ = build_confidence_meta_features_batch(
        X_raw, probs, y_invalid, tau_approve=tau_approve, tau_reject=tau_reject
    )
    return meta_df, is_correct


def _optimize_thresholds_on_validation(
    X_val: pd.DataFrame,
    val_probs: np.ndarray,
    val_conf: np.ndarray,
    y_val_invalid: np.ndarray,
    cost_matrix: dict[str, float],
) -> dict[str, Any]:
    """Select (tau_approve, tau_reject, tau_conf) strictly on validation split using actual provisional hierarchy."""
    best = None
    sweep_rows = []
    n = len(y_val_invalid)
    for t_app in (0.06, 0.08, 0.10, 0.14, 0.18):
        for t_rej in (0.60, 0.65, 0.72):
            prov, _, _, _ = simulate_provisional_outcomes(X_val, val_probs, t_app, t_rej)
            for t_conf in (0.80, 0.84, 0.88, 0.92):
                decs = prov.copy()
                # Confidence abstention downgrades low-confidence APPROVE -> MANUAL_REVIEW
                decs[(decs == "APPROVE") & (val_conf < t_conf)] = "MANUAL_REVIEW"

                fa_cnt = int(np.sum((decs == "APPROVE") & (y_val_invalid == 1)))
                fr_cnt = int(np.sum((decs == "REJECT") & (y_val_invalid == 0)))
                mr_cnt = int(np.sum(decs == "MANUAL_REVIEW"))
                cost = (
                    fa_cnt * cost_matrix["approve_invalid"]
                    + fr_cnt * cost_matrix["reject_valid"]
                    + mr_cnt * cost_matrix["manual_review"]
                ) / n
                coverage = 1.0 - (mr_cnt / n)
                fa_rate_inv = fa_cnt / max(1, int(np.sum(y_val_invalid == 1)))
                fa_rate_app = fa_cnt / max(1, int(np.sum(decs == "APPROVE")))

                row = {
                    "tau_approve": t_app,
                    "tau_reject": t_rej,
                    "tau_conf": t_conf,
                    "expected_cost": round(float(cost), 4),
                    "coverage": round(float(coverage), 4),
                    "fa_per_invalid": round(float(fa_rate_inv), 4),
                    "fa_per_approved": round(float(fa_rate_app), 4),
                    "fr_per_valid": round(float(fr_cnt / max(1, int(np.sum(y_val_invalid == 0)))), 4),
                }
                sweep_rows.append(row)
                if coverage >= 0.65 and (best is None or cost < best["expected_cost"]):
                    best = row

    if best is None:
        best = min(sweep_rows, key=lambda r: r["expected_cost"])
    return {"selected": best, "cost_matrix": cost_matrix, "sweep_top10": sorted(sweep_rows, key=lambda r: r["expected_cost"])[:10]}


def train_all(seed: int = 42) -> dict[str, Any]:
    syn_dir = ROOT_DIR / "data" / "synthetic"
    models_dir = ROOT_DIR / "models"
    metrics_dir = ROOT_DIR / "reports" / "metrics"
    figures_dir = ROOT_DIR / "reports" / "figures"
    for d in (models_dir, metrics_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    vendors_df = pd.read_csv(syn_dir / "vendors.csv")
    invoices_df = pd.read_csv(syn_dir / "invoices.csv")
    pos_df = pd.read_csv(syn_dir / "purchase_orders.csv")
    deliveries_df = pd.read_csv(syn_dir / "delivery_receipts.csv")
    approvals_df = pd.read_csv(syn_dir / "manager_approvals.csv")
    outcomes_df = pd.read_csv(syn_dir / "audit_outcomes.csv")

    X_all = build_feature_dataframe(invoices_df, vendors_df, pos_df, deliveries_df, approvals_df)
    y_invalid = (~outcomes_df["actual_invoice_validity"].astype(bool)).astype(int).values
    y_fraud = outcomes_df["actual_fraud_indicator"].astype(int).values
    splits = invoices_df["split"].values

    train_mask = splits == "train"
    val_mask = splits == "validation"
    cal_mask = splits == "calibration"
    test_mask = splits == "test"

    X_train, y_train = X_all[train_mask], y_invalid[train_mask]
    X_val, y_val = X_all[val_mask], y_invalid[val_mask]
    X_cal, y_cal = X_all[cal_mask], y_invalid[cal_mask]
    X_test, y_test = X_all[test_mask], y_invalid[test_mask]

    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

    # 1. Baseline A: Logistic Regression
    lr_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=seed)),
        ]
    )
    lr_model.fit(X_train, y_train)

    # 2. Baseline B: Random Forest
    best_rf = None
    best_rf_pr = -1.0
    for max_depth in (6, 10, 14):
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=max_depth,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        pr = average_precision_score(y_val, rf.predict_proba(X_val)[:, 1])
        if pr > best_rf_pr:
            best_rf_pr = pr
            best_rf = rf

    # 3. Candidate Primary: XGBoost (cost-sensitive tuning on validation)
    best_xgb = None
    best_xgb_pr = -1.0
    best_xgb_params: dict[str, Any] = {}
    for max_depth in (3, 4, 5):
        for lr in (0.05, 0.08):
            xgb = XGBClassifier(
                n_estimators=220,
                max_depth=max_depth,
                learning_rate=lr,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=4,
            )
            xgb.fit(X_train, y_train)
            pr = average_precision_score(y_val, xgb.predict_proba(X_val)[:, 1])
            if pr > best_xgb_pr:
                best_xgb_pr = pr
                best_xgb = xgb
                best_xgb_params = {"max_depth": max_depth, "learning_rate": lr}

    candidates = {
        "logistic_regression": lr_model,
        "random_forest": best_rf,
        "xgboost": best_xgb,
    }
    val_comparison = {name: _evaluate_binary_model(mod, X_val, y_val) for name, mod in candidates.items()}

    # Objective selection strictly on validation PR-AUC
    selected_name = max(val_comparison, key=lambda k: val_comparison[k]["pr_auc"])
    selected_base = candidates[selected_name]

    # Calibrate on calibration split using FrozenEstimator
    cal_sigmoid = CalibratedClassifierCV(FrozenEstimator(selected_base), method="sigmoid")
    cal_sigmoid.fit(X_cal, y_cal)

    cal_isotonic = CalibratedClassifierCV(FrozenEstimator(selected_base), method="isotonic")
    cal_isotonic.fit(X_cal, y_cal)

    raw_val_brier = brier_score_loss(y_val, selected_base.predict_proba(X_val)[:, 1])
    sig_val_brier = brier_score_loss(y_val, cal_sigmoid.predict_proba(X_val)[:, 1])
    iso_val_brier = brier_score_loss(y_val, cal_isotonic.predict_proba(X_val)[:, 1])
    calibrated_model = cal_isotonic if iso_val_brier <= sig_val_brier else cal_sigmoid
    calibration_method = "isotonic" if iso_val_brier <= sig_val_brier else "sigmoid"

    # Train Fraud Auxiliary Model
    fraud_pos_w = float((y_fraud[train_mask] == 0).sum() / max(1, (y_fraud[train_mask] == 1).sum()))
    fraud_xgb = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.06,
        scale_pos_weight=fraud_pos_w,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    )
    fraud_xgb.fit(X_train, y_fraud[train_mask])

    # 4. Train Calibrated Confidence Model directly on ACTUAL pre-confidence pipeline outputs
    # (out-of-fold risk probabilities + real Extractor/Policy/Missing/Contradiction pipeline)
    oof_cal_probs = np.zeros(len(X_cal), dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    X_cal_reset = X_cal.reset_index(drop=True)
    for tr_idx, va_idx in skf.split(X_cal_reset, y_cal):
        fold_cal = CalibratedClassifierCV(FrozenEstimator(selected_base), method=calibration_method)
        fold_cal.fit(X_cal_reset.iloc[tr_idx], y_cal[tr_idx])
        oof_cal_probs[va_idx] = fold_cal.predict_proba(X_cal_reset.iloc[va_idx])[:, 1]

    # Measure approximation delta vs real pre-confidence pipeline on calibration set
    approx_X_cal, _, _ = build_confidence_meta_features_batch(
        X_cal_reset, oof_cal_probs, y_cal, tau_approve=0.06, tau_reject=0.60
    )
    meta_X_cal, meta_y_cal, auto_cal_mask, _ = extract_live_confidence_meta_batch(
        syn_dir, "calibration", oof_cal_probs, y_cal, tau_approve=0.06, tau_reject=0.60
    )
    batch_vs_live_diff = np.abs(approx_X_cal.values - meta_X_cal.values)
    per_col_max_delta = {
        col: round(float(batch_vs_live_diff[:, j].max()), 4)
        for j, col in enumerate(CONFIDENCE_FEATURES)
    }

    conf_meta_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ]
    )
    conf_meta_model.fit(meta_X_cal[auto_cal_mask], meta_y_cal[auto_cal_mask])

    # 5. Cost-sensitive threshold optimization STRICTLY ON VALIDATION SPLIT
    val_probs = calibrated_model.predict_proba(X_val)[:, 1]
    meta_X_val, _, _, _ = extract_live_confidence_meta_batch(
        syn_dir, "validation", val_probs, y_val, tau_approve=0.06, tau_reject=0.60
    )
    val_conf_preds = conf_meta_model.predict_proba(meta_X_val)[:, 1]
    threshold_opt = _optimize_thresholds_on_validation(
        X_val.reset_index(drop=True), val_probs, val_conf_preds, y_val, DEFAULT_COST_MATRIX
    )
    opt_thresh = threshold_opt["selected"]

    # 6. Final reporting on dev-test split using actual production pre-confidence pipeline
    test_comparison = {name: _evaluate_binary_model(mod, X_test, y_test) for name, mod in candidates.items()}
    test_comparison[f"{selected_name}_calibrated_{calibration_method}"] = _evaluate_binary_model(
        calibrated_model, X_test, y_test
    )
    fraud_test_metrics = _evaluate_binary_model(fraud_xgb, X_test, y_fraud[test_mask])

    test_probs = calibrated_model.predict_proba(X_test)[:, 1]
    meta_X_test, meta_y_test, auto_test_mask, _ = extract_live_confidence_meta_batch(
        syn_dir,
        "test",
        test_probs,
        y_test,
        tau_approve=opt_thresh["tau_approve"],
        tau_reject=opt_thresh["tau_reject"],
    )
    conf_test_preds = conf_meta_model.predict_proba(meta_X_test)[:, 1]
    # Evaluate calibration strictly on automated decisions (APPROVE / REJECT)
    meta_y_test_auto = meta_y_test[auto_test_mask]
    conf_test_auto = conf_test_preds[auto_test_mask]
    conf_brier = float(brier_score_loss(meta_y_test_auto, conf_test_auto))
    conf_ece = compute_ece(meta_y_test_auto, conf_test_auto)

    # Risk-coverage curve on automated decisions in test split
    order = np.argsort(-conf_test_auto)
    risk_coverage = []
    for cov in [0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]:
        k = max(1, int(len(order) * cov))
        sel = order[:k]
        acc = float(np.mean(meta_y_test_auto[sel]))
        risk_coverage.append(
            {
                "coverage": cov,
                "selective_accuracy": round(acc, 4),
                "selective_error_rate": round(1.0 - acc, 4),
                "min_confidence_at_coverage": round(float(conf_test_auto[sel[-1]]), 4),
            }
        )

    # Global SHAP importance
    shap_importance = []
    try:
        if selected_name in {"xgboost", "random_forest"}:
            explainer = shap.TreeExplainer(selected_base)
            s_vals = explainer.shap_values(X_test.iloc[:500])
            if isinstance(s_vals, list):
                s_arr = np.asarray(s_vals[1])
            elif np.asarray(s_vals).ndim == 3:
                s_arr = np.asarray(s_vals)[:, :, 1]
            else:
                s_arr = np.asarray(s_vals)
            mean_abs = np.abs(s_arr).mean(axis=0)
        else:
            scaler = selected_base.named_steps["scaler"]
            clf = selected_base.named_steps["clf"]
            x_t = scaler.transform(X_test.iloc[:500])
            mean_abs = np.abs(x_t * clf.coef_[0]).mean(axis=0)
        for col, val in sorted(zip(FEATURE_COLUMNS, mean_abs), key=lambda x: -x[1]):
            shap_importance.append({"feature": col, "mean_abs_shap": round(float(val), 4)})
    except Exception:
        pass

    risk_version = "risk-v2.0.0"
    conf_version = "conf-v2.0.0"
    joblib.dump(
        {
            "version": risk_version,
            "selected_model_name": selected_name,
            "calibration_method": calibration_method,
            "base_model": selected_base,
            "calibrated_model": calibrated_model,
            "fraud_model": fraud_xgb,
            "feature_columns": FEATURE_COLUMNS,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
        },
        models_dir / "risk_model_v1.joblib",
    )
    joblib.dump(
        {
            "version": conf_version,
            "model": conf_meta_model,
            "feature_columns": CONFIDENCE_FEATURES,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "brier_score": conf_brier,
            "ece": conf_ece,
        },
        models_dir / "confidence_model_v1.joblib",
    )

    opt_thresh = threshold_opt["selected"]
    (models_dir / "operating_thresholds.json").write_text(
        json.dumps(
            {
                "tau_approve": opt_thresh["tau_approve"],
                "tau_reject": opt_thresh["tau_reject"],
                "tau_conf": opt_thresh["tau_conf"],
                "selected_on": "validation_split",
                "cost_matrix": DEFAULT_COST_MATRIX,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _save_training_plots(
        figures_dir=figures_dir,
        candidates=candidates,
        calibrated_model=calibrated_model,
        selected_name=selected_name,
        X_test=X_test,
        y_test=y_test,
        meta_y_test=meta_y_test_auto,
        conf_test_preds=conf_test_auto,
        risk_coverage=risk_coverage,
        shap_importance=shap_importance,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "dataset_splits": {
            "train": int(train_mask.sum()),
            "validation": int(val_mask.sum()),
            "calibration": int(cal_mask.sum()),
            "test": int(test_mask.sum()),
        },
        "class_distribution": {
            "train_invalid_rate": round(float(y_train.mean()), 4),
            "val_invalid_rate": round(float(y_val.mean()), 4),
            "test_invalid_rate": round(float(y_test.mean()), 4),
            "test_fraud_rate": round(float(y_fraud[test_mask].mean()), 4),
        },
        "validation_model_comparison": val_comparison,
        "selected_model": selected_name,
        "calibration_method": calibration_method,
        "raw_vs_calibrated_val_brier": {
            "raw": round(float(raw_val_brier), 4),
            "sigmoid": round(float(sig_val_brier), 4),
            "isotonic": round(float(iso_val_brier), 4),
        },
        "validation_threshold_optimization": threshold_opt,
        "test_model_comparison": test_comparison,
        "fraud_auxiliary_test_metrics": fraud_test_metrics,
        "confidence_model_evaluation": {
            "version": conf_version,
            "training_feature_source": "actual_production_pre_confidence_pipeline (use_nli=False)",
            "tabular_approx_vs_live_max_abs_delta": per_col_max_delta,
            "brier_score": round(conf_brier, 4),
            "ece": round(conf_ece, 4),
            "risk_coverage_curve": risk_coverage,
        },
        "shap_global_importance": shap_importance[:12],
        "model_versions": [
            {
                "version": risk_version,
                "type": "risk_prediction",
                "algorithm": f"{selected_name} + {calibration_method}",
                "status": "ACTIVE",
                "metrics": test_comparison[f"{selected_name}_calibrated_{calibration_method}"],
                "trained_at": datetime.now(timezone.utc).isoformat(),
            },
            {
                "version": conf_version,
                "type": "confidence_calibration",
                "algorithm": "logistic_regression_meta_calibrator",
                "status": "ACTIVE",
                "metrics": {"brier_score": round(conf_brier, 4), "ece": round(conf_ece, 4)},
                "trained_at": datetime.now(timezone.utc).isoformat(),
            },
        ],
    }
    (metrics_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (models_dir / "model_registry.json").write_text(
        json.dumps(
            {
                "active_risk_model": "risk_model_v1.joblib",
                "active_confidence_model": "confidence_model_v1.joblib",
                "history": report["model_versions"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return report


def _save_training_plots(
    figures_dir: Path,
    candidates: dict[str, Any],
    calibrated_model: Any,
    selected_name: str,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    meta_y_test: np.ndarray,
    conf_test_preds: np.ndarray,
    risk_coverage: list[dict[str, Any]],
    shap_importance: list[dict[str, Any]],
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, mod in candidates.items():
        probs = mod.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, probs):.3f})")
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test, probs):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC Curves (Dev Test Split)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()
    axes[1].set_title("Precision-Recall Curves (Dev Test Split)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_pr_curves.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cal_probs = calibrated_model.predict_proba(X_test)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_test, cal_probs, n_bins=10)
    axes[0].plot(mean_pred, frac_pos, marker="o", label=f"{selected_name} calibrated")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Risk Model Calibration Curve")
    axes[0].set_xlabel("Mean Predicted Risk Probability")
    axes[0].set_ylabel("Observed Invalid Rate")
    axes[0].legend()

    c_pos, c_pred = calibration_curve(meta_y_test, conf_test_preds, n_bins=8)
    axes[1].plot(c_pred, c_pos, marker="s", color="#0f766e", label="Confidence Meta-Model")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].set_title("Decision Confidence Reliability Diagram")
    axes[1].set_xlabel("Predicted Decision Confidence")
    axes[1].set_ylabel("Empirical Decision Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "calibration_curves.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    covs = [r["coverage"] * 100 for r in risk_coverage]
    accs = [r["selective_accuracy"] * 100 for r in risk_coverage]
    axes[0].plot(covs, accs, marker="o", color="#1d4ed8")
    axes[0].set_title("Confidence Risk-Coverage Curve (Selective Accuracy)")
    axes[0].set_xlabel("Automation Coverage (%)")
    axes[0].set_ylabel("Selective Decision Accuracy (%)")

    if shap_importance:
        top = shap_importance[:10][::-1]
        axes[1].barh([x["feature"] for x in top], [x["mean_abs_shap"] for x in top], color="#334155")
        axes[1].set_title("Top-10 Mean |SHAP| Feature Contributions")
        axes[1].set_xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(figures_dir / "risk_coverage_shap.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    summary = train_all(seed=42)
    print(
        json.dumps(
            {
                "selected_model": summary["selected_model"],
                "calibration_method": summary["calibration_method"],
                "validation_model_comparison": summary["validation_model_comparison"],
                "validation_threshold_optimization": summary["validation_threshold_optimization"]["selected"],
                "test_model_comparison": summary["test_model_comparison"],
                "confidence_model_evaluation": summary["confidence_model_evaluation"],
            },
            indent=2,
        )
    )
