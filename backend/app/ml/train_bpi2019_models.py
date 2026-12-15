"""Complete Model Training, Calibration, Threshold Optimization & Evaluation on BPI Challenge 2019.

Trains Logistic Regression, Random Forest, and XGBoost on the full 211,379-case BPI Challenge 2019
dataset using chronological + Purchasing-Document-grouped splits to prevent leakage:
  - train (<= 2018-06)
  - validation (2018-07)
  - calibration (2018-08)
  - test (2018-09, untouched until final reporting)
  - feedback_stream (2018-10, chronological outcome feedback evaluation)

Produces versioned joblib artifacts (`risk-v3.0.0-bpi2019`, `conf-v3.0.0-bpi2019`), updates
`models/model_registry.json` with SHA-256 checksums, writes real evaluation reports, and renders
matplotlib figures in `reports/figures/`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_DIR))

from backend.app.ml.confidence_features import (  # noqa: E402
    CONFIDENCE_FEATURES,
    DEFAULT_COST_MATRIX,
    compute_ece,
)
from backend.app.ml.features import FEATURE_COLUMNS  # noqa: E402

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "bpi_challenge_2019"
MODELS_DIR = ROOT_DIR / "models"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"


def _evaluate_binary_model(model: Any, X: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    probs = model.predict_proba(X)[:, 1]
    latency_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(X))
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y, preds, labels=[0, 1])
    return {
        "precision": round(float(precision_score(y, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, probs)), 4),
        "pr_auc": round(float(average_precision_score(y, probs)), 4),
        "brier_score": round(float(brier_score_loss(y, probs)), 4),
        "ece": round(compute_ece(y, probs), 4),
        "avg_inference_ms_per_sample": round(latency_ms, 5),
        "confusion_matrix": cm.tolist(),
    }


def _simulate_bpi_provisional_outcomes(
    X_raw: pd.DataFrame,
    probs: np.ndarray,
    tau_approve: float,
    tau_reject: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate real BPI 2019 pipeline provisional decision rules consistently with PolicyValidationEngine.

    In BPI 2019 structured event schema:
      - POL-007 (vendor bank verification) and POL-013 (VAT tax) are N/A (not fabricated).
      - POL-006 (Goods Receipt matching) applies to 3-way match items (missing GR at IR triggers MANUAL_REVIEW).
      - POL-001 (High-value >50k EUR without SRM completion) -> MANUAL_REVIEW.
      - POL-004 (Duplicate IR) / POL-008/010 (Severe >25% PO net-worth drift / deleted PO) -> REJECT.
    """
    n = len(X_raw)
    hard_fail = (X_raw["rel_amount_diff"].values > 0.25).astype(int)
    # 3-way missing GR at IR or high-value >50k without SRM signoff
    is_3way = (X_raw["is_three_way_after_gr"].values > 0.5) | (X_raw["is_three_way_before_gr"].values > 0.5)
    missing_crit = (
        (is_3way & (X_raw["missing_delivery_flag"].values > 0.5)).astype(int)
        + (X_raw["high_value_no_mgr_approval"].values > 0.5).astype(int)
    )
    soft_fail = (
        (X_raw["is_duplicate_invoice"].values > 0.5).astype(int)
        + ((X_raw["rel_amount_diff"].values > 0.05) & (X_raw["rel_amount_diff"].values <= 0.25)).astype(int)
        + (X_raw["po_is_expired_or_cancelled"].values > 0.5).astype(int)
        + (X_raw["damage_flag"].values > 0.5).astype(int)
        + (X_raw["has_debit_memo"].values > 0.5).astype(int)
    )

    prov = np.full(n, "MANUAL_REVIEW", dtype=object)
    approve_cond = (hard_fail == 0) & (missing_crit == 0) & (soft_fail == 0) & (probs <= tau_approve)
    reject_cond = (hard_fail > 0) | ((missing_crit == 0) & (soft_fail == 0) & (probs >= tau_reject))
    prov[approve_cond] = "APPROVE"
    prov[reject_cond] = "REJECT"
    return prov, hard_fail, soft_fail, missing_crit


def _build_bpi_confidence_meta(
    X_raw: pd.DataFrame,
    probs: np.ndarray,
    y_non_comp: np.ndarray,
    tau_approve: float,
    tau_reject: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    prov, hard_fail, soft_fail, missing_crit = _simulate_bpi_provisional_outcomes(
        X_raw, probs, tau_approve, tau_reject
    )
    auto_mask = (prov == "APPROVE") | (prov == "REJECT")
    is_correct = np.where(
        prov == "APPROVE",
        (y_non_comp == 0).astype(int),
        (y_non_comp == 1).astype(int),
    )

    base_uncertainty = 1.0 - 2.0 * np.abs(probs - 0.5)
    evidence_completeness = np.clip(1.0 - missing_crit / 4.0, 0.25, 1.0)
    conflict_count = (
        (X_raw["rel_amount_diff"].values > 0.05).astype(float)
        + X_raw["is_duplicate_invoice"].values
        + X_raw["has_debit_memo"].values
        + X_raw["damage_flag"].values
        + (X_raw["pre_price_change_count"].values > 0).astype(float)
    )
    max_sev = np.where(
        (X_raw["is_duplicate_invoice"].values > 0) | (X_raw["rel_amount_diff"].values > 0.25),
        1.0,
        np.where(conflict_count > 0, 0.7, 0.0),
    )

    meta_df = pd.DataFrame(
        {
            "base_risk_prob": probs,
            "base_uncertainty": base_uncertainty,
            "evidence_completeness": evidence_completeness,
            "unresolved_conflict_count": conflict_count,
            "max_conflict_severity": max_sev,
            "source_reliability": np.where(X_raw["has_srm_approval"].values > 0.5, 0.90, 0.78),
            "extraction_uncertainty": np.where(missing_crit > 0, 0.18, 0.05),
            "policy_ambiguity": np.where(
                (X_raw["rel_amount_diff"].values > 0.02) & (X_raw["rel_amount_diff"].values <= 0.08),
                0.45,
                0.08,
            ),
            "hist_vendor_dispute_rate": X_raw["hist_vendor_dispute_rate"].values,
            "amount_vs_vendor_avg_ratio": np.clip(X_raw["amount_vs_vendor_avg_ratio"].values / 5.0, 0.0, 2.0),
            "tax_anomaly_flag": X_raw["tax_anomaly_flag"].values,
            "hard_policy_fail_count": hard_fail.astype(float),
            "soft_policy_fail_count": soft_fail.astype(float),
            "provisional_is_approve": (prov == "APPROVE").astype(float),
            "provisional_is_reject": (prov == "REJECT").astype(float),
        }
    )[CONFIDENCE_FEATURES]
    return meta_df, is_correct, auto_mask


def _optimize_thresholds_on_validation(
    X_val: pd.DataFrame,
    val_probs: np.ndarray,
    conf_meta_model: Any,
    y_val: np.ndarray,
    cost_matrix: dict[str, float],
) -> dict[str, Any]:
    n = len(y_val)
    best = None
    sweep_rows = []
    for t_app in (0.04, 0.06, 0.08, 0.10, 0.14):
        for t_rej in (0.55, 0.65, 0.75):
            meta_X_val, _, _ = _build_bpi_confidence_meta(X_val, val_probs, y_val, t_app, t_rej)
            val_conf = conf_meta_model.predict_proba(meta_X_val)[:, 1]
            prov, _, _, _ = _simulate_bpi_provisional_outcomes(X_val, val_probs, t_app, t_rej)
            for t_conf in (0.86, 0.90, 0.93, 0.95):
                decs = prov.copy()
                decs[(decs == "APPROVE") & (val_conf < t_conf)] = "MANUAL_REVIEW"

                fa_cnt = int(np.sum((decs == "APPROVE") & (y_val == 1)))
                fr_cnt = int(np.sum((decs == "REJECT") & (y_val == 0)))
                mr_cnt = int(np.sum(decs == "MANUAL_REVIEW"))
                app_cnt = int(np.sum(decs == "APPROVE"))
                rej_cnt = int(np.sum(decs == "REJECT"))
                correct_auto = int(np.sum(((decs == "APPROVE") & (y_val == 0)) | ((decs == "REJECT") & (y_val == 1))))

                cost = (
                    fa_cnt * cost_matrix["approve_invalid"]
                    + fr_cnt * cost_matrix["reject_valid"]
                    + mr_cnt * cost_matrix["manual_review"]
                ) / n
                coverage = 1.0 - (mr_cnt / n)
                sel_acc = correct_auto / max(1, app_cnt + rej_cnt)
                row = {
                    "tau_approve": t_app,
                    "tau_reject": t_rej,
                    "tau_conf": t_conf,
                    "expected_cost": round(float(cost), 4),
                    "coverage": round(float(coverage), 4),
                    "selective_accuracy": round(float(sel_acc), 4),
                    "fa_per_non_compliant": round(float(fa_cnt / max(1, int(np.sum(y_val == 1)))), 4),
                    "fa_per_approved": round(float(fa_cnt / max(1, app_cnt)), 4),
                    "fr_per_compliant": round(float(fr_cnt / max(1, int(np.sum(y_val == 0)))), 4),
                }
                sweep_rows.append(row)
                if coverage >= 0.65 and (best is None or cost < best["expected_cost"]):
                    best = row
    if best is None:
        best = min(sweep_rows, key=lambda r: r["expected_cost"])
    return {
        "selected": best,
        "cost_matrix": cost_matrix,
        "sweep_top10": sorted(sweep_rows, key=lambda r: r["expected_cost"])[:10],
    }


def _operational_metrics(decs: np.ndarray, y_bad: np.ndarray, cost_matrix: dict[str, float]) -> dict[str, Any]:
    n = len(y_bad)
    app = decs == "APPROVE"
    rej = decs == "REJECT"
    mr = decs == "MANUAL_REVIEW"
    n_app = int(np.sum(app))
    n_rej = int(np.sum(rej))
    n_mr = int(np.sum(mr))
    n_bad = int(np.sum(y_bad == 1))
    n_ok = int(np.sum(y_bad == 0))
    fa = int(np.sum(app & (y_bad == 1)))
    fr = int(np.sum(rej & (y_bad == 0)))
    tp = int(np.sum(rej & (y_bad == 1)))
    tn = int(np.sum(app & (y_bad == 0)))
    auto = n_app + n_rej
    sel_acc = (tp + tn) / max(1, auto)
    cov = auto / n
    cost = (fa * cost_matrix["approve_invalid"] + fr * cost_matrix["reject_valid"] + n_mr * cost_matrix["manual_review"]) / n
    return {
        "n_cases": n,
        "approved_count": n_app,
        "rejected_count": n_rej,
        "manual_review_count": n_mr,
        "automation_coverage": round(float(cov), 4),
        "manual_review_rate": round(float(n_mr / n), 4),
        "selective_accuracy": round(float(sel_acc), 4),
        "false_approval_count": fa,
        "false_approval_rate_of_bad": round(float(fa / max(1, n_bad)), 4),
        "false_approval_rate_of_approved": round(float(fa / max(1, n_app)), 4),
        "false_rejection_count": fr,
        "false_rejection_rate_of_good": round(float(fr / max(1, n_ok)), 4),
        "expected_cost_per_case": round(float(cost), 4),
    }


def _plot_calibration(y_true: np.ndarray, probs_dict: dict[str, np.ndarray], out_path: Path) -> None:
    plt.figure(figsize=(6.8, 5.2), dpi=140)
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    bins = np.linspace(0.0, 1.0, 11)
    for label, probs in probs_dict.items():
        xs, ys = [], []
        for i in range(10):
            m = (probs >= bins[i]) & (probs <= bins[i + 1] if i == 9 else probs < bins[i + 1])
            if np.sum(m) >= 10:
                xs.append(float(np.mean(probs[m])))
                ys.append(float(np.mean(y_true[m])))
        plt.plot(xs, ys, marker="o", lw=2.0, label=label)
    plt.xlabel("Predicted Non-Compliance Probability")
    plt.ylabel("Observed Non-Compliance Frequency")
    plt.title("BPI Challenge 2019 — Test Calibration Reliability Curve")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _plot_risk_coverage(rc_rows: list[dict[str, Any]], out_path: Path) -> None:
    cov = [r["coverage"] * 100.0 for r in rc_rows]
    sel_err = [r["selective_error_rate"] * 100.0 for r in rc_rows]
    plt.figure(figsize=(6.8, 4.8), dpi=140)
    plt.plot(cov, sel_err, marker="s", lw=2.2, color="#2563EB")
    plt.xlabel("Automation Coverage (%)")
    plt.ylabel("Selective Error Rate (%)")
    plt.title("BPI Challenge 2019 — Selective Risk-Coverage Curve (Untouched Test)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _plot_shap(shap_importance: list[dict[str, Any]], out_path: Path) -> None:
    top = shap_importance[:15][::-1]
    labels = [x["feature"] for x in top]
    vals = [x["mean_abs_shap"] for x in top]
    plt.figure(figsize=(7.5, 5.4), dpi=140)
    plt.barh(labels, vals, color="#1D4ED8")
    plt.xlabel("Mean |SHAP Value| (Log-Odds Contribution)")
    plt.title("BPI Challenge 2019 — Top 15 Global Feature Attributions")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _plot_confusion(cm: list[list[int]], title: str, out_path: Path) -> None:
    arr = np.asarray(cm)
    plt.figure(figsize=(5.2, 4.4), dpi=140)
    plt.imshow(arr, cmap="Blues")
    plt.xticks([0, 1], ["Pred Compliant", "Pred Non-Comp"])
    plt.yticks([0, 1], ["Actual Compliant", "Actual Non-Comp"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{arr[i, j]:,}", ha="center", va="center", color="white" if arr[i, j] > arr.max() * 0.5 else "black", fontsize=11, fontweight="bold")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def train_bpi2019_all(seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    for d in (MODELS_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df = pq.read_table(PROCESSED_DIR / "ml_dataset.parquet").to_pandas()
    splits = df["split"].values
    po_groups = df["purchasing_document"].values

    def _get_split(name: str):
        mask = splits == name
        sub = df[mask].reset_index(drop=True)
        return sub[FEATURE_COLUMNS], sub["y_non_compliance"].astype(int).values, sub["purchasing_document"].values, sub

    X_train, y_train, grp_train, df_train = _get_split("train")
    X_val, y_val, grp_val, df_val = _get_split("validation")
    X_cal, y_cal, grp_cal, df_cal = _get_split("calibration")
    X_test, y_test, grp_test, df_test = _get_split("test")
    X_fb, y_fb, grp_fb, df_fb = _get_split("feedback_stream")

    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

    # 1. Logistic Regression (validation-tuned C)
    best_lr, best_lr_pr, best_lr_c = None, -1.0, 0.5
    for c_val in (0.1, 0.5, 1.0):
        lr = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=c_val, random_state=seed)),
            ]
        )
        lr.fit(X_train, y_train)
        pr = average_precision_score(y_val, lr.predict_proba(X_val)[:, 1])
        if pr > best_lr_pr:
            best_lr_pr = pr
            best_lr = lr
            best_lr_c = c_val

    # 2. Random Forest (validation-tuned max_depth)
    best_rf, best_rf_pr, best_rf_depth = None, -1.0, 10
    for max_depth in (8, 12, 16):
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=max_depth,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        pr = average_precision_score(y_val, rf.predict_proba(X_val)[:, 1])
        if pr > best_rf_pr:
            best_rf_pr = pr
            best_rf = rf
            best_rf_depth = max_depth

    # 3. XGBoost (validation-tuned max_depth & lr)
    best_xgb, best_xgb_pr, best_xgb_params = None, -1.0, {}
    for max_depth in (3, 5, 7):
        for lr_rate in (0.05, 0.10):
            xgb = XGBClassifier(
                n_estimators=260,
                max_depth=max_depth,
                learning_rate=lr_rate,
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
                best_xgb_params = {"max_depth": max_depth, "learning_rate": lr_rate}

    candidates = {
        "logistic_regression": best_lr,
        "random_forest": best_rf,
        "xgboost": best_xgb,
    }
    val_comparison = {name: _evaluate_binary_model(mod, X_val, y_val) for name, mod in candidates.items()}

    # Select best base model strictly by validation PR-AUC
    selected_name = max(val_comparison, key=lambda k: val_comparison[k]["pr_auc"])
    selected_base = candidates[selected_name]

    # Probability calibration strictly on calibration split
    cal_sigmoid = CalibratedClassifierCV(FrozenEstimator(selected_base), method="sigmoid")
    cal_sigmoid.fit(X_cal, y_cal)
    cal_isotonic = CalibratedClassifierCV(FrozenEstimator(selected_base), method="isotonic")
    cal_isotonic.fit(X_cal, y_cal)

    sig_val_brier = brier_score_loss(y_val, cal_sigmoid.predict_proba(X_val)[:, 1])
    iso_val_brier = brier_score_loss(y_val, cal_isotonic.predict_proba(X_val)[:, 1])
    # Sigmoid preferred on ties for smooth extrapolation outside calibration empirical steps
    calibration_method = "isotonic" if iso_val_brier + 1e-4 < sig_val_brier else "sigmoid"
    calibrated_model = cal_isotonic if calibration_method == "isotonic" else cal_sigmoid

    # Confidence Meta-Calibrator trained on out-of-fold predictions on calibration split (grouped by PO!)
    oof_cal_probs = np.zeros(len(X_cal), dtype=float)
    gkf = GroupKFold(n_splits=5)
    for tr_idx, va_idx in gkf.split(X_cal, y_cal, groups=grp_cal):
        fold_cal = CalibratedClassifierCV(FrozenEstimator(selected_base), method=calibration_method)
        fold_cal.fit(X_cal.iloc[tr_idx], y_cal[tr_idx])
        oof_cal_probs[va_idx] = fold_cal.predict_proba(X_cal.iloc[va_idx])[:, 1]

    meta_X_cal, meta_y_cal, auto_cal_mask = _build_bpi_confidence_meta(
        X_cal, oof_cal_probs, y_cal, tau_approve=0.12, tau_reject=0.65
    )
    conf_meta_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ]
    )
    conf_meta_model.fit(meta_X_cal[auto_cal_mask], meta_y_cal[auto_cal_mask])

    # Threshold Optimization strictly on Validation split
    val_probs = calibrated_model.predict_proba(X_val)[:, 1]
    threshold_opt = _optimize_thresholds_on_validation(
        X_val, val_probs, conf_meta_model, y_val, DEFAULT_COST_MATRIX
    )
    opt_thresh = threshold_opt["selected"]

    # Refit confidence meta-model on calibration using exact validation-selected (tau_approve, tau_reject)
    meta_X_cal_opt, meta_y_cal_opt, auto_cal_opt = _build_bpi_confidence_meta(
        X_cal, oof_cal_probs, y_cal, tau_approve=opt_thresh["tau_approve"], tau_reject=opt_thresh["tau_reject"]
    )
    conf_meta_model.fit(meta_X_cal_opt[auto_cal_opt], meta_y_cal_opt[auto_cal_opt])

    # UNTOUCHED TEST EVALUATION (20,044 cases across 6,055 POs)
    test_comparison = {name: _evaluate_binary_model(mod, X_test, y_test) for name, mod in candidates.items()}
    test_comparison[f"{selected_name}_calibrated_{calibration_method}"] = _evaluate_binary_model(
        calibrated_model, X_test, y_test
    )

    test_probs = calibrated_model.predict_proba(X_test)[:, 1]
    meta_X_test, meta_y_test, auto_test_mask = _build_bpi_confidence_meta(
        X_test, test_probs, y_test, tau_approve=opt_thresh["tau_approve"], tau_reject=opt_thresh["tau_reject"]
    )
    conf_test_preds = conf_meta_model.predict_proba(meta_X_test)[:, 1]
    meta_y_test_auto = meta_y_test[auto_test_mask]
    conf_test_auto = conf_test_preds[auto_test_mask]
    conf_brier = float(brier_score_loss(meta_y_test_auto, conf_test_auto))
    conf_ece = compute_ece(meta_y_test_auto, conf_test_auto)

    # Risk-coverage curve on automated test decisions
    order = np.argsort(-conf_test_auto)
    risk_coverage = []
    for cov in (0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0):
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

    # Baseline vs Full Pipeline Comparison on Untouched Test
    prov_test, hard_t, soft_t, miss_t = _simulate_bpi_provisional_outcomes(
        X_test, test_probs, opt_thresh["tau_approve"], opt_thresh["tau_reject"]
    )
    # 1. Rule-only baseline (policies without ML risk thresholds)
    rule_decs = np.where(
        hard_t > 0,
        "REJECT",
        np.where((soft_t > 0) | (miss_t > 0), "MANUAL_REVIEW", "APPROVE"),
    )
    # 2. ML-only baseline (raw calibrated risk thresholds without symbolic policy rules/abstention)
    ml_decs = np.where(
        test_probs >= opt_thresh["tau_reject"],
        "REJECT",
        np.where(test_probs <= opt_thresh["tau_approve"], "APPROVE", "MANUAL_REVIEW"),
    )
    # 3. TrustChain Hybrid w/o confidence abstention (prov_test directly)
    # 4. TrustChain Hybrid + Calibrated Confidence Abstention
    full_decs = prov_test.copy()
    full_decs[(full_decs == "APPROVE") & (conf_test_preds < opt_thresh["tau_conf"])] = "MANUAL_REVIEW"

    system_comparison = {
        "rule_only_baseline": _operational_metrics(rule_decs, y_test, DEFAULT_COST_MATRIX),
        "ml_only_baseline": _operational_metrics(ml_decs, y_test, DEFAULT_COST_MATRIX),
        "trustchain_no_conf_abstention": _operational_metrics(prov_test, y_test, DEFAULT_COST_MATRIX),
        "trustchain_full_bpi2019": _operational_metrics(full_decs, y_test, DEFAULT_COST_MATRIX),
    }

    # Global SHAP Attribution
    shap_importance = []
    if selected_name in {"xgboost", "random_forest"}:
        explainer = shap.TreeExplainer(selected_base)
        s_vals = explainer.shap_values(X_test.iloc[:2000])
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
        x_t = scaler.transform(X_test.iloc[:2000])
        mean_abs = np.abs(x_t * clf.coef_[0]).mean(axis=0)
    for col, val in sorted(zip(FEATURE_COLUMNS, mean_abs), key=lambda x: -x[1]):
        shap_importance.append({"feature": col, "mean_abs_shap": round(float(val), 4)})

    # Chronological Outcome Feedback & Safety-Gated Recalibration on feedback_stream (2018-10)
    fb_probs = calibrated_model.predict_proba(X_fb)[:, 1]
    meta_X_fb, meta_y_fb, auto_fb = _build_bpi_confidence_meta(
        X_fb, fb_probs, y_fb, opt_thresh["tau_approve"], opt_thresh["tau_reject"]
    )
    mid = len(X_fb) // 2
    fb_train_X, fb_train_y, fb_train_auto = meta_X_fb.iloc[:mid], meta_y_fb[:mid], auto_fb[:mid]
    fut_X, fut_y, fut_auto = meta_X_fb.iloc[mid:], meta_y_fb[mid:], auto_fb[mid:]
    fut_raw_X, fut_raw_probs, fut_raw_y = X_fb.iloc[mid:].reset_index(drop=True), fb_probs[mid:], y_fb[mid:]

    before_conf = conf_meta_model.predict_proba(fut_X)[:, 1]
    before_brier = float(brier_score_loss(fut_y[fut_auto], before_conf[fut_auto]))
    before_ece = compute_ece(fut_y[fut_auto], before_conf[fut_auto])

    prov_fut, _, _, _ = _simulate_bpi_provisional_outcomes(
        fut_raw_X, fut_raw_probs, opt_thresh["tau_approve"], opt_thresh["tau_reject"]
    )
    decs_before = prov_fut.copy()
    decs_before[(decs_before == "APPROVE") & (before_conf < opt_thresh["tau_conf"])] = "MANUAL_REVIEW"
    ops_before = _operational_metrics(decs_before, fut_raw_y, DEFAULT_COST_MATRIX)

    # Candidate recalibrated confidence model (blended with prior calibration window + incoming Oct feedback batch)
    recal_X = pd.concat([meta_X_cal_opt[auto_cal_opt], fb_train_X[fb_train_auto]], ignore_index=True)
    recal_y = np.concatenate([meta_y_cal_opt[auto_cal_opt], fb_train_y[fb_train_auto]])
    cand_conf_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ]
    )
    cand_conf_model.fit(recal_X, recal_y)
    after_conf = cand_conf_model.predict_proba(fut_X)[:, 1]
    after_brier = float(brier_score_loss(fut_y[fut_auto], after_conf[fut_auto]))
    after_ece = compute_ece(fut_y[fut_auto], after_conf[fut_auto])
    decs_after = prov_fut.copy()
    decs_after[(decs_after == "APPROVE") & (after_conf < opt_thresh["tau_conf"])] = "MANUAL_REVIEW"
    ops_after = _operational_metrics(decs_after, fut_raw_y, DEFAULT_COST_MATRIX)

    accepted_update = (
        after_brier <= before_brier + 0.002
        and ops_after["false_approval_rate_of_bad"] <= ops_before["false_approval_rate_of_bad"] + 1e-6
        and ops_after["automation_coverage"] >= 0.65
    )

    feedback_eval = {
        "feedback_batch_cases": int(mid),
        "future_eval_cases": int(len(X_fb) - mid),
        "before_update": {"brier_score": round(before_brier, 4), "ece": round(before_ece, 4), **ops_before},
        "after_update": {"brier_score": round(after_brier, 4), "ece": round(after_ece, 4), **ops_after},
        "safety_gate_decision": "ACCEPTED" if accepted_update else "REJECTED_ROLLED_BACK",
    }

    # Plots
    _plot_calibration(
        y_test,
        {
            f"Raw {selected_name}": selected_base.predict_proba(X_test)[:, 1],
            f"Calibrated ({calibration_method})": test_probs,
        },
        FIGURES_DIR / "bpi2019_calibration_curve.png",
    )
    _plot_risk_coverage(risk_coverage, FIGURES_DIR / "bpi2019_risk_coverage_curve.png")
    _plot_shap(shap_importance, FIGURES_DIR / "bpi2019_shap_importance.png")
    _plot_confusion(
        test_comparison[f"{selected_name}_calibrated_{calibration_method}"]["confusion_matrix"],
        f"BPI 2019 Test Confusion ({selected_name})",
        FIGURES_DIR / "bpi2019_confusion_matrix.png",
    )

    # Save artifacts & update model_registry.json
    risk_version = "risk-v3.0.0-bpi2019"
    conf_version = "conf-v3.0.0-bpi2019"
    trained_iso = datetime.now(timezone.utc).isoformat()

    joblib.dump(
        {
            "version": risk_version,
            "dataset": "BPI Challenge 2019 (DOI 10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1)",
            "selected_model_name": selected_name,
            "calibration_method": calibration_method,
            "base_model": selected_base,
            "calibrated_model": calibrated_model,
            "feature_columns": FEATURE_COLUMNS,
            "trained_at": trained_iso,
            "seed": seed,
        },
        MODELS_DIR / "risk_model_v1.joblib",
    )
    joblib.dump(
        {
            "version": conf_version,
            "dataset": "BPI Challenge 2019",
            "model": conf_meta_model,
            "feature_columns": CONFIDENCE_FEATURES,
            "trained_at": trained_iso,
            "brier_score": round(conf_brier, 4),
            "ece": round(conf_ece, 4),
        },
        MODELS_DIR / "confidence_model_v1.joblib",
    )
    (MODELS_DIR / "operating_thresholds.json").write_text(
        json.dumps(
            {
                "tau_approve": opt_thresh["tau_approve"],
                "tau_reject": opt_thresh["tau_reject"],
                "tau_conf": opt_thresh["tau_conf"],
                "selected_on": "bpi2019_validation_split_2018_07",
                "cost_matrix": DEFAULT_COST_MATRIX,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    risk_sha = hashlib.sha256((MODELS_DIR / "risk_model_v1.joblib").read_bytes()).hexdigest()
    conf_sha = hashlib.sha256((MODELS_DIR / "confidence_model_v1.joblib").read_bytes()).hexdigest()

    prev_registry = json.loads((MODELS_DIR / "model_registry.json").read_text(encoding="utf-8")) if (MODELS_DIR / "model_registry.json").exists() else {}
    old_history = []
    for item in prev_registry.get("history", []):
        copy_item = dict(item)
        if copy_item.get("status") == "ACTIVE":
            copy_item["status"] = "ARCHIVED_SYNTHETIC_V2"
        old_history.append(copy_item)

    selected_test_metrics = test_comparison[f"{selected_name}_calibrated_{calibration_method}"]
    new_history = [
        {
            "version": risk_version,
            "type": "risk_prediction",
            "dataset": "BPI Challenge 2019 (145,492 settled PO items)",
            "algorithm": f"{selected_name} + {calibration_method}",
            "status": "ACTIVE",
            "metrics": selected_test_metrics,
            "trained_at": trained_iso,
        },
        {
            "version": conf_version,
            "type": "confidence_calibration",
            "dataset": "BPI Challenge 2019",
            "algorithm": "logistic_regression_meta_calibrator",
            "status": "ACTIVE",
            "metrics": {"brier_score": round(conf_brier, 4), "ece": round(conf_ece, 4)},
            "trained_at": trained_iso,
        },
    ] + old_history[:4]

    registry = {
        "active_risk_model": "risk_model_v1.joblib",
        "active_confidence_model": "confidence_model_v1.joblib",
        "dataset_version": "bpi_challenge_2019_v1.0",
        "target_definition": "Post-Invoice-Receipt Procurement Non-Compliance / Reconciliation Risk",
        "artifact_checksums": {
            "risk_model_v1.joblib": risk_sha,
            "confidence_model_v1.joblib": conf_sha,
        },
        "feature_schemas": {
            "risk_features": FEATURE_COLUMNS,
            "confidence_features": CONFIDENCE_FEATURES,
        },
        "history": new_history,
    }
    (MODELS_DIR / "model_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    training_report = {
        "dataset": "BPI Challenge 2019",
        "dataset_doi": "10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
        "license": "CC BY 4.0",
        "target_name": "y_non_compliance (Post-IR SAP cancellation, price/qty rework, block/deletion, >5% drift, or cleared without GR)",
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "calibration": int(len(X_cal)),
            "test": int(len(X_test)),
            "feedback_stream": int(len(X_fb)),
        },
        "selected_model": selected_name,
        "calibration_method": calibration_method,
        "hyperparameters": {
            "logistic_regression": {"C": best_lr_c, "class_weight": "balanced"},
            "random_forest": {"max_depth": best_rf_depth, "n_estimators": 200},
            "xgboost": {**best_xgb_params, "n_estimators": 260, "scale_pos_weight": round(pos_weight, 2)},
        },
        "validation_model_comparison": val_comparison,
        "test_model_comparison": test_comparison,
        "threshold_optimization": threshold_opt,
        "confidence_calibration": {"brier_score": round(conf_brier, 4), "ece": round(conf_ece, 4)},
        "risk_coverage_curve": risk_coverage,
        "global_shap_importance": shap_importance[:20],
        "chronological_feedback_evaluation": feedback_eval,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    # Also update main evaluation & training JSON reports consumed by API /frontend while keeping historical synthetic separate!
    historical_eval_path = METRICS_DIR / "evaluation_report.json"
    historical_syn = {}
    if historical_eval_path.exists():
        try:
            prev_e = json.loads(historical_eval_path.read_text(encoding="utf-8"))
            historical_syn = prev_e.get("historical_synthetic_benchmark") or prev_e.get("system_comparison") or {}
        except Exception:
            pass

    eval_report = {
        "dataset": "BPI Challenge 2019 (Untouched Test Split: 2018-09, n=20,044 PO items across 6,055 POs)",
        "dataset_doi": "10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
        "evaluation_mode": "real_world_procurement_non_compliance",
        "operating_thresholds": opt_thresh,
        "system_comparison": system_comparison,
        "model_comparison": test_comparison,
        "confidence_calibration": {"brier_score": round(conf_brier, 4), "ece": round(conf_ece, 4)},
        "risk_coverage_curve": risk_coverage,
        "historical_synthetic_benchmark": historical_syn,
        "generated_at": trained_iso,
    }

    (METRICS_DIR / "bpi2019_training_report.json").write_text(json.dumps(training_report, indent=2), encoding="utf-8")
    (METRICS_DIR / "training_report.json").write_text(json.dumps(training_report, indent=2), encoding="utf-8")
    (METRICS_DIR / "bpi2019_evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    (METRICS_DIR / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    (METRICS_DIR / "feedback_learning_report.json").write_text(
        json.dumps(
            {
                "dataset": "BPI Challenge 2019 (2018-10 Chronological Feedback Stream)",
                "chronological_evaluation": feedback_eval,
                "generated_at": trained_iso,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return training_report


if __name__ == "__main__":
    rep = train_bpi2019_all()
    print(json.dumps(
        {
            "selected_model": rep["selected_model"],
            "calibration_method": rep["calibration_method"],
            "test_model_comparison": rep["test_model_comparison"],
            "operating_thresholds": rep["threshold_optimization"]["selected"],
            "confidence_calibration": rep["confidence_calibration"],
            "chronological_feedback_evaluation": rep["chronological_feedback_evaluation"],
            "elapsed_seconds": rep["elapsed_seconds"],
        },
        indent=2,
    ))
