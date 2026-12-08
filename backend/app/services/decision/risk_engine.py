"""ML Risk Prediction Engine with cached model loading and local SHAP explanations."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.app.core.config import get_settings
from backend.app.core.exceptions import ModelArtifactIntegrityError
from backend.app.core.logging import get_logger
from backend.app.ml.features import FEATURE_COLUMNS, extract_features_from_case
from backend.app.schemas import CaseBundle, RiskPrediction, ShapFeatureContribution

logger = get_logger(__name__)

_RISK_LOCK = threading.Lock()
_RISK_CACHE: dict[str, Any] = {"loaded": False, "bundle": None, "explainer": None}


def reload_risk_model() -> None:
    with _RISK_LOCK:
        _RISK_CACHE["loaded"] = False
        _RISK_CACHE["bundle"] = None
        _RISK_CACHE["explainer"] = None


def _verify_and_load_risk_bundle() -> tuple[dict[str, Any], Any]:
    settings = get_settings()
    registry_path = settings.MODELS_DIR / "model_registry.json"
    if not registry_path.exists():
        raise ModelArtifactIntegrityError("Model registry missing: cannot verify active risk model.")
    try:
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelArtifactIntegrityError(f"Model registry corrupted: {exc}") from exc

    active_name = str(reg.get("active_risk_model") or "risk_model_v1.joblib")
    model_file = settings.MODELS_DIR / active_name
    if not model_file.exists():
        raise ModelArtifactIntegrityError(f"Registered risk model artifact '{active_name}' not found on disk.")

    checksums = reg.get("artifact_checksums") or {}
    expected_sha = checksums.get(active_name)
    if expected_sha:
        actual_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ModelArtifactIntegrityError(
                f"Risk model '{active_name}' SHA-256 verification failed (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)."
            )

    try:
        bundle = joblib.load(model_file)
    except Exception as exc:
        raise ModelArtifactIntegrityError(f"Failed loading risk model '{active_name}': {exc}") from exc

    if not isinstance(bundle, dict) or "calibrated_model" not in bundle:
        raise ModelArtifactIntegrityError(f"Risk model '{active_name}' has invalid bundle structure.")
    if bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ModelArtifactIntegrityError(
            f"Risk model '{active_name}' feature schema mismatch against FEATURE_COLUMNS."
        )

    explainer = None
    try:
        base = bundle.get("base_model")
        if bundle.get("selected_model_name") in {"xgboost", "random_forest"}:
            import shap

            explainer = shap.TreeExplainer(base)
    except Exception as exc:
        logger.warning(f"SHAP TreeExplainer init warning: {exc}")
    return bundle, explainer


def _get_risk_bundle() -> tuple[dict[str, Any], Any]:
    if _RISK_CACHE["loaded"] and _RISK_CACHE["bundle"] is not None:
        return _RISK_CACHE["bundle"], _RISK_CACHE["explainer"]
    with _RISK_LOCK:
        if _RISK_CACHE["loaded"] and _RISK_CACHE["bundle"] is not None:
            return _RISK_CACHE["bundle"], _RISK_CACHE["explainer"]
        bundle, explainer = _verify_and_load_risk_bundle()
        _RISK_CACHE["bundle"] = bundle
        _RISK_CACHE["explainer"] = explainer
        _RISK_CACHE["loaded"] = True
        return bundle, explainer


class MLRiskPredictionEngine:
    """Predicts calibrated invalid-invoice probability and computes local SHAP contributions."""

    def predict(self, case: CaseBundle) -> RiskPrediction:
        feat_dict = extract_features_from_case(case)
        missing_cols = [c for c in FEATURE_COLUMNS if c not in feat_dict]
        if missing_cols:
            raise ModelArtifactIntegrityError(f"Missing risk feature(s): {missing_cols}")
        X_row = pd.DataFrame([feat_dict])[FEATURE_COLUMNS]
        bundle, explainer = _get_risk_bundle()

        cal_model = bundle["calibrated_model"]
        prob = float(cal_model.predict_proba(X_row)[0, 1])
        top_feats = self._compute_local_shap(X_row, feat_dict, bundle, explainer)
        band = "LOW" if prob < 0.30 else ("HIGH" if prob >= 0.65 else "MODERATE")
        return RiskPrediction(
            model_name=f"{bundle['selected_model_name']}_{bundle['calibration_method']}",
            model_version=str(bundle.get("version", "risk-v1.0.0")),
            invalid_invoice_probability=round(prob, 4),
            predicted_risk_band=band,
            top_features=top_feats,
            feature_vector=feat_dict,
            inference_mode="trained_calibrated_model",
        )

    @staticmethod
    def _compute_local_shap(
        X_row: pd.DataFrame,
        feat_dict: dict[str, float],
        bundle: dict[str, Any],
        explainer: Any,
    ) -> list[ShapFeatureContribution]:
        contribs: list[ShapFeatureContribution] = []
        try:
            if explainer is not None:
                vals = explainer.shap_values(X_row)
                if isinstance(vals, list):
                    # Binary classification RandomForest returns [class0, class1]
                    arr = np.asarray(vals[1])[0]
                elif np.asarray(vals).ndim == 3:
                    arr = np.asarray(vals)[0, :, 1]
                else:
                    arr = np.asarray(vals)[0]
                pairs = sorted(zip(FEATURE_COLUMNS, arr), key=lambda x: abs(float(x[1])), reverse=True)
                for fname, sval in pairs[:8]:
                    sv = float(sval)
                    contribs.append(
                        ShapFeatureContribution(
                            feature=fname,
                            value=round(float(feat_dict[fname]), 4),
                            shap_value=round(sv, 4),
                            direction="INCREASES_RISK" if sv >= 0 else "DECREASES_RISK",
                        )
                    )
                return contribs
        except Exception as exc:
            logger.warning(f"Local SHAP explanation fallback: {exc}")

        # Linear pipeline exact log-odds SHAP contributions: coef_i * (x_scaled_i - mean_scaled_i = x_scaled_i)
        try:
            base = bundle.get("base_model")
            if hasattr(base, "named_steps") and "clf" in base.named_steps:
                scaler = base.named_steps.get("scaler")
                clf = base.named_steps["clf"]
                x_trans = scaler.transform(X_row)[0] if scaler is not None else X_row.values[0]
                coefs = clf.coef_[0]
                arr = x_trans * coefs
                pairs = sorted(zip(FEATURE_COLUMNS, arr), key=lambda x: abs(float(x[1])), reverse=True)
                for fname, sval in pairs[:8]:
                    sv = float(sval)
                    contribs.append(
                        ShapFeatureContribution(
                            feature=fname,
                            value=round(float(feat_dict[fname]), 4),
                            shap_value=round(sv, 4),
                            direction="INCREASES_RISK" if sv >= 0 else "DECREASES_RISK",
                        )
                    )
                return contribs
        except Exception as exc:
            logger.warning(f"Linear SHAP fallback error: {exc}")

        # Fallback by magnitude
        for fname in sorted(FEATURE_COLUMNS, key=lambda f: abs(feat_dict[f]), reverse=True)[:6]:
            contribs.append(
                ShapFeatureContribution(
                    feature=fname,
                    value=round(float(feat_dict[fname]), 4),
                    shap_value=0.0,
                    direction="INCREASES_RISK" if feat_dict[fname] > 0 else "DECREASES_RISK",
                )
            )
        return contribs
