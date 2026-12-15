"""Shared deterministic feature engineering for ML Risk Prediction.

Used identically in batch training, scientific evaluation, and live API inference
to eliminate train-serving skew and prevent target leakage.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backend.app.schemas import CaseBundle


FEATURE_COLUMNS: list[str] = [
    "log_invoice_amount",
    "rel_amount_diff",
    "signed_amount_diff",
    "qty_delivery_ratio",
    "tax_ratio",
    "tax_anomaly_flag",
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
    # Interaction & anomaly features
    "amount_x_dispute_interaction",
    "new_vendor_spike",
    "elevated_vendor_mild_overbill",
    "unverified_bank_x_amount",
    "vendor_risk_composite",
    # Real-world BPI 2019 SAP procurement process intelligence features
    "is_three_way_after_gr",
    "is_three_way_before_gr",
    "gr_based_inv_verif_flag",
    "pre_price_change_count",
    "pre_qty_change_count",
    "pre_po_to_ir_days",
    "pre_gr_to_ir_days",
    "pre_event_count",
    "has_srm_approval",
    "has_debit_memo",
    "vendor_prior_rework_rate",
]


def extract_features_from_case(case: CaseBundle) -> dict[str, float]:
    """Compute exact ML feature dict from a live CaseBundle."""
    inv = case.invoice
    v = case.vendor
    po = case.purchase_order
    dlv = case.delivery_receipt
    apr = case.manager_approval

    inv_amt = float(inv.invoice_amount)
    po_amt = (
        float(po.approved_amount)
        if (po is not None and po.approved_amount is not None and po.approved_amount > 0)
        else inv_amt
    )
    has_verified_po_amt = po is not None and po.approved_amount is not None and po.approved_amount > 0
    rel_diff = abs(inv_amt - po_amt) / max(po_amt, 1.0) if has_verified_po_amt else 0.5
    signed_diff = (inv_amt - po_amt) / max(po_amt, 1.0) if has_verified_po_amt else 0.0

    ordered_qty = (
        float(po.ordered_quantity)
        if (po is not None and po.ordered_quantity is not None and po.ordered_quantity > 0)
        else float(inv.item_count or 0)
    )
    delivered_qty = (
        float(dlv.delivered_quantity)
        if (dlv is not None and dlv.delivered_quantity is not None)
        else 0.0
    )
    qty_ratio = (
        (delivered_qty / max(ordered_qty, 1.0))
        if (po is not None and po.ordered_quantity is not None and dlv is not None and dlv.delivered_quantity is not None)
        else (0.0 if (dlv is None or dlv.delivered_quantity is None) else 1.0)
    )

    # Note: Missing tax/vendor fields are imputed ONLY inside the ML numeric feature vector
    # and never back-propagated into CaseBundle or EvidenceObject verification records.
    if inv.tax_amount is not None:
        tax_ratio = max(0.0, min(float(inv.tax_amount) / max(inv_amt, 1.0), 1.0))
        tax_anomaly = 1.0 if (tax_ratio < 0.04 or tax_ratio > 0.22) else 0.0
    else:
        tax_ratio = 0.0
        tax_anomaly = 0.0

    hist_tx = float(v.historical_transaction_count) if (v and v.historical_transaction_count is not None) else 0.0
    hist_disp = float(v.historical_dispute_rate) if (v and v.historical_dispute_rate is not None) else 0.15
    hist_inv_rate = float(v.historical_invalid_invoice_rate) if (v and v.historical_invalid_invoice_rate is not None) else 0.15
    hist_avg_amt = (
        float(v.average_invoice_amount)
        if (v and v.average_invoice_amount is not None and v.average_invoice_amount > 0)
        else inv_amt
    )
    amt_vs_avg = min(inv_amt / max(hist_avg_amt, 1.0), 10.0)
    v_age = float(v.vendor_age_days) if (v and v.vendor_age_days is not None) else 0.0
    verified_bank = 1.0 if (v and v.is_independently_verified and v.verified_bank_account is True) else 0.0

    mgr_present = bool(apr and apr.manager_approval_present and apr.is_independently_verified)
    high_val_no_mgr = 1.0 if (inv_amt > 50000.0 and not mgr_present) else 0.0
    log_amt = math.log1p(max(inv_amt, 0.0))

    new_v_spike = 1.0 if (v_age < 120.0 and amt_vs_avg > 1.8) else 0.0
    elevated_mild = 1.0 if (hist_disp > 0.22 and rel_diff > 0.015) else 0.0
    pc = case.process_context or {}
    item_cat = str(pc.get("item_category") or "")

    return {
        "log_invoice_amount": log_amt,
        "rel_amount_diff": min(rel_diff, 5.0),
        "signed_amount_diff": max(-2.0, min(signed_diff, 5.0)),
        "qty_delivery_ratio": min(qty_ratio, 2.0),
        "tax_ratio": tax_ratio,
        "tax_anomaly_flag": tax_anomaly,
        "item_count": float(inv.item_count) if inv.item_count is not None else 0.0,
        "hist_vendor_tx_count": hist_tx,
        "hist_vendor_dispute_rate": hist_disp,
        "hist_vendor_invalid_rate": hist_inv_rate,
        "amount_vs_vendor_avg_ratio": amt_vs_avg,
        "vendor_age_days": v_age,
        "vendor_is_active": 1.0 if (v and v.is_independently_verified and v.registration_status == "ACTIVE") else 0.0,
        "vendor_verified_bank": verified_bank,
        "is_duplicate_invoice": 1.0 if inv.is_duplicate_invoice else 0.0,
        "bank_account_changed": 1.0 if inv.bank_account_changed else 0.0,
        "bank_change_unapproved": 1.0 if (inv.bank_account_changed and not inv.bank_change_approved) else 0.0,
        "missing_po_flag": 1.0 if (po is None or not po.is_independently_verified) else 0.0,
        "missing_delivery_flag": 1.0 if (dlv is None or not dlv.is_independently_verified) else 0.0,
        "po_vendor_mismatch": 1.0 if (po is not None and po.authorized_vendor_id and inv.vendor_id != po.authorized_vendor_id) else 0.0,
        "po_is_expired_or_cancelled": 1.0 if (po is not None and po.purchase_order_status in {"EXPIRED", "CANCELLED"}) else 0.0,
        "high_value_no_mgr_approval": high_val_no_mgr,
        "damage_flag": 1.0 if (dlv is not None and dlv.damage_status not in {None, "NONE"}) else 0.0,
        "amount_x_dispute_interaction": min(rel_diff, 5.0) * hist_disp,
        "new_vendor_spike": new_v_spike,
        "elevated_vendor_mild_overbill": elevated_mild,
        "unverified_bank_x_amount": (1.0 - verified_bank) * log_amt,
        "vendor_risk_composite": 0.5 * hist_disp + 0.5 * hist_inv_rate,
        # Real BPI 2019 SAP procurement process intelligence features
        "is_three_way_after_gr": float(pc.get("is_three_way_after_gr", 1.0 if item_cat == "3-way match, invoice after GR" else 0.0)),
        "is_three_way_before_gr": float(pc.get("is_three_way_before_gr", 1.0 if item_cat == "3-way match, invoice before GR" else 0.0)),
        "gr_based_inv_verif_flag": float(pc.get("gr_based_inv_verif_flag", 1.0 if pc.get("gr_based_inv_verif") else 0.0)),
        "pre_price_change_count": float(pc.get("pre_price_change_count", 0.0)),
        "pre_qty_change_count": float(pc.get("pre_qty_change_count", 0.0)),
        "pre_po_to_ir_days": float(pc.get("pre_po_to_ir_days", 0.0)),
        "pre_gr_to_ir_days": float(pc.get("pre_gr_to_ir_days", -1.0)),
        "pre_event_count": float(pc.get("pre_event_count", 0.0)),
        "has_srm_approval": float(pc.get("has_srm_approval", 1.0 if mgr_present else 0.0)),
        "has_debit_memo": float(pc.get("has_debit_memo", 0.0)),
        "vendor_prior_rework_rate": float(pc.get("vendor_prior_rework_rate", 0.0)),
    }


def build_feature_dataframe(
    invoices_df: pd.DataFrame,
    vendors_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    deliveries_df: pd.DataFrame,
    approvals_df: pd.DataFrame,
) -> pd.DataFrame:
    """Vectorized feature matrix construction from relational tables without leakage."""
    df = invoices_df.merge(
        vendors_df[["vendor_id", "registration_status", "vendor_age_days", "verified_bank_account"]],
        on="vendor_id",
        how="left",
    )
    df = df.merge(
        pos_df[
            [
                "purchase_order_id",
                "approved_amount",
                "ordered_quantity",
                "authorized_vendor_id",
                "purchase_order_status",
            ]
        ],
        on="purchase_order_id",
        how="left",
    )
    df = df.merge(
        deliveries_df[["purchase_order_id", "delivered_quantity", "damage_status"]],
        on="purchase_order_id",
        how="left",
    )
    df = df.merge(
        approvals_df[["invoice_id", "manager_approval_present"]],
        on="invoice_id",
        how="left",
    )

    missing_po = df["approved_amount"].isna()
    missing_deliv = df["delivered_quantity"].isna()

    po_amt = df["approved_amount"].fillna(df["invoice_amount"]).clip(lower=1.0)
    rel_diff = ((df["invoice_amount"] - po_amt).abs() / po_amt).where(~missing_po, 0.5).clip(upper=5.0)
    signed_diff = ((df["invoice_amount"] - po_amt) / po_amt).where(~missing_po, 0.0).clip(lower=-2.0, upper=5.0)

    ordered_qty = df["ordered_quantity"].fillna(df["item_count"]).clip(lower=1.0)
    delivered_qty = df["delivered_quantity"].fillna(0.0)
    qty_ratio = (delivered_qty / ordered_qty).where(~missing_deliv, 0.0).clip(upper=2.0)

    tax_ratio = (df["tax_amount"] / df["invoice_amount"].clip(lower=1.0)).clip(0.0, 1.0)
    hist_avg = df["hist_vendor_avg_amount"].replace(0, np.nan).fillna(df["invoice_amount"]).clip(lower=1.0)
    amt_vs_avg = (df["invoice_amount"] / hist_avg).clip(upper=10.0)
    v_age = df["vendor_age_days"].fillna(0.0).astype(float)
    hist_disp = df["hist_vendor_dispute_rate"].astype(float)
    hist_inv = df["hist_vendor_invalid_rate"].astype(float)
    verified_bank = df["verified_bank_account"].fillna(False).astype(float)
    log_amt = np.log1p(df["invoice_amount"].clip(lower=0.0))
    mgr_ok = df["manager_approval_present"].fillna(False).astype(bool)

    feat = pd.DataFrame(
        {
            "log_invoice_amount": log_amt,
            "rel_amount_diff": rel_diff,
            "signed_amount_diff": signed_diff,
            "qty_delivery_ratio": qty_ratio,
            "tax_ratio": tax_ratio,
            "tax_anomaly_flag": ((tax_ratio < 0.04) | (tax_ratio > 0.22)).astype(float),
            "item_count": df["item_count"].astype(float),
            "hist_vendor_tx_count": df["hist_vendor_tx_count"].astype(float),
            "hist_vendor_dispute_rate": hist_disp,
            "hist_vendor_invalid_rate": hist_inv,
            "amount_vs_vendor_avg_ratio": amt_vs_avg,
            "vendor_age_days": v_age,
            "vendor_is_active": (df["registration_status"] == "ACTIVE").astype(float),
            "vendor_verified_bank": verified_bank,
            "is_duplicate_invoice": df["is_duplicate_invoice"].astype(float),
            "bank_account_changed": df["bank_account_changed"].astype(float),
            "bank_change_unapproved": (df["bank_account_changed"] & (~df["bank_change_approved"])).astype(float),
            "missing_po_flag": missing_po.astype(float),
            "missing_delivery_flag": missing_deliv.astype(float),
            "po_vendor_mismatch": ((~missing_po) & (df["vendor_id"] != df["authorized_vendor_id"])).astype(float),
            "po_is_expired_or_cancelled": df["purchase_order_status"].isin(["EXPIRED", "CANCELLED"]).astype(float),
            "high_value_no_mgr_approval": ((df["invoice_amount"] > 50000.0) & (~mgr_ok)).astype(float),
            "damage_flag": (df["damage_status"].fillna("NONE") != "NONE").astype(float),
            "amount_x_dispute_interaction": rel_diff * hist_disp,
            "new_vendor_spike": ((v_age < 120.0) & (amt_vs_avg > 1.8)).astype(float),
            "elevated_vendor_mild_overbill": ((hist_disp > 0.22) & (rel_diff > 0.015)).astype(float),
            "unverified_bank_x_amount": (1.0 - verified_bank) * log_amt,
            "vendor_risk_composite": 0.5 * hist_disp + 0.5 * hist_inv,
            "is_three_way_after_gr": 0.0,
            "is_three_way_before_gr": 0.0,
            "gr_based_inv_verif_flag": 0.0,
            "pre_price_change_count": 0.0,
            "pre_qty_change_count": 0.0,
            "pre_po_to_ir_days": 0.0,
            "pre_gr_to_ir_days": -1.0,
            "pre_event_count": 0.0,
            "has_srm_approval": mgr_ok.astype(float),
            "has_debit_memo": 0.0,
            "vendor_prior_rework_rate": 0.0,
        }
    )
    return feat[FEATURE_COLUMNS]
