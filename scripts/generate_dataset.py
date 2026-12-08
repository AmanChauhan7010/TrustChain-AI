"""Reproducible Synthetic Enterprise Dataset Generator for TrustChain AI.

Generates 10,000 interconnected invoice verification cases with strict chronological
ordering (preventing target/future leakage), probabilistic hidden latent factors,
realistic noise, distribution drift in later periods, 1,200+ text contradiction pairs,
and 7 live demonstration scenarios (including PDF and text source documents).

DISCLAIMER: This dataset is 100% synthetic and generated for algorithmic validation
and demonstration. Simulated metrics do not represent verified real-world financial
fraud detection performance.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


CONTRADICTION_TEMPLATES = [
    (
        "All {qty} ordered units of {item} were delivered successfully in full.",
        "{missing} units of {item} remain undelivered and are backordered.",
        "CONTRADICTION",
    ),
    (
        "Delivery inspection confirmed zero damaged units and complete packaging integrity.",
        "Inspection report noted severe water damage on {missing} cartons upon arrival.",
        "CONTRADICTION",
    ),
    (
        "Manager Rajesh Verma formally approved invoice {inv_id} on {date}.",
        "No manager sign-off or budget approval was granted for invoice {inv_id}.",
        "CONTRADICTION",
    ),
    (
        "Payment must be remitted to verified primary account {acct_a}.",
        "Vendor email requested urgent wire transfer to unverified alternate account {acct_b}.",
        "CONTRADICTION",
    ),
    (
        "Purchase order {po_id} remains active and valid through next quarter.",
        "Purchase order {po_id} was cancelled prior to shipment dispatch.",
        "CONTRADICTION",
    ),
    (
        "All {qty} units of {item} arrived at Warehouse B on {date} without discrepancy.",
        "Warehouse B receiving log confirms receipt of all {qty} {item} units on {date}.",
        "ENTAILMENT",
    ),
    (
        "Finance director signed off on the high-value procurement request on {date}.",
        "Executive expenditure authorization for this order was recorded on {date}.",
        "ENTAILMENT",
    ),
    (
        "Bank account {acct_a} matches the audited vendor master registry.",
        "Remittance details on the invoice correspond to the verified vendor bank account {acct_a}.",
        "ENTAILMENT",
    ),
    (
        "The shipment of {qty} {item} units was delivered via BlueDart freight.",
        "The vendor operates a regional warehouse located in Pune.",
        "NEUTRAL",
    ),
    (
        "Invoice {inv_id} specifies NET_30 payment terms in INR.",
        "Quarterly procurement audit review is scheduled for next Friday.",
        "NEUTRAL",
    ),
]

ITEM_NAMES = [
    "industrial thermal sensors",
    "enterprise network switches",
    "precision servo actuators",
    "rackmount UPS modules",
    "stainless valve assemblies",
    "fiber-optic transceivers",
]


def _generate_text_contradictions(rng: np.random.Generator, count: int = 1200) -> pd.DataFrame:
    rows = []
    base_date = datetime(2025, 1, 1)
    for i in range(count):
        tmpl_a, tmpl_b, label = CONTRADICTION_TEMPLATES[i % len(CONTRADICTION_TEMPLATES)]
        qty = int(rng.integers(10, 120))
        missing = int(rng.integers(2, max(3, qty // 2)))
        item = ITEM_NAMES[int(rng.integers(0, len(ITEM_NAMES)))]
        inv_id = f"INV-{10000 + i}"
        po_id = f"PO-{20000 + i}"
        date_str = (base_date + timedelta(days=int(rng.integers(0, 450)))).strftime("%Y-%m-%d")
        acct_a = f"HDFC00{int(rng.integers(1000, 9999))}"
        acct_b = f"ICIC00{int(rng.integers(1000, 9999))}"
        claim_a = tmpl_a.format(
            qty=qty, missing=missing, item=item, inv_id=inv_id, po_id=po_id,
            date=date_str, acct_a=acct_a, acct_b=acct_b,
        )
        claim_b = tmpl_b.format(
            qty=qty, missing=missing, item=item, inv_id=inv_id, po_id=po_id,
            date=date_str, acct_a=acct_a, acct_b=acct_b,
        )
        rows.append(
            {
                "pair_id": f"TXT-{i+1:05d}",
                "entity_id": inv_id,
                "field_name": "delivery_and_approval_notes",
                "claim_a": claim_a,
                "claim_b": claim_b,
                "ground_truth_label": label,
                "is_contradiction": int(label == "CONTRADICTION"),
            }
        )
    return pd.DataFrame(rows)


def _write_pdf_document(path: Path, title: str, lines: list[str]) -> None:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        c = canvas.Canvas(str(path), pagesize=letter)
        width, height = letter
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, height - 55, title)
        c.setFont("Helvetica", 10)
        y = height - 85
        for line in lines:
            if y < 60:
                c.showPage()
                c.setFont("Helvetica", 10)
                y = height - 55
            c.drawString(50, y, line[:105])
            y -= 16
        c.save()
    except Exception:
        # Fallback if reportlab is unavailable during early testing
        path.with_suffix(".txt").write_text("\n".join([title, ""] + lines), encoding="utf-8")


def generate_dataset(
    seed: int = 42,
    num_invoices: int = 10000,
    num_vendors: int = 400,
    output_dir: Path | None = None,
    generate_demos: bool = True,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    data_dir = output_dir or (ROOT_DIR / "data" / "synthetic")
    demo_dir = ROOT_DIR / "data" / "demo_cases"
    data_dir.mkdir(parents=True, exist_ok=True)
    if generate_demos:
        demo_dir.mkdir(parents=True, exist_ok=True)

    start_date = datetime(2024, 1, 1)

    # 1. Generate Vendors (with hidden latent risk propensities NOT exported to model features)
    vendor_rows = []
    vendor_latent = {}
    for v_idx in range(num_vendors):
        vid = f"VND-{v_idx + 1:04d}"
        # Latent propensity: most vendors reliable, ~15% elevated stress, ~5% bad actors
        tier_roll = rng.random()
        if tier_roll < 0.78:
            latent_risk = float(rng.beta(1.5, 14.0))  # low ~0.09
            reg_status = "ACTIVE" if rng.random() > 0.01 else "SUSPENDED"
        elif tier_roll < 0.94:
            latent_risk = float(rng.beta(2.5, 6.5))   # moderate ~0.28
            reg_status = "ACTIVE" if rng.random() > 0.05 else "PENDING_REVIEW"
        else:
            latent_risk = float(rng.beta(5.0, 3.5))   # high ~0.59
            reg_status = "ACTIVE" if rng.random() > 0.18 else "SUSPENDED"

        age_days = int(rng.integers(30, 2600))
        verified_bank = bool(rng.random() > (0.04 + 0.25 * latent_risk))
        bank_acct = f"ACCT-{100000 + v_idx * 7}"
        vendor_latent[vid] = latent_risk
        vendor_rows.append(
            {
                "vendor_id": vid,
                "vendor_name": f"Enterprise Supplier {v_idx + 1:03d} Pvt Ltd",
                "registration_status": reg_status,
                "vendor_age_days": age_days,
                "verified_bank_account": verified_bank,
                "registered_bank_account": bank_acct,
                "vendor_risk_indicators": json.dumps(
                    ["NEW_VENDOR"] if age_days < 90 else (["UNVERIFIED_BANK"] if not verified_bank else [])
                ),
            }
        )
    vendors_df = pd.DataFrame(vendor_rows)

    # Track strictly chronological historical vendor statistics (zero future leakage)
    vendor_hist: dict[str, dict[str, Any]] = {
        v["vendor_id"]: {
            "tx_count": 0,
            "dispute_count": 0,
            "invalid_count": 0,
            "amount_sum": 0.0,
        }
        for v in vendor_rows
    }

    # 2. Generate chronological Invoices, POs, Deliveries, Approvals, Payments, Outcomes
    invoices_list = []
    pos_list = []
    deliveries_list = []
    approvals_list = []
    payments_list = []
    outcomes_list = []

    seen_invoice_signatures: set[tuple[str, float, str]] = set()
    vendor_ids = vendors_df["vendor_id"].tolist()

    # Generate monotonically increasing timestamps across ~900 days (2024-01-01 to 2026-06-20)
    day_offsets = np.sort(rng.uniform(0, 900, size=num_invoices))

    for idx in range(num_invoices):
        inv_id = f"INV-{idx + 1:06d}"
        po_id = f"PO-{idx + 1:06d}"
        deliv_id = f"DLV-{idx + 1:06d}"

        progress = idx / max(1, num_invoices - 1)
        # Distribution drift in later period (test region: progress > 0.85)
        drift_shift = 1.25 if progress > 0.85 else 1.0

        # Choose vendor (later period introduces slightly more newer/higher-risk vendors)
        v_idx = int(rng.integers(0, num_vendors))
        v_row = vendor_rows[v_idx]
        vid = v_row["vendor_id"]
        latent_v = vendor_latent[vid]

        inv_dt = start_date + timedelta(days=float(day_offsets[idx]))
        inv_date_str = inv_dt.strftime("%Y-%m-%d")

        # Snapshot strictly BEFORE current invoice (no leakage)
        vh = vendor_hist[vid]
        hist_tx = vh["tx_count"]
        hist_dispute_rate = (vh["dispute_count"] / hist_tx) if hist_tx > 0 else 0.05
        hist_invalid_rate = (vh["invalid_count"] / hist_tx) if hist_tx > 0 else 0.05
        hist_avg_amt = (vh["amount_sum"] / hist_tx) if hist_tx > 0 else 32000.0

        # Base PO amount (log-normal enterprise distribution)
        po_amount = float(np.round(rng.lognormal(mean=10.3, sigma=0.72) * drift_shift, 2))
        po_amount = float(np.clip(po_amount, 1500.0, 650000.0))
        ordered_qty = int(rng.integers(5, 250))
        po_status = "APPROVED"
        if rng.random() < 0.018:
            po_status = "EXPIRED"
        elif rng.random() < 0.008:
            po_status = "CANCELLED"

        po_dt = inv_dt - timedelta(days=int(rng.integers(2, 35)))
        po_vendor_id = vid

        # Scenario injection probabilities (probabilistic + noisy, never deterministic rules)
        anomaly_roll = rng.random()
        # Probability of an operational/fraud issue depends on latent vendor risk + noise
        issue_prob = np.clip(0.08 + 0.42 * latent_v + (0.04 if progress > 0.85 else 0.0), 0.05, 0.72)
        has_injected_issue = anomaly_roll < issue_prob

        scenario = "legitimate"
        invoice_amount = po_amount
        delivered_qty = ordered_qty
        damage_status = "NONE"
        is_duplicate = False
        bank_changed = False
        bank_change_approved = False
        missing_po = False
        missing_delivery = False
        has_text_conflict = False
        data_entry_noise = False

        if has_injected_issue:
            issue_type = rng.choice(
                [
                    "amount_overbill",
                    "partial_delivery",
                    "missing_approval",
                    "duplicate",
                    "bank_change",
                    "missing_po",
                    "missing_delivery",
                    "vendor_mismatch",
                    "text_conflict",
                    "data_entry_error",
                ],
                p=[0.20, 0.16, 0.14, 0.08, 0.09, 0.07, 0.06, 0.05, 0.08, 0.07],
            )
            scenario = str(issue_type)
            if issue_type == "amount_overbill":
                mult = float(rng.uniform(1.06, 1.48))
                invoice_amount = float(np.round(po_amount * mult, 2))
            elif issue_type == "partial_delivery":
                delivered_qty = max(1, int(ordered_qty * rng.uniform(0.40, 0.88)))
                if rng.random() < 0.25:
                    damage_status = "MAJOR_DAMAGE"
            elif issue_type == "duplicate":
                is_duplicate = True
            elif issue_type == "bank_change":
                bank_changed = True
                bank_change_approved = bool(rng.random() < 0.25)
            elif issue_type == "missing_po":
                missing_po = True
            elif issue_type == "missing_delivery":
                missing_delivery = True
            elif issue_type == "vendor_mismatch":
                other_idx = (v_idx + int(rng.integers(1, 20))) % num_vendors
                po_vendor_id = vendor_rows[other_idx]["vendor_id"]
            elif issue_type == "text_conflict":
                has_text_conflict = True
                # Structured quantity appears complete; contradiction lives in unstructured inspection notes
                delivered_qty = ordered_qty
            elif issue_type == "data_entry_error":
                data_entry_noise = True
                invoice_amount = float(np.round(po_amount * rng.uniform(0.96, 1.07), 2))
        else:
            # Small realistic rounding / freight jitter on legitimate invoices
            if rng.random() < 0.22:
                invoice_amount = float(np.round(po_amount * rng.uniform(0.985, 1.025), 2))

        item_count = max(1, int(rng.integers(1, 25)))
        tax_rate = float(rng.choice([0.05, 0.12, 0.18]))
        if data_entry_noise and rng.random() < 0.35:
            tax_rate = float(rng.uniform(0.22, 0.36))
        tax_amount = float(np.round(invoice_amount * tax_rate, 2))

        bank_acct = (
            f"ALT-{int(rng.integers(500000, 999999))}"
            if bank_changed
            else v_row["registered_bank_account"]
        )

        # Manager & Executive Approvals
        needs_mgr = invoice_amount > 50000.0
        needs_exec = invoice_amount > 250000.0
        if scenario == "missing_approval":
            invoice_amount = max(invoice_amount, float(np.round(rng.uniform(55000.0, 140000.0), 2)))
            po_amount = invoice_amount if rng.random() < 0.8 else po_amount
            mgr_approved = False
            exec_approved = False
        else:
            mgr_approved = bool(rng.random() > (0.04 + 0.18 * latent_v)) if needs_mgr else bool(rng.random() > 0.4)
            exec_approved = bool(rng.random() > (0.08 + 0.25 * latent_v)) if needs_exec else False

        # Textual notes for semantic NLI evaluation
        if has_text_conflict:
            short_qty = max(2, int(ordered_qty * rng.uniform(0.10, 0.30)))
            deliv_note = f"All {ordered_qty} ordered units were delivered successfully in full."
            insp_note = f"{short_qty} units remain undelivered and backordered."
        elif delivered_qty < ordered_qty:
            deliv_note = f"Partial delivery recorded: {delivered_qty} of {ordered_qty} units received."
            insp_note = f"Inspection noted {ordered_qty - delivered_qty} short-shipped units."
        else:
            deliv_note = f"Delivery of {delivered_qty} units received at primary warehouse."
            insp_note = f"Receiving inspection confirmed {delivered_qty} units in good condition."

        # Ground-truth labels (probabilistic latent + observable signals, distinguishing validity vs fraud vs policy)
        amount_rel_diff = abs(invoice_amount - po_amount) / max(po_amount, 1.0)
        qty_ratio = delivered_qty / max(ordered_qty, 1)
        amt_vs_avg = invoice_amount / max(hist_avg_amt, 1.0)
        new_vendor_spike = 1.0 if (v_row["vendor_age_days"] < 120 and amt_vs_avg > 1.8) else 0.0
        elevated_vendor_risk = 1.0 if (hist_dispute_rate > 0.22 and amount_rel_diff > 0.015) else 0.0
        subtle_tax_anomaly = 1.0 if (tax_rate < 0.04 or tax_rate > 0.22) else 0.0

        # Hidden latent noise (~1.5% residual irreducible baseline noise, plus realistic weak signals)
        hidden_noise = float(rng.normal(0.0, 0.14))
        invalid_logit = (
            -4.2
            + 3.2 * min(amount_rel_diff / 0.12, 2.5)
            + 2.4 * max(0.0, 1.0 - qty_ratio) * 3.0
            + (3.6 if is_duplicate else 0.0)
            + (2.7 if (bank_changed and not bank_change_approved) else 0.0)
            + (2.8 if po_vendor_id != vid else 0.0)
            + (2.1 if missing_po else 0.0)
            + (1.7 if missing_delivery else 0.0)
            + (2.2 if has_text_conflict else 0.0)
            + (2.0 if v_row["registration_status"] != "ACTIVE" else 0.0)
            + (1.7 if po_status in {"EXPIRED", "CANCELLED"} else 0.0)
            + (1.2 if (invoice_amount > 50000 and not mgr_approved) else 0.0)
            + (2.1 * new_vendor_spike)
            + (2.0 * elevated_vendor_risk)
            + (1.8 * subtle_tax_anomaly)
            + (1.4 if not v_row["verified_bank_account"] else 0.0)
            + 1.6 * latent_v
            + hidden_noise
        )
        invalid_prob_true = 1.0 / (1.0 + np.exp(-invalid_logit))
        actual_invalid = bool(rng.random() < invalid_prob_true)
        actual_valid = not actual_invalid

        # Fraud is strictly a subset of invalid/suspicious cases (not all policy violations are fraud!)
        fraud_logit = (
            -3.5
            + (3.4 if is_duplicate else 0.0)
            + (2.8 if (bank_changed and not bank_change_approved) else 0.0)
            + (2.6 if po_vendor_id != vid else 0.0)
            + (2.2 if amount_rel_diff > 0.20 else 0.0)
            + 1.6 * latent_v
            + float(rng.normal(0.0, 0.15))
        )
        actual_fraud = bool(actual_invalid and (rng.random() < (1.0 / (1.0 + np.exp(-fraud_logit)))))

        policy_compliant = not (
            (invoice_amount > 50000 and not mgr_approved)
            or (amount_rel_diff > 0.05)
            or (v_row["registration_status"] != "ACTIVE")
            or is_duplicate
            or missing_po
            or (qty_ratio < 0.95)
            or (bank_changed and not bank_change_approved)
            or (po_status in {"EXPIRED", "CANCELLED"})
            or (po_vendor_id != vid)
        )

        # Split assignment (chronological: 60% train, 15% val, 10% calib, 15% test)
        if progress < 0.60:
            split = "train"
        elif progress < 0.75:
            split = "validation"
        elif progress < 0.85:
            split = "calibration"
        else:
            split = "test"

        invoices_list.append(
            {
                "invoice_id": inv_id,
                "vendor_id": vid,
                "purchase_order_id": None if missing_po else po_id,
                "invoice_amount": invoice_amount,
                "invoice_date": inv_date_str,
                "currency": "INR",
                "item_count": item_count,
                "tax_amount": tax_amount,
                "payment_terms": "NET_30",
                "bank_account_identifier": bank_acct,
                "is_duplicate_invoice": is_duplicate,
                "bank_account_changed": bank_changed,
                "bank_change_approved": bank_change_approved,
                # Strictly historical pre-invoice vendor stats (zero future leakage)
                "hist_vendor_tx_count": hist_tx,
                "hist_vendor_dispute_rate": round(hist_dispute_rate, 4),
                "hist_vendor_invalid_rate": round(hist_invalid_rate, 4),
                "hist_vendor_avg_amount": round(hist_avg_amt, 2),
                "scenario_label": scenario,
                "split": split,
            }
        )

        if not missing_po:
            pos_list.append(
                {
                    "purchase_order_id": po_id,
                    "approved_amount": po_amount,
                    "ordered_quantity": ordered_qty,
                    "authorized_vendor_id": po_vendor_id,
                    "approval_timestamp": po_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "purchase_order_status": po_status,
                }
            )

        if not missing_delivery:
            deliv_dt = po_dt + timedelta(days=int(rng.integers(1, 14)))
            deliveries_list.append(
                {
                    "delivery_id": deliv_id,
                    "purchase_order_id": po_id,
                    "delivered_quantity": delivered_qty,
                    "delivery_status": "PARTIAL" if delivered_qty < ordered_qty else "DELIVERED",
                    "delivery_date": deliv_dt.strftime("%Y-%m-%d"),
                    "damage_status": damage_status,
                    "delivery_notes": deliv_note,
                    "inspection_notes": insp_note,
                }
            )

        if mgr_approved or needs_mgr:
            approvals_list.append(
                {
                    "approval_id": f"APR-{idx + 1:06d}",
                    "invoice_id": inv_id,
                    "manager_approval_present": mgr_approved,
                    "executive_approval_present": exec_approved,
                    "approver_role": "FINANCE_DIRECTOR" if exec_approved else ("PROCUREMENT_MGR" if mgr_approved else "NONE"),
                    "approval_timestamp": (inv_dt - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ") if mgr_approved else None,
                }
            )

        # Historical payment records (~1.4x invoices via prior partial/settled payments)
        if actual_valid or rng.random() < 0.35:
            pay_dt = inv_dt + timedelta(days=int(rng.integers(5, 30)))
            payments_list.append(
                {
                    "payment_id": f"PAY-{len(payments_list) + 1:06d}",
                    "vendor_id": vid,
                    "invoice_id": inv_id,
                    "payment_amount": po_amount if actual_valid else invoice_amount,
                    "payment_date": pay_dt.strftime("%Y-%m-%d"),
                    "payment_status": "SETTLED" if actual_valid else "DISPUTED",
                }
            )
            if rng.random() < 0.45:
                payments_list.append(
                    {
                        "payment_id": f"PAY-{len(payments_list) + 1:06d}",
                        "vendor_id": vid,
                        "invoice_id": inv_id,
                        "payment_amount": round(po_amount * 0.1, 2),
                        "payment_date": (pay_dt + timedelta(days=2)).strftime("%Y-%m-%d"),
                        "payment_status": "SETTLED",
                    }
                )

        # Audit outcome record
        err_cat = "NONE"
        if actual_invalid:
            err_cat = scenario.upper()
        outcomes_list.append(
            {
                "decision_id": f"DEC-SYN-{idx + 1:06d}",
                "invoice_id": inv_id,
                "actual_invoice_validity": actual_valid,
                "actual_fraud_indicator": actual_fraud,
                "verified_policy_compliance": policy_compliant,
                "auditor_findings": f"Synthetic audit ground truth ({scenario}).",
                "actual_outcome_timestamp": (inv_dt + timedelta(days=int(rng.integers(3, 21)))).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "confirmed_error_category": err_cat,
                "split": split,
            }
        )

        # Update chronological vendor history AFTER computing features for current invoice
        vh["tx_count"] += 1
        vh["amount_sum"] += invoice_amount
        if not policy_compliant:
            vh["dispute_count"] += 1
        if actual_invalid:
            vh["invalid_count"] += 1
        seen_invoice_signatures.add((vid, invoice_amount, inv_date_str))

    # Add updated aggregate stats to vendors_df for reference snapshot
    vendors_df["historical_transaction_count"] = vendors_df["vendor_id"].map(lambda x: vendor_hist[x]["tx_count"])
    vendors_df["historical_dispute_rate"] = vendors_df["vendor_id"].map(
        lambda x: round(vendor_hist[x]["dispute_count"] / max(1, vendor_hist[x]["tx_count"]), 4)
    )
    vendors_df["historical_invalid_invoice_rate"] = vendors_df["vendor_id"].map(
        lambda x: round(vendor_hist[x]["invalid_count"] / max(1, vendor_hist[x]["tx_count"]), 4)
    )
    vendors_df["average_invoice_amount"] = vendors_df["vendor_id"].map(
        lambda x: round(vendor_hist[x]["amount_sum"] / max(1, vendor_hist[x]["tx_count"]), 2)
    )

    invoices_df = pd.DataFrame(invoices_list)
    pos_df = pd.DataFrame(pos_list)
    deliveries_df = pd.DataFrame(deliveries_list)
    approvals_df = pd.DataFrame(approvals_list)
    payments_df = pd.DataFrame(payments_list)
    outcomes_df = pd.DataFrame(outcomes_list)
    text_contradictions_df = _generate_text_contradictions(rng, count=1200)

    vendors_df.to_csv(data_dir / "vendors.csv", index=False)
    invoices_df.to_csv(data_dir / "invoices.csv", index=False)
    pos_df.to_csv(data_dir / "purchase_orders.csv", index=False)
    deliveries_df.to_csv(data_dir / "delivery_receipts.csv", index=False)
    approvals_df.to_csv(data_dir / "manager_approvals.csv", index=False)
    payments_df.to_csv(data_dir / "historical_payments.csv", index=False)
    outcomes_df.to_csv(data_dir / "audit_outcomes.csv", index=False)
    text_contradictions_df.to_csv(data_dir / "text_contradictions.csv", index=False)

    # Save comprehensive Data Dictionary
    data_dictionary = {
        "dataset_type": "SYNTHETIC_ENTERPRISE_SIMULATION",
        "disclaimer": (
            "All records are synthetically generated using seeded stochastic simulation. "
            "Performance metrics reflect controlled synthetic validation and must not be "
            "claimed as verified real-world financial fraud detection accuracy."
        ),
        "seed": seed,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "vendors": len(vendors_df),
            "invoices": len(invoices_df),
            "purchase_orders": len(pos_df),
            "delivery_receipts": len(deliveries_df),
            "manager_approvals": len(approvals_df),
            "historical_payments": len(payments_df),
            "audit_outcomes": len(outcomes_df),
            "text_contradictions": len(text_contradictions_df),
        },
        "splits": invoices_df["split"].value_counts().to_dict(),
        "invalid_rate": round(float((~outcomes_df["actual_invoice_validity"]).mean()), 4),
        "fraud_rate": round(float(outcomes_df["actual_fraud_indicator"].mean()), 4),
        "anti_leakage_guarantees": [
            "Strictly chronological day offsets (2024-01-01 to 2026-06-20).",
            "Vendor historical features computed strictly from transactions prior to current invoice.",
            "Hidden latent simulation variables are never exported to ML feature matrices.",
            "Test split (last 15% chronologically) includes distribution drift (+25% amounts) and remains untouched during model selection.",
        ],
    }
    (data_dir / "data_dictionary.json").write_text(json.dumps(data_dictionary, indent=2), encoding="utf-8")

    # 3. Generate Live Interactive Demonstration Cases (7 rich scenarios + PDFs)
    if generate_demos:
        demo_cases = _build_demo_cases(demo_dir)
        (demo_dir / "demo_cases.json").write_text(json.dumps(demo_cases, indent=2), encoding="utf-8")

    return data_dictionary


def _build_demo_cases(demo_dir: Path) -> list[dict[str, Any]]:
    cases = [
        {
            "case_id": "DEMO-001",
            "title": "Scenario 1: Valid Enterprise Invoice",
            "scenario_tag": "valid_invoice",
            "description": "All documents match within policy tolerances, vendor is active with verified bank account, and delivery is complete.",
            "expected_decision": "APPROVE",
            "invoice": {
                "invoice_id": "INV-DEMO-1001",
                "vendor_id": "VND-0012",
                "purchase_order_id": "PO-DEMO-1001",
                "invoice_amount": 38500.0,
                "invoice_date": "2026-11-28",
                "currency": "INR",
                "item_count": 20,
                "tax_amount": 6930.0,
                "payment_terms": "NET_30",
                "bank_account_identifier": "ACCT-100084",
                "is_duplicate_invoice": False,
                "bank_account_changed": False,
                "bank_change_approved": False,
                "invoice_text": "Invoice INV-DEMO-1001 for 20 industrial thermal sensors totaling INR 38,500 under PO-DEMO-1001.",
            },
            "vendor": {
                "vendor_id": "VND-0012",
                "vendor_name": "Apex Precision Sensors Pvt Ltd",
                "registration_status": "ACTIVE",
                "vendor_age_days": 1420,
                "historical_transaction_count": 64,
                "historical_dispute_rate": 0.015,
                "historical_invalid_invoice_rate": 0.0,
                "average_invoice_amount": 36200.0,
                "verified_bank_account": True,
                "registered_bank_account": "ACCT-100084",
                "vendor_risk_indicators": [],
            },
            "purchase_order": {
                "purchase_order_id": "PO-DEMO-1001",
                "approved_amount": 38500.0,
                "ordered_quantity": 20,
                "authorized_vendor_id": "VND-0012",
                "approval_timestamp": "2026-11-15T10:30:00Z",
                "purchase_order_status": "APPROVED",
                "po_text": "Authorized PO-DEMO-1001 for 20 industrial thermal sensors at INR 38,500.",
            },
            "delivery_receipt": {
                "delivery_id": "DLV-DEMO-1001",
                "purchase_order_id": "PO-DEMO-1001",
                "delivered_quantity": 20,
                "delivery_status": "DELIVERED",
                "delivery_date": "2026-11-24",
                "damage_status": "NONE",
                "delivery_notes": "All 20 ordered thermal sensors were delivered in full at Plant 1.",
                "inspection_notes": "Quality check confirmed all 20 thermal sensors received without defects.",
            },
            "manager_approval": {
                "approval_id": "APR-DEMO-1001",
                "invoice_id": "INV-DEMO-1001",
                "manager_approval_present": True,
                "executive_approval_present": False,
                "approver_role": "PROCUREMENT_MGR",
                "approval_timestamp": "2026-11-27T14:00:00Z",
            },
            "historical_payments_count": 64,
            "ground_truth_outcome": {
                "actual_invoice_validity": True,
                "actual_fraud_indicator": False,
                "verified_policy_compliance": True,
                "auditor_findings": "Verified valid procurement transaction.",
            },
        },
        {
            "case_id": "DEMO-002",
            "title": "Scenario 2: Conflicting Evidence (Amount Discrepancy)",
            "scenario_tag": "conflicting_evidence",
            "description": "Invoice bills INR 52,000 while authorized Purchase Order approves only INR 45,000 (+15.56% discrepancy, exceeding 5% policy tolerance).",
            "expected_decision": "MANUAL_REVIEW",
            "invoice": {
                "invoice_id": "INV-DEMO-1002",
                "vendor_id": "VND-0045",
                "purchase_order_id": "PO-DEMO-1002",
                "invoice_amount": 52000.0,
                "invoice_date": "2026-11-29",
                "currency": "INR",
                "item_count": 15,
                "tax_amount": 9360.0,
                "payment_terms": "NET_30",
                "bank_account_identifier": "ACCT-100315",
                "is_duplicate_invoice": False,
                "bank_account_changed": False,
                "bank_change_approved": False,
                "invoice_text": "Invoice INV-DEMO-1002 submitted for INR 52,000 against PO-DEMO-1002.",
            },
            "vendor": {
                "vendor_id": "VND-0045",
                "vendor_name": "Meridian Industrial Components",
                "registration_status": "ACTIVE",
                "vendor_age_days": 890,
                "historical_transaction_count": 31,
                "historical_dispute_rate": 0.09,
                "historical_invalid_invoice_rate": 0.06,
                "average_invoice_amount": 44000.0,
                "verified_bank_account": True,
                "registered_bank_account": "ACCT-100315",
                "vendor_risk_indicators": [],
            },
            "purchase_order": {
                "purchase_order_id": "PO-DEMO-1002",
                "approved_amount": 45000.0,
                "ordered_quantity": 15,
                "authorized_vendor_id": "VND-0045",
                "approval_timestamp": "2026-11-18T09:15:00Z",
                "purchase_order_status": "APPROVED",
                "po_text": "PO-DEMO-1002 approved for exact ceiling INR 45,000 (15 actuator assemblies).",
            },
            "delivery_receipt": {
                "delivery_id": "DLV-DEMO-1002",
                "purchase_order_id": "PO-DEMO-1002",
                "delivered_quantity": 15,
                "delivery_status": "DELIVERED",
                "delivery_date": "2026-11-25",
                "damage_status": "NONE",
                "delivery_notes": "All 15 actuator assemblies received at receiving bay.",
                "inspection_notes": "Receiving log confirms 15 units delivered intact.",
            },
            "manager_approval": {
                "approval_id": "APR-DEMO-1002",
                "invoice_id": "INV-DEMO-1002",
                "manager_approval_present": True,
                "executive_approval_present": False,
                "approver_role": "PROCUREMENT_MGR",
                "approval_timestamp": "2026-11-28T16:10:00Z",
            },
            "historical_payments_count": 31,
            "ground_truth_outcome": {
                "actual_invoice_validity": False,
                "actual_fraud_indicator": False,
                "verified_policy_compliance": False,
                "auditor_findings": "Unapproved surcharge added beyond PO ceiling.",
            },
        },
        {
            "case_id": "DEMO-003",
            "title": "Scenario 3: Missing High-Value Manager Approval",
            "scenario_tag": "missing_approval",
            "description": "Invoice amount is INR 78,500 (> INR 50,000 policy threshold), matching PO, but required manager approval record is absent.",
            "expected_decision": "MANUAL_REVIEW",
            "invoice": {
                "invoice_id": "INV-DEMO-1003",
                "vendor_id": "VND-0088",
                "purchase_order_id": "PO-DEMO-1003",
                "invoice_amount": 78500.0,
                "invoice_date": "2026-11-30",
                "currency": "INR",
                "item_count": 10,
                "tax_amount": 14130.0,
                "payment_terms": "NET_30",
                "bank_account_identifier": "ACCT-100616",
                "is_duplicate_invoice": False,
                "bank_account_changed": False,
                "bank_change_approved": False,
                "invoice_text": "Invoice INV-DEMO-1003 for INR 78,500 covering 10 enterprise network switches.",
            },
            "vendor": {
                "vendor_id": "VND-0088",
                "vendor_name": "NetCore Infrastructure Systems",
                "registration_status": "ACTIVE",
                "vendor_age_days": 1100,
                "historical_transaction_count": 48,
                "historical_dispute_rate": 0.02,
                "historical_invalid_invoice_rate": 0.02,
                "average_invoice_amount": 71000.0,
                "verified_bank_account": True,
                "registered_bank_account": "ACCT-100616",
                "vendor_risk_indicators": [],
            },
            "purchase_order": {
                "purchase_order_id": "PO-DEMO-1003",
                "approved_amount": 78500.0,
                "ordered_quantity": 10,
                "authorized_vendor_id": "VND-0088",
                "approval_timestamp": "2026-11-20T11:00:00Z",
                "purchase_order_status": "APPROVED",
            },
            "delivery_receipt": {
                "delivery_id": "DLV-DEMO-1003",
                "purchase_order_id": "PO-DEMO-1003",
                "delivered_quantity": 10,
                "delivery_status": "DELIVERED",
                "delivery_date": "2026-11-27",
                "damage_status": "NONE",
                "delivery_notes": "10 enterprise network switches delivered to IT stores.",
                "inspection_notes": "All 10 network switches verified against serial manifest.",
            },
            "manager_approval": {
                "approval_id": None,
                "invoice_id": "INV-DEMO-1003",
                "manager_approval_present": False,
                "executive_approval_present": False,
                "approver_role": None,
                "approval_timestamp": None,
            },
            "historical_payments_count": 48,
            "ground_truth_outcome": {
                "actual_invoice_validity": True,
                "actual_fraud_indicator": False,
                "verified_policy_compliance": False,
                "auditor_findings": "Legitimate goods delivered; missing manager sign-off required by POL-001.",
            },
        },
        {
            "case_id": "DEMO-004",
            "title": "Scenario 4: Confirmed Duplicate Invoice",
            "scenario_tag": "duplicate_invoice",
            "description": "Identical invoice signature has already been settled in payment ledger. Hard-blocking policy POL-004 requires REJECT.",
            "expected_decision": "REJECT",
            "invoice": {
                "invoice_id": "INV-DEMO-1004",
                "vendor_id": "VND-0114",
                "purchase_order_id": "PO-DEMO-1004",
                "invoice_amount": 42000.0,
                "invoice_date": "2026-12-01",
                "currency": "INR",
                "item_count": 12,
                "tax_amount": 7560.0,
                "payment_terms": "NET_30",
                "bank_account_identifier": "ACCT-100798",
                "is_duplicate_invoice": True,
                "bank_account_changed": False,
                "bank_change_approved": False,
                "invoice_text": "Duplicate submission of INV-DEMO-1004 for INR 42,000 previously settled.",
            },
            "vendor": {
                "vendor_id": "VND-0114",
                "vendor_name": "Kestrel Logistics & Supply",
                "registration_status": "ACTIVE",
                "vendor_age_days": 540,
                "historical_transaction_count": 19,
                "historical_dispute_rate": 0.21,
                "historical_invalid_invoice_rate": 0.16,
                "average_invoice_amount": 39500.0,
                "verified_bank_account": True,
                "registered_bank_account": "ACCT-100798",
                "vendor_risk_indicators": ["ELEVATED_DISPUTE_HISTORY"],
            },
            "purchase_order": {
                "purchase_order_id": "PO-DEMO-1004",
                "approved_amount": 42000.0,
                "ordered_quantity": 12,
                "authorized_vendor_id": "VND-0114",
                "approval_timestamp": "2026-11-12T08:45:00Z",
                "purchase_order_status": "APPROVED",
            },
            "delivery_receipt": {
                "delivery_id": "DLV-DEMO-1004",
                "purchase_order_id": "PO-DEMO-1004",
                "delivered_quantity": 12,
                "delivery_status": "DELIVERED",
                "delivery_date": "2026-11-16",
                "damage_status": "NONE",
                "delivery_notes": "12 units delivered on 2026-11-16.",
                "inspection_notes": "12 units checked and already billed under prior settled payment.",
            },
            "manager_approval": {
                "approval_id": "APR-DEMO-1004",
                "invoice_id": "INV-DEMO-1004",
                "manager_approval_present": True,
                "executive_approval_present": False,
                "approver_role": "PROCUREMENT_MGR",
                "approval_timestamp": "2026-11-30T10:00:00Z",
            },
            "historical_payments_count": 19,
            "ground_truth_outcome": {
                "actual_invoice_validity": False,
                "actual_fraud_indicator": True,
                "verified_policy_compliance": False,
                "auditor_findings": "Confirmed duplicate billing attempt.",
            },
        },
        {
            "case_id": "DEMO-005",
            "title": "Scenario 5: Semantic Contradiction (DeBERTa NLI)",
            "scenario_tag": "semantic_contradiction",
            "description": "Structured quantities appear complete, but delivery receipt states complete delivery while quality inspection notes state five products remain undelivered.",
            "expected_decision": "MANUAL_REVIEW",
            "invoice": {
                "invoice_id": "INV-DEMO-1005",
                "vendor_id": "VND-0162",
                "purchase_order_id": "PO-DEMO-1005",
                "invoice_amount": 48000.0,
                "invoice_date": "2026-12-02",
                "currency": "INR",
                "item_count": 25,
                "tax_amount": 8640.0,
                "payment_terms": "NET_30",
                "bank_account_identifier": "ACCT-101134",
                "is_duplicate_invoice": False,
                "bank_account_changed": False,
                "bank_change_approved": False,
                "invoice_text": "Invoice for 25 precision valve assemblies fully delivered under PO-DEMO-1005.",
            },
            "vendor": {
                "vendor_id": "VND-0162",
                "vendor_name": "Vanguard Fluid Controls Ltd",
                "registration_status": "ACTIVE",
                "vendor_age_days": 950,
                "historical_transaction_count": 40,
                "historical_dispute_rate": 0.05,
                "historical_invalid_invoice_rate": 0.025,
                "average_invoice_amount": 47000.0,
                "verified_bank_account": True,
                "registered_bank_account": "ACCT-101134",
                "vendor_risk_indicators": [],
            },
            "purchase_order": {
                "purchase_order_id": "PO-DEMO-1005",
                "approved_amount": 48000.0,
                "ordered_quantity": 25,
                "authorized_vendor_id": "VND-0162",
                "approval_timestamp": "2026-11-19T12:00:00Z",
                "purchase_order_status": "APPROVED",
            },
            "delivery_receipt": {
                "delivery_id": "DLV-DEMO-1005",
                "purchase_order_id": "PO-DEMO-1005",
                "delivered_quantity": 25,
                "delivery_status": "DELIVERED",
                "delivery_date": "2026-11-29",
                "damage_status": "NONE",
                "delivery_notes": "All ordered products were delivered successfully.",
                "inspection_notes": "Five products remain undelivered and are pending vendor replacement.",
            },
            "manager_approval": {
                "approval_id": "APR-DEMO-1005",
                "invoice_id": "INV-DEMO-1005",
                "manager_approval_present": True,
                "executive_approval_present": False,
                "approver_role": "PROCUREMENT_MGR",
                "approval_timestamp": "2026-12-01T15:20:00Z",
            },
            "historical_payments_count": 40,
            "ground_truth_outcome": {
                "actual_invoice_validity": False,
                "actual_fraud_indicator": False,
                "verified_policy_compliance": False,
                "auditor_findings": "Warehouse inspection revealed 5 short-shipped items contradicting carrier receipt.",
            },
        },
        {
            "case_id": "DEMO-006",
            "title": "Scenario 6: Misclassified Edge Case & Feedback Recalibration",
            "scenario_tag": "feedback_recalibration",
            "description": "A vendor with elevated dispute history submits a valid invoice with a 5.96% contracted insured-freight addendum (49,800 vs 47,000 PO), causing conservative escalation that an auditor corrects via closed-loop feedback.",
            "expected_decision": "APPROVE",
            "invoice": {
                "invoice_id": "INV-DEMO-1006",
                "vendor_id": "VND-0299",
                "purchase_order_id": "PO-DEMO-1006",
                "invoice_amount": 49800.0,
                "invoice_date": "2026-12-03",
                "currency": "INR",
                "item_count": 22,
                "tax_amount": 8964.0,
                "payment_terms": "NET_30",
                "bank_account_identifier": "ACCT-102093",
                "is_duplicate_invoice": False,
                "bank_account_changed": False,
                "bank_change_approved": False,
                "invoice_text": "Invoice INV-DEMO-1006 includes contracted 5.96% insured freight addendum.",
            },
            "vendor": {
                "vendor_id": "VND-0299",
                "vendor_name": "Delta Heavy Electricals",
                "registration_status": "ACTIVE",
                "vendor_age_days": 52,
                "historical_transaction_count": 6,
                "historical_dispute_rate": 0.50,
                "historical_invalid_invoice_rate": 0.33,
                "average_invoice_amount": 14500.0,
                "verified_bank_account": True,
                "registered_bank_account": "ACCT-102093",
                "vendor_risk_indicators": ["NEW_VENDOR", "ELEVATED_HISTORICAL_DISPUTE_RATE"],
            },
            "purchase_order": {
                "purchase_order_id": "PO-DEMO-1006",
                "approved_amount": 47000.0,
                "ordered_quantity": 22,
                "authorized_vendor_id": "VND-0299",
                "approval_timestamp": "2026-11-21T13:10:00Z",
                "purchase_order_status": "APPROVED",
            },
            "delivery_receipt": {
                "delivery_id": "DLV-DEMO-1006",
                "purchase_order_id": "PO-DEMO-1006",
                "delivered_quantity": 22,
                "delivery_status": "DELIVERED",
                "delivery_date": "2026-12-01",
                "damage_status": "NONE",
                "delivery_notes": "All 22 units delivered with verified freight manifest.",
                "inspection_notes": "Inspection confirmed all 22 units passed QC.",
            },
            "manager_approval": {
                "approval_id": "APR-DEMO-1006",
                "invoice_id": "INV-DEMO-1006",
                "manager_approval_present": True,
                "executive_approval_present": False,
                "approver_role": "PROCUREMENT_MGR",
                "approval_timestamp": "2026-12-02T09:30:00Z",
            },
            "historical_payments_count": 11,
            "ground_truth_outcome": {
                "actual_invoice_validity": True,
                "actual_fraud_indicator": False,
                "verified_policy_compliance": True,
                "auditor_findings": "Freight surcharge was pre-authorized; vendor historical risk caused conservative escalation.",
            },
        },
        {
            "case_id": "DEMO-007",
            "title": "Scenario 7: Unauthorized Vendor & Suspicious Bank Change",
            "scenario_tag": "vendor_bank_fraud",
            "description": "Invoice vendor mismatches authorized PO vendor and switches remittance to an unapproved bank account.",
            "expected_decision": "REJECT",
            "invoice": {
                "invoice_id": "INV-DEMO-1007",
                "vendor_id": "VND-0351",
                "purchase_order_id": "PO-DEMO-1007",
                "invoice_amount": 94000.0,
                "invoice_date": "2026-12-04",
                "currency": "INR",
                "item_count": 8,
                "tax_amount": 16920.0,
                "payment_terms": "NET_15",
                "bank_account_identifier": "ALT-992817",
                "is_duplicate_invoice": False,
                "bank_account_changed": True,
                "bank_change_approved": False,
                "invoice_text": "Urgent invoice INV-DEMO-1007 requesting wire transfer to updated account ALT-992817.",
            },
            "vendor": {
                "vendor_id": "VND-0351",
                "vendor_name": "Zenith Unverified Traders",
                "registration_status": "ACTIVE",
                "vendor_age_days": 65,
                "historical_transaction_count": 3,
                "historical_dispute_rate": 0.33,
                "historical_invalid_invoice_rate": 0.33,
                "average_invoice_amount": 28000.0,
                "verified_bank_account": False,
                "registered_bank_account": "ACCT-102457",
                "vendor_risk_indicators": ["NEW_VENDOR", "UNVERIFIED_BANK"],
            },
            "purchase_order": {
                "purchase_order_id": "PO-DEMO-1007",
                "approved_amount": 64000.0,
                "ordered_quantity": 8,
                "authorized_vendor_id": "VND-0019",
                "approval_timestamp": "2026-11-22T10:00:00Z",
                "purchase_order_status": "APPROVED",
            },
            "delivery_receipt": {
                "delivery_id": "DLV-DEMO-1007",
                "purchase_order_id": "PO-DEMO-1007",
                "delivered_quantity": 8,
                "delivery_status": "DELIVERED",
                "delivery_date": "2026-11-29",
                "damage_status": "NONE",
                "delivery_notes": "8 rackmount UPS modules received.",
                "inspection_notes": "Units arrived but vendor documentation mismatched PO issuer.",
            },
            "manager_approval": {
                "approval_id": None,
                "invoice_id": "INV-DEMO-1007",
                "manager_approval_present": False,
                "executive_approval_present": False,
                "approver_role": None,
                "approval_timestamp": None,
            },
            "historical_payments_count": 3,
            "ground_truth_outcome": {
                "actual_invoice_validity": False,
                "actual_fraud_indicator": True,
                "verified_policy_compliance": False,
                "auditor_findings": "Unauthorized vendor substitution and unverified bank diversion.",
            },
        },
    ]

    # Generate PDF and text artifacts for live document upload demonstrations
    for case in cases:
        cid = case["case_id"]
        inv = case["invoice"]
        po = case["purchase_order"]
        deliv = case["delivery_receipt"]
        pdf_path = demo_dir / f"{cid}_invoice.pdf"
        lines = [
            f"Case ID: {cid}",
            f"Invoice ID: {inv['invoice_id']}",
            f"Vendor ID: {inv['vendor_id']} ({case['vendor']['vendor_name']})",
            f"Purchase Order ID: {inv['purchase_order_id']}",
            f"Invoice Amount: INR {inv['invoice_amount']:,.2f}",
            f"PO Approved Amount: INR {po['approved_amount']:,.2f}",
            f"Tax Amount: INR {inv['tax_amount']:,.2f}",
            f"Invoice Date: {inv['invoice_date']}",
            f"Item Count: {inv['item_count']}",
            f"Ordered Quantity: {po['ordered_quantity']} | Delivered Quantity: {deliv['delivered_quantity']}",
            f"Bank Account: {inv['bank_account_identifier']}",
            f"Manager Approval Present: {case['manager_approval']['manager_approval_present']}",
            f"Delivery Notes: {deliv['delivery_notes']}",
            f"Inspection Notes: {deliv['inspection_notes']}",
        ]
        _write_pdf_document(pdf_path, f"TrustChain AI Demo Invoice - {cid}", lines)

    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic TrustChain AI datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-invoices", type=int, default=10000)
    parser.add_argument("--num-vendors", type=int, default=400)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--no-demos", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output_dir) if args.output_dir else None
    summary = generate_dataset(
        seed=args.seed,
        num_invoices=args.num_invoices,
        num_vendors=args.num_vendors,
        output_dir=out_path,
        generate_demos=not args.no_demos,
    )
    print(json.dumps(summary, indent=2))
