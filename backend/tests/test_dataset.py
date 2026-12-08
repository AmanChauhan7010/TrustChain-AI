"""Tests for synthetic dataset generation, relational integrity, and anti-leakage guarantees."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
SYN_DIR = ROOT_DIR / "data" / "synthetic"
DEMO_DIR = ROOT_DIR / "data" / "demo_cases"


def test_synthetic_dataset_exists_and_counts():
    assert (SYN_DIR / "vendors.csv").exists()
    assert (SYN_DIR / "invoices.csv").exists()
    assert (SYN_DIR / "purchase_orders.csv").exists()
    assert (SYN_DIR / "delivery_receipts.csv").exists()
    assert (SYN_DIR / "audit_outcomes.csv").exists()
    assert (SYN_DIR / "text_contradictions.csv").exists()
    assert (SYN_DIR / "data_dictionary.json").exists()

    vendors = pd.read_csv(SYN_DIR / "vendors.csv")
    invoices = pd.read_csv(SYN_DIR / "invoices.csv")
    outcomes = pd.read_csv(SYN_DIR / "audit_outcomes.csv")
    text_pairs = pd.read_csv(SYN_DIR / "text_contradictions.csv")

    assert 300 <= len(vendors) <= 500
    assert len(invoices) == 10000
    assert len(outcomes) == 10000
    assert len(text_pairs) >= 1000


def test_relational_integrity_and_chronological_splits():
    vendors = pd.read_csv(SYN_DIR / "vendors.csv")
    invoices = pd.read_csv(SYN_DIR / "invoices.csv")
    pos = pd.read_csv(SYN_DIR / "purchase_orders.csv")
    outcomes = pd.read_csv(SYN_DIR / "audit_outcomes.csv")

    assert set(invoices["vendor_id"]).issubset(set(vendors["vendor_id"]))
    assert set(invoices["invoice_id"]) == set(outcomes["invoice_id"])
    po_refs = set(invoices["purchase_order_id"].dropna())
    assert po_refs.issubset(set(pos["purchase_order_id"]))

    # Chronological ordering check: max train date <= min test date
    train_dates = invoices[invoices["split"] == "train"]["invoice_date"]
    test_dates = invoices[invoices["split"] == "test"]["invoice_date"]
    assert train_dates.max() <= test_dates.min()

    # Ensure no hidden simulation variables leaked into CSV columns
    for col in invoices.columns:
        assert not col.startswith("latent_")
        assert not col.startswith("hidden_")


def test_demo_cases_and_pdfs_generated():
    demo_json = DEMO_DIR / "demo_cases.json"
    assert demo_json.exists()
    cases = json.loads(demo_json.read_text(encoding="utf-8"))
    assert len(cases) >= 6
    for i in range(1, 7):
        assert (DEMO_DIR / f"DEMO-00{i}_invoice.pdf").exists()
