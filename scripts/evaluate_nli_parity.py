#!/usr/bin/env python3
"""Evaluate NLI-enabled (DeBERTa) vs NLI-disabled decision/confidence parity on 160 held-out cases."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from backend.app.core.config import get_settings
from backend.app.services.case_loader import CaseLoader
from backend.app.services.decision.orchestrator import DecisionOrchestrator


def main() -> None:
    settings = get_settings()
    loader = CaseLoader()
    orch = DecisionOrchestrator()

    # Load last 160 held-out test cases chronologically from synthetic dataset
    inv_df = pd.read_csv(settings.SYNTHETIC_DATA_DIR / "invoices.csv")
    out_df = pd.read_csv(settings.SYNTHETIC_DATA_DIR / "audit_outcomes.csv")
    merged = inv_df.merge(out_df, on="invoice_id", how="inner")
    sample_df = merged.tail(160)

    nli_on_stats = {"APPROVE": 0, "REJECT": 0, "MANUAL_REVIEW": 0, "fa": 0, "invalid": 0, "conf_sum": 0.0, "contradictions": 0}
    nli_off_stats = {"APPROVE": 0, "REJECT": 0, "MANUAL_REVIEW": 0, "fa": 0, "invalid": 0, "conf_sum": 0.0, "contradictions": 0}
    disagreements = 0
    conf_deltas: list[float] = []

    for _, row in sample_df.iterrows():
        cid = f"SYN-{row['invoice_id']}"
        case = loader.get_case(cid)
        if case is None:
            continue
        is_invalid = not bool(row["actual_invoice_validity"])
        r_on = orch.evaluate(case, use_nli=True)
        r_off = orch.evaluate(case, use_nli=False)

        nli_on_stats[r_on.final_decision.value] += 1
        nli_off_stats[r_off.final_decision.value] += 1
        nli_on_stats["conf_sum"] += r_on.confidence_estimate.decision_confidence
        nli_off_stats["conf_sum"] += r_off.confidence_estimate.decision_confidence
        nli_on_stats["contradictions"] += len(r_on.contradictions)
        nli_off_stats["contradictions"] += len(r_off.contradictions)
        if is_invalid:
            nli_on_stats["invalid"] += 1
            nli_off_stats["invalid"] += 1
            if r_on.final_decision.value == "APPROVE":
                nli_on_stats["fa"] += 1
            if r_off.final_decision.value == "APPROVE":
                nli_off_stats["fa"] += 1
        if r_on.final_decision != r_off.final_decision:
            disagreements += 1
        conf_deltas.append(round(r_on.confidence_estimate.decision_confidence - r_off.confidence_estimate.decision_confidence, 4))

    total = len(conf_deltas)
    report = {
        "cases_evaluated": total,
        "decision_disagreements_between_nli_on_vs_off": disagreements,
        "mean_confidence_delta_on_minus_off": round(sum(conf_deltas) / max(1, total), 4),
        "nli_enabled": {
            **{k: nli_on_stats[k] for k in ("APPROVE", "REJECT", "MANUAL_REVIEW")},
            "manual_review_rate": round(nli_on_stats["MANUAL_REVIEW"] / max(1, total), 4),
            "false_approvals": nli_on_stats["fa"],
            "avg_confidence": round(nli_on_stats["conf_sum"] / max(1, total), 4),
            "total_contradictions": nli_on_stats["contradictions"],
        },
        "nli_disabled": {
            **{k: nli_off_stats[k] for k in ("APPROVE", "REJECT", "MANUAL_REVIEW")},
            "manual_review_rate": round(nli_off_stats["MANUAL_REVIEW"] / max(1, total), 4),
            "false_approvals": nli_off_stats["fa"],
            "avg_confidence": round(nli_off_stats["conf_sum"] / max(1, total), 4),
            "total_contradictions": nli_off_stats["contradictions"],
        },
    }
    out_path = settings.REPORTS_DIR / "metrics" / "nli_parity_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
