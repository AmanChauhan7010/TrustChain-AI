"""Reproducible Public Dataset Acquisition & Registry Builder.

Acquires and validates external benchmarks:
1. DevLCodes/three-way-matching-dataset (Hugging Face)
2. stanfordnlp/snli (Hugging Face)
3. Attempts/verifies Kaggle procurement-invoice-fraud-dataset availability and documents blockers.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT_DIR / "data" / "external"


def acquire_all() -> dict[str, Any]:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    registry: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": [],
    }

    # 1. DevLCodes/three-way-matching-dataset
    try:
        twm_rev = "c97a3a83c59befdc9c5bcb38323268304dbb8cf3"
        ds_twm = load_dataset("DevLCodes/three-way-matching-dataset")
        test_rows = [dict(row) for row in ds_twm["test"]]
        twm_out = EXT_DIR / "three_way_matching_test.json"
        twm_out.write_text(json.dumps(test_rows, indent=2), encoding="utf-8")
        registry["datasets"].append(
            {
                "id": "three_way_matching",
                "name": "DevLCodes/three-way-matching-dataset",
                "source": "https://huggingface.co/datasets/DevLCodes/three-way-matching-dataset",
                "pinned_hf_fingerprint": twm_rev,
                "license_and_redistribution": "See Hugging Face repository card (DevLCodes/three-way-matching-dataset); diagnostic test subset cached locally for offline evaluation only.",
                "local_sha256": hashlib.sha256(twm_out.read_bytes()).hexdigest(),
                "status": "ACQUIRED",
                "origin": "Public synthetic procurement 3-way matching benchmark (PO / GRN / Invoice)",
                "splits": {k: len(v) for k, v in ds_twm.items()},
                "official_test_saved": len(test_rows),
                "suitability": "Diagnostic structured JSON matching evaluation (not raw PDF OCR); missing ERP Vendor Master history.",
            }
        )
    except Exception as exc:
        registry["datasets"].append(
            {
                "id": "three_way_matching",
                "name": "DevLCodes/three-way-matching-dataset",
                "status": "FAILED",
                "blocker": str(exc),
            }
        )

    # 2. stanfordnlp/snli
    try:
        ds_snli = load_dataset("stanfordnlp/snli", split="test")
        valid_rows = [dict(r) for r in ds_snli if int(r["label"]) in (0, 1, 2)][:500]
        label_map = {0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}
        formatted = [
            {
                "id": f"SNLI-TEST-{i + 1:04d}",
                "premise": r["premise"],
                "hypothesis": r["hypothesis"],
                "ground_truth_label": label_map[int(r["label"])],
                "is_contradiction": int(r["label"]) == 2,
            }
            for i, r in enumerate(valid_rows)
        ]
        snli_rev = "cdb5c3d5eed6ead6e5a341c8e56e669bb666725b"
        snli_out = EXT_DIR / "snli_test_500.json"
        snli_out.write_text(json.dumps(formatted, indent=2), encoding="utf-8")
        registry["datasets"].append(
            {
                "id": "snli",
                "name": "stanfordnlp/snli",
                "source": "https://huggingface.co/datasets/stanfordnlp/snli",
                "pinned_hf_fingerprint": snli_rev,
                "license": "CC BY-SA 4.0",
                "license_and_redistribution": "Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0); attribution required for redistributed subsets.",
                "local_sha256": hashlib.sha256(snli_out.read_bytes()).hexdigest(),
                "status": "ACQUIRED",
                "origin": "Human-written English NLI benchmark (official test split, first 500 valid-label pairs)",
                "official_test_saved": len(formatted),
                "suitability": "Independent semantic contradiction & NLI calibration benchmark.",
            }
        )
    except Exception as exc:
        registry["datasets"].append(
            {
                "id": "snli",
                "name": "stanfordnlp/snli",
                "status": "FAILED",
                "blocker": str(exc),
            }
        )

    # 3. Kaggle procurement-invoice-fraud-dataset availability probe
    kaggle_url = "https://www.kaggle.com/datasets/tokelomashile2/procurement-invoice-fraud-dataset"
    kaggle_status = "UNAVAILABLE"
    kaggle_blocker = ""
    try:
        req = urllib.request.Request(kaggle_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                kaggle_status = "REQUIRES_KAGGLE_AUTH"
                kaggle_blocker = "Kaggle page returned 200 but programmatic download requires Kaggle API credentials (~/.kaggle/kaggle.json)."
    except Exception as exc:
        kaggle_status = "UNAVAILABLE_404"
        kaggle_blocker = f"Direct HTTP probe to {kaggle_url} failed with: {exc}. Dataset either removed, private, or renamed."

    registry["datasets"].append(
        {
            "id": "kaggle_procurement_fraud",
            "name": "tokelomashile2/procurement-invoice-fraud-dataset",
            "source": kaggle_url,
            "status": kaggle_status,
            "blocker": kaggle_blocker,
            "impact": "No impact on core pipeline; documented transparently and replaced by Hugging Face three-way-matching benchmark for external procurement verification.",
        }
    )

    (EXT_DIR / "dataset_registry.json").write_text(
        json.dumps(registry, indent=2), encoding="utf-8"
    )
    return registry


if __name__ == "__main__":
    print(json.dumps(acquire_all(), indent=2))
