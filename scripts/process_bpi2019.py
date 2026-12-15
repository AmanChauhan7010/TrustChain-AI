#!/usr/bin/env python3
"""Memory-efficient streaming parser & EDA builder for official BPI Challenge 2019 XES.

Converts data/raw/bpi_challenge_2019/BPI_Challenge_2019.xes into compressed Apache Parquet
tables in O(batch) memory suitable for Apple Silicon M4 laptops, and generates comprehensive EDA
statistics in reports/metrics/bpi2019_eda.json.
"""

from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_XES = ROOT_DIR / "data" / "raw" / "bpi_challenge_2019" / "BPI_Challenge_2019.xes"
OUT_DIR = ROOT_DIR / "data" / "processed" / "bpi_challenge_2019"
EDA_OUT = ROOT_DIR / "reports" / "metrics" / "bpi2019_eda.json"


def _parse_bool(val: Any) -> bool:
    return str(val).strip().lower() == "true"


def _parse_float(val: Any) -> float:
    try:
        return float(val)
    except Exception:
        return 0.0


def stream_xes_to_parquet(
    xes_path: Path = RAW_XES,
    out_dir: Path = OUT_DIR,
    batch_traces: int = 15000,
) -> dict[str, Any]:
    if not xes_path.exists():
        raise FileNotFoundError(f"Raw XES not found: {xes_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    EDA_OUT.parent.mkdir(parents=True, exist_ok=True)

    events_pq_path = out_dir / "events.parquet"
    traces_pq_path = out_dir / "traces.parquet"

    event_schema = pa.schema([
        ("case_id", pa.string()),
        ("event_seq", pa.int32()),
        ("activity", pa.string()),
        ("timestamp", pa.string()),
        ("user", pa.string()),
        ("org_resource", pa.string()),
        ("cumulative_net_worth_eur", pa.float64()),
    ])
    trace_schema = pa.schema([
        ("case_id", pa.string()),
        ("purchasing_document", pa.string()),
        ("item", pa.string()),
        ("vendor_id", pa.string()),
        ("vendor_name", pa.string()),
        ("company", pa.string()),
        ("document_type", pa.string()),
        ("purch_doc_category", pa.string()),
        ("item_type", pa.string()),
        ("item_category", pa.string()),
        ("spend_area", pa.string()),
        ("sub_spend_area", pa.string()),
        ("spend_classification", pa.string()),
        ("source_system", pa.string()),
        ("gr_based_inv_verif", pa.bool_()),
        ("goods_receipt_flag", pa.bool_()),
        ("event_count", pa.int32()),
        ("first_timestamp", pa.string()),
        ("last_timestamp", pa.string()),
        ("first_net_worth_eur", pa.float64()),
        ("last_net_worth_eur", pa.float64()),
        ("max_net_worth_eur", pa.float64()),
    ])

    ev_writer = pq.ParquetWriter(events_pq_path, event_schema, compression="zstd")
    tr_writer = pq.ParquetWriter(traces_pq_path, trace_schema, compression="zstd")

    ev_buf: list[dict[str, Any]] = []
    tr_buf: list[dict[str, Any]] = []

    t0 = time.monotonic()
    total_traces = 0
    total_events = 0
    missing_trace_fields: Counter[str] = Counter()
    missing_event_fields: Counter[str] = Counter()
    activity_counts: Counter[str] = Counter()
    item_category_counts: Counter[str] = Counter()
    doc_type_counts: Counter[str] = Counter()
    spend_area_counts: Counter[str] = Counter()
    company_counts: Counter[str] = Counter()
    vendor_set: set[str] = set()
    po_doc_set: set[str] = set()
    case_id_counts: Counter[str] = Counter()
    min_ts: str | None = None
    max_ts: str | None = None
    out_of_order_events = 0
    year_counts: Counter[str] = Counter()

    expected_trace_keys = (
        "concept:name", "Purchasing Document", "Item", "Vendor", "Name",
        "Company", "Document Type", "Purch. Doc. Category name", "Item Type",
        "Item Category", "Spend area text", "Sub spend area text",
        "Spend classification text", "Source", "GR-Based Inv. Verif.", "Goods Receipt",
    )

    try:
        for _, elem in ET.iterparse(xes_path, events=("end",)):
            tag = elem.tag.split("}")[-1]
            if tag != "trace":
                continue

            t_attrs: dict[str, str] = {}
            ev_rows: list[dict[str, Any]] = []
            seq = 0
            prev_ts = ""

            for child in elem:
                ctag = child.tag.split("}")[-1]
                if ctag == "event":
                    seq += 1
                    ea = {c.attrib["key"]: c.attrib.get("value", "") for c in child if "key" in c.attrib}
                    act = ea.get("concept:name", "")
                    ts = ea.get("time:timestamp", "")
                    usr = ea.get("User", "")
                    org = ea.get("org:resource", "")
                    net_raw = ea.get("Cumulative net worth (EUR)")
                    if not act:
                        missing_event_fields["concept:name"] += 1
                    if not ts:
                        missing_event_fields["time:timestamp"] += 1
                    if not usr:
                        missing_event_fields["User"] += 1
                    if net_raw is None or net_raw == "":
                        missing_event_fields["Cumulative net worth (EUR)"] += 1
                    net_val = _parse_float(net_raw)
                    if ts:
                        if min_ts is None or ts < min_ts:
                            min_ts = ts
                        if max_ts is None or ts > max_ts:
                            max_ts = ts
                        year_counts[ts[:4]] += 1
                        if prev_ts and ts < prev_ts:
                            out_of_order_events += 1
                        prev_ts = ts
                    activity_counts[act] += 1
                    ev_rows.append({
                        "case_id": "",  # patched below once case_id confirmed
                        "event_seq": seq,
                        "activity": act,
                        "timestamp": ts,
                        "user": usr,
                        "org_resource": org,
                        "cumulative_net_worth_eur": net_val,
                    })
                elif "key" in child.attrib:
                    t_attrs[child.attrib["key"]] = child.attrib.get("value", "")

            for tk in expected_trace_keys:
                if not t_attrs.get(tk):
                    missing_trace_fields[tk] += 1

            case_id = t_attrs.get("concept:name") or f"UNKNOWN_{total_traces}"
            po_doc = t_attrs.get("Purchasing Document", "")
            vendor = t_attrs.get("Vendor", "")
            item_cat = t_attrs.get("Item Category", "")
            doc_type = t_attrs.get("Document Type", "")
            spend_area = t_attrs.get("Spend area text", "")
            company = t_attrs.get("Company", "")

            case_id_counts[case_id] += 1
            if vendor:
                vendor_set.add(vendor)
            if po_doc:
                po_doc_set.add(po_doc)
            item_category_counts[item_cat or "UNKNOWN"] += 1
            doc_type_counts[doc_type or "UNKNOWN"] += 1
            spend_area_counts[spend_area or "UNKNOWN"] += 1
            company_counts[company or "UNKNOWN"] += 1

            for er in ev_rows:
                er["case_id"] = case_id
            ev_buf.extend(ev_rows)

            first_ts = ev_rows[0]["timestamp"] if ev_rows else ""
            last_ts = ev_rows[-1]["timestamp"] if ev_rows else ""
            nets = [er["cumulative_net_worth_eur"] for er in ev_rows]
            tr_buf.append({
                "case_id": case_id,
                "purchasing_document": po_doc,
                "item": t_attrs.get("Item", ""),
                "vendor_id": vendor,
                "vendor_name": t_attrs.get("Name", ""),
                "company": company,
                "document_type": doc_type,
                "purch_doc_category": t_attrs.get("Purch. Doc. Category name", ""),
                "item_type": t_attrs.get("Item Type", ""),
                "item_category": item_cat,
                "spend_area": spend_area,
                "sub_spend_area": t_attrs.get("Sub spend area text", ""),
                "spend_classification": t_attrs.get("Spend classification text", ""),
                "source_system": t_attrs.get("Source", ""),
                "gr_based_inv_verif": _parse_bool(t_attrs.get("GR-Based Inv. Verif.", "false")),
                "goods_receipt_flag": _parse_bool(t_attrs.get("Goods Receipt", "false")),
                "event_count": len(ev_rows),
                "first_timestamp": first_ts,
                "last_timestamp": last_ts,
                "first_net_worth_eur": nets[0] if nets else 0.0,
                "last_net_worth_eur": nets[-1] if nets else 0.0,
                "max_net_worth_eur": max(nets) if nets else 0.0,
            })

            total_traces += 1
            total_events += len(ev_rows)
            elem.clear()

            if total_traces % batch_traces == 0:
                ev_writer.write_table(pa.Table.from_pylist(ev_buf, schema=event_schema))
                tr_writer.write_table(pa.Table.from_pylist(tr_buf, schema=trace_schema))
                ev_buf.clear()
                tr_buf.clear()
                print(f"Processed {total_traces:,} traces / {total_events:,} events ({time.monotonic() - t0:.1f}s)")

        if ev_buf:
            ev_writer.write_table(pa.Table.from_pylist(ev_buf, schema=event_schema))
        if tr_buf:
            tr_writer.write_table(pa.Table.from_pylist(tr_buf, schema=trace_schema))
    finally:
        ev_writer.close()
        tr_writer.close()

    dup_cases = sum(1 for c in case_id_counts.values() if c > 1)
    eda = {
        "dataset": "BPI Challenge 2019",
        "doi": "10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
        "license": "CC BY 4.0",
        "total_traces": total_traces,
        "total_events": total_events,
        "unique_case_ids": len(case_id_counts),
        "duplicate_case_ids": dup_cases,
        "unique_purchasing_documents": len(po_doc_set),
        "unique_vendors": len(vendor_set),
        "unique_companies": len(company_counts),
        "unique_activities": len(activity_counts),
        "min_timestamp": min_ts,
        "max_timestamp": max_ts,
        "out_of_order_events": out_of_order_events,
        "event_year_distribution": dict(year_counts.most_common()),
        "missing_trace_fields": dict(missing_trace_fields),
        "missing_event_fields": dict(missing_event_fields),
        "item_category_distribution": dict(item_category_counts.most_common()),
        "document_type_distribution": dict(doc_type_counts.most_common()),
        "spend_area_top15": dict(spend_area_counts.most_common(15)),
        "activity_distribution": dict(activity_counts.most_common()),
        "processing_seconds": round(time.monotonic() - t0, 2),
        "parquet_sizes_bytes": {
            "events.parquet": events_pq_path.stat().st_size,
            "traces.parquet": traces_pq_path.stat().st_size,
        },
    }
    EDA_OUT.write_text(json.dumps(eda, indent=2), encoding="utf-8")
    print("Completed XES -> Parquet conversion & EDA in", eda["processing_seconds"], "seconds.")
    return eda


if __name__ == "__main__":
    summary = stream_xes_to_parquet()
    print(json.dumps({
        "total_traces": summary["total_traces"],
        "total_events": summary["total_events"],
        "unique_vendors": summary["unique_vendors"],
        "unique_purchasing_documents": summary["unique_purchasing_documents"],
        "unique_activities": summary["unique_activities"],
        "min_timestamp": summary["min_timestamp"],
        "max_timestamp": summary["max_timestamp"],
        "item_category_distribution": summary["item_category_distribution"],
        "parquet_sizes_mb": {k: round(v / (1024 * 1024), 2) for k, v in summary["parquet_sizes_bytes"].items()},
    }, indent=2))
