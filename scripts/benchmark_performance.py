#!/usr/bin/env python3
"""Measure cold vs warm latency percentiles, concurrent SQLite write throughput, and RSS memory usage."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from backend.app.core.config import get_settings
from backend.app.main import _RATE_WINDOWS, app


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(q * (len(s) - 1))))
    return round(s[idx], 2)


def main() -> None:
    _RATE_WINDOWS.clear()
    settings = get_settings()
    settings.RATE_LIMIT_PER_MINUTE = 10000

    with TestClient(app) as client:
        # Cold request (triggers first-time NLI & ML model loading)
        t_cold0 = time.perf_counter()
        r_cold = client.post("/decisions/evaluate", json={"case_id": "DEMO-001", "persist": False})
        cold_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)
        assert r_cold.status_code == 200

        # Warm sequential single evaluations (20 runs)
        warm_latencies: list[float] = []
        for cid in ["DEMO-001", "DEMO-002", "DEMO-003", "DEMO-004", "DEMO-005"] * 4:
            t0 = time.perf_counter()
            r = client.post("/decisions/evaluate", json={"case_id": cid, "persist": False})
            assert r.status_code == 200
            warm_latencies.append((time.perf_counter() - t0) * 1000.0)

        # Read API latencies
        read_latencies: list[float] = []
        for ep in ["/health/ready", "/metrics", "/decisions", "/policies", "/monitoring"] * 4:
            t0 = time.perf_counter()
            r = client.get(ep)
            assert r.status_code == 200
            read_latencies.append((time.perf_counter() - t0) * 1000.0)

        # Concurrent persisted evaluations against SQLite WAL (12 requests, 6 workers)
        conc_latencies: list[float] = []
        def _conc_call(i: int) -> float:
            t0 = time.perf_counter()
            res = client.post("/decisions/evaluate", json={"case_id": f"DEMO-00{(i % 6) + 1}", "persist": True})
            assert res.status_code == 200
            return (time.perf_counter() - t0) * 1000.0

        t_conc0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            conc_latencies = list(pool.map(_conc_call, range(12)))
        conc_wall_s = round(time.perf_counter() - t_conc0, 3)

        audit_v = client.post("/audit/verify").json()
        assert audit_v["chain_valid"] is True

    ru_maxrss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is in bytes; Linux is in kilobytes
    rss_mb = round(ru_maxrss_kb / (1024 * 1024), 2) if sys.platform == "darwin" else round(ru_maxrss_kb / 1024.0, 2)

    report = {
        "platform": sys.platform,
        "cold_start_eval_ms": cold_ms,
        "warm_eval_latency_ms": {
            "samples": len(warm_latencies),
            "mean": round(sum(warm_latencies) / len(warm_latencies), 2),
            "p50": _pct(warm_latencies, 0.50),
            "p95": _pct(warm_latencies, 0.95),
            "p99": _pct(warm_latencies, 0.99),
        },
        "read_api_latency_ms": {
            "samples": len(read_latencies),
            "mean": round(sum(read_latencies) / len(read_latencies), 2),
            "p95": _pct(read_latencies, 0.95),
        },
        "concurrent_write_benchmark": {
            "requests": len(conc_latencies),
            "workers": 6,
            "wall_time_s": conc_wall_s,
            "throughput_req_per_s": round(len(conc_latencies) / max(0.001, conc_wall_s), 2),
            "p95_ms": _pct(conc_latencies, 0.95),
            "audit_chain_valid_after_concurrency": audit_v["chain_valid"],
        },
        "peak_process_rss_mb": rss_mb,
    }
    out = settings.REPORTS_DIR / "metrics" / "performance_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
