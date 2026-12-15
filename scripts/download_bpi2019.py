#!/usr/bin/env python3
"""Reproducible downloader for the official BPI Challenge 2019 dataset (4TU.ResearchData).

Resolving metadata from the official 4TU API / DOI, downloading with resume & retry support,
and verifying byte size, MD5 checksum, and IEEE-XES XML integrity.

Source: https://data.4tu.nl/articles/_/12715853/1
DOI:    https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1
License: CC BY 4.0 (Boudewijn van Dongen, Eindhoven University of Technology)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw" / "bpi_challenge_2019"
TARGET_FILE = RAW_DIR / "BPI_Challenge_2019.xes"
METADATA_FILE = RAW_DIR / "bpi2019_metadata.json"

OFFICIAL_API_URL = "https://data.4tu.nl/v2/articles/12715853"
FALLBACK_DOWNLOAD_URL = "https://data.4tu.nl/file/35ed7122-966a-484e-a0e1-749b64e3366d/864493d1-3a58-47f6-ad6f-27f95f995828"
EXPECTED_SIZE_BYTES = 728558522
EXPECTED_MD5 = "4eb909242351193a61e1c15b9c3cc814"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 TrustChain-AI/2.0"


def _resolve_official_metadata() -> dict:
    req = urllib.request.Request(OFFICIAL_API_URL, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        file_entry = next((f for f in meta.get("files", []) if f.get("name") == "BPI_Challenge_2019.xes"), None)
        if file_entry:
            return {
                "title": meta.get("title", "BPI Challenge 2019"),
                "doi": "10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
                "landing_page": "https://data.4tu.nl/articles/_/12715853/1",
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "authors": [a.get("full_name") for a in meta.get("authors", [])],
                "citation": (
                    "van Dongen, B. (2019). BPI Challenge 2019. 4TU.ResearchData. "
                    "https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1"
                ),
                "description": meta.get("description", ""),
                "file_name": file_entry["name"],
                "size_bytes": int(file_entry.get("size", EXPECTED_SIZE_BYTES)),
                "expected_md5": str(file_entry.get("computed_md5") or EXPECTED_MD5),
                "download_url": str(file_entry.get("download_url") or FALLBACK_DOWNLOAD_URL),
            }
    except Exception as exc:
        print(f"Warning: metadata API fallback used ({exc})")

    return {
        "title": "BPI Challenge 2019",
        "doi": "10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1",
        "landing_page": "https://data.4tu.nl/articles/_/12715853/1",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "authors": ["Boudewijn van Dongen"],
        "citation": (
            "van Dongen, B. (2019). BPI Challenge 2019. 4TU.ResearchData. "
            "https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1"
        ),
        "file_name": "BPI_Challenge_2019.xes",
        "size_bytes": EXPECTED_SIZE_BYTES,
        "expected_md5": EXPECTED_MD5,
        "download_url": FALLBACK_DOWNLOAD_URL,
    }


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_xes_integrity(path: Path, expected_size: int, expected_md5: str) -> dict:
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"Size mismatch: expected {expected_size} bytes, got {actual_size}")
    actual_md5 = _file_md5(path)
    if expected_md5 and actual_md5 != expected_md5:
        raise ValueError(f"MD5 mismatch: expected {expected_md5}, got {actual_md5}")
    with path.open("rb") as f:
        head = f.read(512).decode("utf-8", errors="ignore")
    if "<log" not in head or "xes" not in head.lower():
        raise ValueError("Invalid XES format: missing IEEE-XES <log> header.")
    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    return {
        "size_bytes": actual_size,
        "md5": actual_md5,
        "sha256": sha256.hexdigest(),
        "xes_header_valid": True,
    }


def download_with_resume(url: str, dest: Path, expected_size: int, max_retries: int = 8) -> None:
    part = dest.with_suffix(".xes.part")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_retries + 1):
        existing = part.stat().st_size if part.exists() else 0
        if existing >= expected_size and expected_size > 0:
            part.rename(dest)
            return
        headers = {"User-Agent": USER_AGENT}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                if mode == "wb" and existing > 0:
                    existing = 0
                downloaded = existing
                t0 = time.monotonic()
                last_log = t0
                with part.open(mode) as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_log >= 5.0 or downloaded == expected_size:
                            pct = 100.0 * downloaded / max(1, expected_size)
                            mb = downloaded / (1024 * 1024)
                            print(f"Downloading BPI_Challenge_2019.xes: {mb:.1f} MB ({pct:.1f}%)")
                            last_log = now
                if downloaded >= expected_size:
                    part.rename(dest)
                    return
        except Exception as exc:
            wait_s = min(30, 2 * attempt)
            print(f"Attempt {attempt}/{max_retries} interrupted ({exc}); retrying in {wait_s}s...")
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts.")


def main() -> int:
    meta = _resolve_official_metadata()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET_FILE.exists():
        try:
            ver = _verify_xes_integrity(TARGET_FILE, meta["size_bytes"], meta["expected_md5"])
            meta["verification"] = ver
            METADATA_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print("Verified existing BPI_Challenge_2019.xes:", json.dumps(ver))
            return 0
        except Exception as exc:
            print(f"Existing file failed verification ({exc}); re-downloading...")
            TARGET_FILE.unlink(missing_ok=True)

    download_with_resume(meta["download_url"], TARGET_FILE, meta["size_bytes"])
    ver = _verify_xes_integrity(TARGET_FILE, meta["size_bytes"], meta["expected_md5"])
    meta["verification"] = ver
    METADATA_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Download and verification succeeded:", json.dumps(ver))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
