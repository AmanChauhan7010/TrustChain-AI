"""Security helpers: path sanitization, upload validation, prompt-injection defense, hashing."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(an?|the)\s+", re.IGNORECASE),
    re.compile(r"override\s+(policy|decision|rules?)", re.IGNORECASE),
    re.compile(r"force\s+decision\s*:\s*(approve|reject)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]


def safe_filename(filename: str) -> str:
    """Strip directory traversal components and unsafe characters."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("Invalid filename.")
    return cleaned


def resolve_within_directory(base_dir: Path, filename: str) -> Path:
    """Ensure resolved path remains strictly inside base_dir."""
    cleaned = safe_filename(filename)
    base_resolved = base_dir.resolve()
    target = (base_resolved / cleaned).resolve()
    if not str(target).startswith(str(base_resolved) + "/") and target != base_resolved:
        raise ValueError("Path traversal attempt detected.")
    return target


def sanitize_untrusted_text(text: str, max_chars: int = 20000) -> tuple[str, list[str]]:
    """Bound text length and flag suspected prompt-injection directives without executing them."""
    bounded = text[:max_chars]
    flags: list[str] = []
    for pattern in INJECTION_PATTERNS:
        if pattern.search(bounded):
            flags.append(pattern.pattern)
    # Strip control characters except newline/tab
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", bounded)
    return cleaned, flags


def canonical_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable object."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def chained_sha256(payload: Any, prev_hash: str) -> str:
    """Compute SHA-256 chained with the previous record hash."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    combined = f"{prev_hash}:{serialized}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()
