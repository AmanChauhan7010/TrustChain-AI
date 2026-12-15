"""FastAPI application entry point for TrustChain AI."""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import case_loader, orchestrator, repo, router
from backend.app.core.auth import bootstrap_admin_from_env
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging, get_logger
from backend.app.database.models import DecisionRecordORM
from backend.app.database.session import DemoSessionLocal, SessionLocal, init_db

settings = get_settings()
configure_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)


def _seed_initial_demo_decisions() -> None:
    """Evaluate representative real BPI 2019 & demo cases into the isolated demo database."""
    db = DemoSessionLocal()
    try:
        count = db.query(DecisionRecordORM).count()
        if count > 0:
            return
        # Seed 4 diverse real BPI Challenge 2019 cases first, then 6 sandbox demo scenarios
        bpi_summaries = case_loader.list_cases(limit=80, include_synthetic=False, environment="real_world")
        picked_bpi: list[str] = []
        seen_cats: set[str] = set()
        for s in bpi_summaries:
            tag_key = f"{s.item_category}:{s.expected_decision}"
            if tag_key not in seen_cats:
                picked_bpi.append(s.case_id)
                seen_cats.add(tag_key)
            if len(picked_bpi) >= 4:
                break
        for cid in picked_bpi + ["DEMO-001", "DEMO-002", "DEMO-003", "DEMO-004", "DEMO-005", "DEMO-006"]:
            case = case_loader.get_case(cid)
            if case is None:
                continue
            rec = orchestrator.evaluate(case=case, previous_record_hash="EPHEMERAL")
            repo.persist_chained_decision(db, rec)
        logger.info("Seeded %d initial real BPI 2019 + demo decisions into isolated non-live DB.", len(picked_bpi) + 6)
    except Exception as exc:
        logger.warning(f"Initial demo seeding warning: {exc}")
    finally:
        db.close()


_INIT_LOCK = threading.Lock()
_INITIALIZED = False


def _ensure_runtime_initialized() -> None:
    """Idempotent initialization for both ASGI lifespan servers and serverless cold starts."""
    global _INITIALIZED
    cur_settings = get_settings()
    if not _INITIALIZED:
        with _INIT_LOCK:
            if not _INITIALIZED:
                init_db()
                live_db = SessionLocal()
                try:
                    bootstrap_admin_from_env(live_db)
                finally:
                    live_db.close()
                if cur_settings.APP_ENV.lower() != "production":
                    _seed_initial_demo_decisions()
                _INITIALIZED = True
    if cur_settings.ENABLE_NLI_MODEL:
        from backend.app.services.contradiction.detector import _load_nli_model

        _load_nli_model()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_runtime_initialized()
    yield


app = FastAPI(
    title="TrustChain AI — Self-Auditing Enterprise Decision Intelligence API",
    description=(
        "Enterprise invoice verification, fraud-risk assessment, contradiction detection, "
        "calibrated confidence estimation, independent self-auditing, and closed-loop feedback."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Requested-With"],
)

_RATE_WINDOWS: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    _ensure_runtime_initialized()
    cur_settings = get_settings()
    # Enforce Content-Length upper bound before reading payload
    content_len = request.headers.get("content-length")
    if content_len and content_len.isdigit():
        if int(content_len) > cur_settings.MAX_REQUEST_BODY_BYTES:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": "Request payload exceeds configured size ceiling."},
            )

    # Sliding-window rate limit per client IP (exempt health probes)
    path = request.url.path
    req_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()

    if not path.startswith("/health"):
        client_host = request.client.host if request.client else "unknown"
        now = time.monotonic()
        win = _RATE_WINDOWS[client_host]
        cutoff = now - 60.0
        while win and win[0] < cutoff:
            win.popleft()
        limit = max(1, int(cur_settings.RATE_LIMIT_PER_MINUTE))
        if len(win) >= limit:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded; retry shortly."},
                headers={"Retry-After": "60", "X-Request-ID": req_id},
            )
        win.append(now)

    response = await call_next(request)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self';"
    )
    if any(
        path.startswith(p)
        for p in ("/api", "/auth", "/decisions", "/audit", "/cases", "/feedback", "/policies", "/models", "/metrics", "/monitoring")
    ):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"

    if not path.startswith("/assets"):
        access_event = {
            "event": "http_request",
            "request_id": req_id,
            "method": request.method,
            "path": path,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
            "environment": cur_settings.APP_ENV,
            "error_category": (
                "auth_error"
                if response.status_code in {401, 403}
                else ("client_error" if 400 <= response.status_code < 500 else ("server_error" if response.status_code >= 500 else None))
            ),
        }
        logger.info(json.dumps(access_event))
    return response


@app.exception_handler(Exception)
async def sanitized_exception_handler(request: Request, exc: Exception):
    req_id = uuid.uuid4().hex[:10]
    logger.exception("Unhandled error [request_id=%s path=%s]: %s", req_id, request.url.path, exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error.", "request_id": req_id},
    )


app.include_router(router)
app.include_router(router, prefix="/api")

_FRONTEND_DIST = settings.ROOT_PATH / "frontend" / "dist"
if _FRONTEND_DIST.exists() and (_FRONTEND_DIST / "index.html").exists():
    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    _API_PREFIXES = (
        "/api",
        "/health",
        "/auth",
        "/documents",
        "/cases",
        "/decisions",
        "/feedback",
        "/models",
        "/metrics",
        "/monitoring",
        "/workspace",
        "/experiments",
        "/policies",
        "/audit",
        "/docs",
        "/openapi.json",
        "/redoc",
    )

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_production_spa(full_path: str):
        req_path = "/" + full_path.lstrip("/")
        if any(req_path == p or req_path.startswith(p + "/") for p in _API_PREFIXES):
            return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": "Not found."})
        candidate = (_FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and _FRONTEND_DIST.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(_FRONTEND_DIST / "index.html")
