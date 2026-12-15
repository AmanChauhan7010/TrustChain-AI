"""FastAPI REST API endpoints for TrustChain AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, List, Optional

from fastapi import APIRouter, Cookie, Depends, File, Form, Header, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.core.auth import (
    VALID_ROLES,
    AuthUser,
    create_access_token,
    get_current_user_optional,
    hash_password,
    require_roles,
    revoke_token,
    verify_password,
)
from backend.app.core.config import get_settings
from backend.app.core.exceptions import ModelArtifactIntegrityError
from backend.app.core.logging import get_logger
from backend.app.core.security import resolve_within_directory
from backend.app.database.models import UserORM
from backend.app.database.session import get_db, get_demo_db
from backend.app.schemas import (
    CaseBundle,
    CaseSummary,
    DecisionAuditRecord,
    DecisionSummary,
    DocumentUploadResponse,
    EvaluateDecisionRequest,
    EvidenceGraphData,
    FeedbackRecordResponse,
    FeedbackSubmission,
    IntegrityVerifyResponse,
    MetricsOverview,
    PolicyRule,
    PolicyUpdateRequest,
    RecalibrateResponse,
)
from backend.app.services.audit.repository import AuditRepository
from backend.app.services.case_loader import CaseLoader
from backend.app.services.decision.orchestrator import DecisionOrchestrator
from backend.app.services.feedback.engine import ControlledRecalibrationEngine
from backend.app.services.graph.builder import EvidenceGraphGenerator
from backend.app.services.ingestion.document_ingestor import DocumentIngestionEngine
from backend.app.services.policies.engine import PolicyValidationEngine

logger = get_logger(__name__)
router = APIRouter()

# Shared service instances (stateless or thread-safe cached)
policy_engine = PolicyValidationEngine()
orchestrator = DecisionOrchestrator(policy_engine=policy_engine)
repo = AuditRepository()
case_loader = CaseLoader()
ingestor = DocumentIngestionEngine()
graph_builder = EvidenceGraphGenerator()
recalibration_engine = ControlledRecalibrationEngine()


@router.get("/health")
def health_check() -> dict[str, Any]:
    from backend.app.services.contradiction.detector import _NLI_PIPELINE

    settings = get_settings()
    registry_path = settings.MODELS_DIR / "model_registry.json"
    models_ready = registry_path.exists()
    nli_loaded = _NLI_PIPELINE.get("model") is not None
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "models_ready": models_ready,
        "nli_enabled": settings.ENABLE_NLI_MODEL,
        "nli_model_loaded": nli_loaded,
        "nli_status": "ACTIVE_DEBERTA_NLI" if nli_loaded else "DEGRADED_HEURISTIC_FALLBACK",
        "llm_provider": settings.LLM_PROVIDER,
        "offline_mode": settings.LLM_PROVIDER.lower() == "offline",
        "auth_enforced": settings.is_auth_enforced,
        "local_demo_mode": settings.is_local_demo_mode,
        "full_ai_ready": models_ready and (not settings.ENABLE_NLI_MODEL or nli_loaded),
    }


@router.get("/health/live")
def liveness_probe() -> dict[str, Any]:
    """Fast process liveness probe."""
    settings = get_settings()
    return {"status": "alive", "service": settings.APP_NAME, "environment": settings.APP_ENV}


@router.get("/health/ready")
def readiness_probe(
    response: Response,
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> dict[str, Any]:
    """Readiness probe checking DB connectivity, model artifact integrity, upload directory, and policies."""
    from sqlalchemy import text

    from backend.app.core.auth import is_strong_secret
    from backend.app.services.confidence.engine import _verify_and_load_confidence_bundle
    from backend.app.services.contradiction.detector import _NLI_PIPELINE
    from backend.app.services.decision.risk_engine import _verify_and_load_risk_bundle

    settings = get_settings()
    checks: dict[str, Any] = {}
    all_ok = True

    try:
        db.execute(text("SELECT 1"))
        demo_db.execute(text("SELECT 1"))
        checks["database"] = {"ok": True}
    except Exception as exc:
        logger.error("Readiness database probe failed: %s", exc)
        checks["database"] = {"ok": False, "error": "database_unavailable"}
        all_ok = False

    try:
        _verify_and_load_risk_bundle()
        _verify_and_load_confidence_bundle()
        checks["model_artifacts"] = {"ok": True}
    except Exception as exc:
        logger.error("Readiness model artifact probe failed: %s", exc)
        checks["model_artifacts"] = {"ok": False, "error": "model_artifact_verification_failed"}
        all_ok = False

    policies_ok = len(policy_engine.rules) > 0
    checks["policies"] = {"ok": policies_ok, "count": len(policy_engine.rules)}
    if not policies_ok:
        all_ok = False

    upload_ok = settings.UPLOAD_DIR.exists() and settings.UPLOAD_DIR.is_dir()
    checks["upload_dir"] = {"ok": upload_ok}
    if not upload_ok:
        all_ok = False

    if settings.APP_ENV.lower() == "production":
        sec_ok = is_strong_secret(settings.AUTH_SECRET_KEY)
        checks["security_config"] = {"ok": sec_ok}
        if not sec_ok:
            all_ok = False

    nli_loaded = _NLI_PIPELINE.get("model") is not None
    checks["semantic_nli"] = {
        "ok": True,
        "active": nli_loaded,
        "mode": "ACTIVE_DEBERTA_NLI" if nli_loaded else "DEGRADED_HEURISTIC_FALLBACK",
    }

    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        ready_status = "not_ready"
    elif settings.ENABLE_NLI_MODEL and not nli_loaded:
        ready_status = "ready_degraded_nli"
    else:
        ready_status = "ready"
    return {
        "status": ready_status,
        "full_ai_ready": all_ok and (not settings.ENABLE_NLI_MODEL or nli_loaded),
        "environment": settings.APP_ENV,
        "checks": checks,
    }


class LoginRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=8, max_length=128)


class DemoRoleSwitchRequest(BaseModel):
    role: str = Field(pattern="^(analyst|auditor|admin)$")


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=128)
    role: str = Field(pattern="^(analyst|auditor|admin)$")


@router.post("/auth/login")
def login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    row = db.query(UserORM).filter(UserORM.username == payload.username.strip()).first()
    if row is None or not row.is_active or not verify_password(payload.password, row.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(row.username, row.role, auth_mode="token")
    settings = get_settings()
    response.set_cookie(
        key="tc_session",
        value=token,
        httponly=True,
        samesite="lax",
        secure=(settings.APP_ENV.lower() == "production"),
        max_age=settings.AUTH_TOKEN_TTL_SECONDS,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"username": row.username, "role": row.role, "auth_mode": "token"},
    }


@router.post("/auth/logout")
def logout(
    response: Response,
    user: Optional[AuthUser] = Depends(get_current_user_optional),
) -> dict[str, Any]:
    if user and user.jti:
        revoke_token(user.jti)
    response.delete_cookie("tc_session")
    return {"status": "logged_out"}


@router.get("/auth/me")
def get_auth_me(
    user: Optional[AuthUser] = Depends(get_current_user_optional),
) -> dict[str, Any]:
    settings = get_settings()
    return {
        "authenticated": user is not None,
        "auth_enforced": settings.is_auth_enforced,
        "local_demo_mode": settings.is_local_demo_mode,
        "user": (
            {"username": user.username, "role": user.role, "auth_mode": user.auth_mode}
            if user is not None
            else None
        ),
    }


@router.post("/auth/demo-role")
def switch_demo_role(
    payload: DemoRoleSwitchRequest,
    response: Response,
) -> dict[str, Any]:
    """Explicitly isolated local-demo persona switcher; unconditionally blocked in production."""
    settings = get_settings()
    if not settings.is_local_demo_mode:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo role switching is disabled outside explicit LOCAL_DEMO_MODE in non-production environments.",
        )
    username = f"demo-{payload.role}"
    token = create_access_token(username, payload.role, auth_mode="demo_persona")
    response.set_cookie(
        key="tc_session",
        value=token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=settings.AUTH_TOKEN_TTL_SECONDS,
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"username": username, "role": payload.role, "auth_mode": "demo_persona"},
    }


@router.get("/auth/users")
def list_users(
    _admin: AuthUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    if _admin.auth_mode == "demo_persona":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions for this operation.")
    rows = db.query(UserORM).order_by(UserORM.id).all()
    return [
        {
            "username": r.username,
            "role": r.role,
            "is_active": r.is_active,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.post("/auth/users", status_code=status.HTTP_201_CREATED)
def create_user(
    payload: CreateUserRequest,
    _admin: AuthUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if _admin.auth_mode == "demo_persona":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions for this operation.")
    uname = payload.username.strip()
    if payload.role not in VALID_ROLES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported role.")
    if db.query(UserORM).filter(UserORM.username == uname).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists.")
    try:
        pw_hash = hash_password(payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    now_iso = datetime.now(timezone.utc).isoformat()
    db.add(
        UserORM(
            username=uname,
            role=payload.role,
            password_hash=pw_hash,
            is_active=True,
            created_at=now_iso,
        )
    )
    db.commit()
    return {"username": uname, "role": payload.role, "is_active": True, "created_at": now_iso}


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    document_role: str = Form(default="invoice"),
    _user: AuthUser = Depends(require_roles("analyst", "admin")),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    try:
        content = await file.read()
        result = ingestor.ingest_bytes(
            file.filename or "upload.txt",
            content,
            document_role=document_role,
        )
        repo.save_uploaded_document(db, result)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document upload failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed due to an internal error.",
        ) from exc


@router.post("/documents/upload-bundle")
async def upload_document_bundle(
    files: List[UploadFile] = File(...),
    roles_json: Optional[str] = Form(default=None),
    _user: AuthUser = Depends(require_roles("analyst", "admin")),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Upload a multi-document verification bundle (invoice, purchase_order, delivery_receipt, vendor_record, approval)."""
    try:
        parsed_roles: list[str] = []
        if roles_json:
            loaded = json.loads(roles_json)
            if isinstance(loaded, list):
                parsed_roles = [str(r) for r in loaded]
        items: list[tuple[str, bytes, str]] = []
        for idx, up in enumerate(files):
            raw = await up.read()
            role = parsed_roles[idx] if idx < len(parsed_roles) else "invoice"
            items.append((up.filename or f"document_{idx+1}.txt", raw, role))

        responses, parsed_bundle = ingestor.ingest_bundle(items)
        for doc_resp in responses:
            repo.save_uploaded_document(db, doc_resp)
        return {
            "bundle_id": parsed_bundle.case_id,
            "documents": [d.model_dump() for d in responses],
            "parsed_case_bundle": parsed_bundle.model_dump(),
            "conflicts": parsed_bundle.document_conflicts,
        }
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Multi-document bundle upload failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Multi-document bundle ingestion failed due to an internal error.",
        ) from exc


@router.get("/cases", response_model=list[CaseSummary])
def list_cases(
    limit: int = Query(default=40, ge=1, le=200),
    include_synthetic: bool = Query(default=True),
    environment: Optional[str] = Query(default=None),
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
) -> list[CaseSummary]:
    return case_loader.list_cases(limit=limit, include_synthetic=include_synthetic, environment=environment)


@router.get("/dataset/summary")
def get_dataset_summary(
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
) -> dict[str, Any]:
    """Return authoritative BPI Challenge 2019 dataset provenance, split counts, and EDA stats."""
    settings = get_settings()
    summary = case_loader.get_bpi_dataset_summary()
    eda_path = settings.REPORTS_DIR / "metrics" / "bpi2019_eda.json"
    eda = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}
    return {
        "primary_dataset": "BPI Challenge 2019",
        "summary": summary,
        "eda": eda,
    }


@router.get("/cases/{case_id}", response_model=CaseBundle)
def get_case(
    case_id: str,
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
) -> CaseBundle:
    case = case_loader.get_case(case_id)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Case '{case_id}' not found.")
    return case


@router.post("/decisions/evaluate", response_model=DecisionAuditRecord)
def evaluate_decision(
    request: EvaluateDecisionRequest,
    _user: AuthUser = Depends(require_roles("analyst", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> DecisionAuditRecord:
    settings = get_settings()
    if request.inject_fault_mode and settings.APP_ENV.lower() == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Controlled fault-injection mode is restricted to development/testing and disabled in production.",
        )
    case: Optional[CaseBundle] = None
    is_client_bundle = request.case_bundle is not None
    if is_client_bundle:
        # P0 security boundary: strip client-supplied is_independently_verified flags & authenticate server-side
        from backend.app.services.verification.erp_registry import TrustedERPLedger

        case, _ = TrustedERPLedger().sanitize_and_authenticate_client_bundle(request.case_bundle)
    elif request.case_id:
        case = case_loader.get_case(request.case_id)
    if case is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either a valid 'case_id' or a complete 'case_bundle'.",
        )

    is_synthetic_or_demo = bool(case.is_synthetic or case.case_id.upper().startswith("DEMO-") or case.case_id.upper().startswith("SYN-"))
    is_real_bpi = bool(case.data_origin == "real_bpi2019" or case.case_id.upper().startswith("BPI-"))
    if request.workspace_type == "live" and is_synthetic_or_demo:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Synthetic or DEMO cases cannot be assigned to the live workspace.",
        )

    # Server-side authoritative workspace routing (never trust client labels for live/demo isolation)
    if is_synthetic_or_demo:
        base_workspace = "demo"
    elif is_real_bpi:
        base_workspace = "real_world"
    elif is_client_bundle:
        base_workspace = "live" if request.workspace_type not in {"demo", "external"} else request.workspace_type
    else:
        base_workspace = (
            case.workspace_type
            if case.workspace_type in {"demo", "live", "external", "real_world"}
            else "demo"
        )

    if request.inject_fault_mode:
        authoritative_workspace = "fault_injection"
    elif request.overrides is not None:
        authoritative_workspace = "simulation"
    else:
        authoritative_workspace = base_workspace

    case = case.model_copy(update={"workspace_type": base_workspace})

    effective_persist = (
        request.persist
        if request.persist is not None
        else (request.overrides is None and request.inject_fault_mode is None)
    )
    target_db = db if authoritative_workspace == "live" else demo_db

    prev_hash = "EPHEMERAL"
    try:
        record = orchestrator.evaluate(
            case=case,
            overrides=request.overrides,
            use_llm_extraction=request.use_llm_extraction,
            previous_record_hash=prev_hash,
            inject_fault_mode=request.inject_fault_mode,
        )
    except ModelArtifactIntegrityError as exc:
        logger.error("Model artifact integrity failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML model artifacts failed integrity or schema verification; decision service unavailable.",
        ) from exc
    if effective_persist:
        repo.persist_chained_decision(target_db, record)
    return record


def _resolve_decision_across_dbs(decision_id: str, db: Session, demo_db: Session) -> Optional[DecisionAuditRecord]:
    return repo.get_decision(db, decision_id) or repo.get_decision(demo_db, decision_id)


@router.get("/decisions", response_model=list[DecisionSummary])
def list_decisions(
    limit: int = Query(default=100, ge=1, le=500),
    final_decision: Optional[str] = Query(default=None),
    workspace_type: Optional[str] = Query(default=None),
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> list[DecisionSummary]:
    return repo.list_decisions(
        db,
        limit=limit,
        decision_filter=final_decision,
        workspace_type=workspace_type,
        demo_db=demo_db,
    )


@router.get("/decisions/{decision_id}", response_model=DecisionAuditRecord)
def get_decision(
    decision_id: str,
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> DecisionAuditRecord:
    record = _resolve_decision_across_dbs(decision_id, db, demo_db)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Decision '{decision_id}' not found.")
    return record


@router.get("/decisions/{decision_id}/evidence")
def get_decision_evidence(
    decision_id: str,
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> dict[str, Any]:
    record = _resolve_decision_across_dbs(decision_id, db, demo_db)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Decision '{decision_id}' not found.")
    return {
        "decision_id": record.decision_id,
        "evidence_objects": [e.model_dump() for e in record.evidence_objects],
        "contradictions": [c.model_dump() for c in record.contradictions],
        "missing_information": [m.model_dump() for m in record.missing_information],
    }


@router.get("/decisions/{decision_id}/graph", response_model=EvidenceGraphData)
def get_decision_graph(
    decision_id: str,
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> EvidenceGraphData:
    record = _resolve_decision_across_dbs(decision_id, db, demo_db)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Decision '{decision_id}' not found.")
    return graph_builder.build(record)


@router.get("/decisions/{decision_id}/audit")
def get_decision_audit(
    decision_id: str,
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> dict[str, Any]:
    record = _resolve_decision_across_dbs(decision_id, db, demo_db)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Decision '{decision_id}' not found.")
    return {
        "decision_id": record.decision_id,
        "provisional_decision": record.provisional_decision.value,
        "final_decision": record.final_decision.value,
        "audit_findings": record.audit_findings.model_dump(),
        "record_hash": record.record_hash,
        "previous_record_hash": record.previous_record_hash,
        "policy_config_version": record.policy_config_version,
        "model_version": record.risk_prediction.model_version,
        "confidence_model_version": record.confidence_estimate.confidence_model_version,
    }


@router.get("/decisions/{decision_id}/export")
def export_decision_audit(
    decision_id: str,
    format: str = Query(default="json", pattern="^(json|report)$"),
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> Response:
    record = _resolve_decision_across_dbs(decision_id, db, demo_db)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Decision '{decision_id}' not found.")
    if format == "report":
        report_txt = repo.render_human_report(record)
        return PlainTextResponse(
            content=report_txt,
            headers={"Content-Disposition": f'attachment; filename="{decision_id}_audit_report.txt"'},
        )
    return Response(
        content=record.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{decision_id}_audit_record.json"'},
    )


@router.post("/decisions/{decision_id}/feedback", response_model=FeedbackRecordResponse)
def submit_decision_feedback(
    decision_id: str,
    submission: FeedbackSubmission,
    _user: AuthUser = Depends(require_roles("auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> FeedbackRecordResponse:
    target_db = db if repo.get_decision(db, decision_id) is not None else demo_db
    try:
        return repo.submit_feedback(target_db, decision_id, submission)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/feedback")
def list_feedback(
    limit: int = Query(default=100, ge=1, le=500),
    workspace_type: Optional[str] = Query(default=None),
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> list[dict[str, Any]]:
    ws = "demo" if workspace_type == "synthetic_testing" else workspace_type
    combined: list[dict[str, Any]] = []
    if ws in {None, "all", "live"}:
        combined.extend(repo.list_feedback(db, limit=limit))
    if ws in {None, "all", "real_world", "demo", "simulation", "fault_injection"}:
        d_fb = repo.list_feedback(demo_db, limit=limit)
        if ws in {"real_world", "demo", "simulation", "fault_injection"}:
            d_fb = [f for f in d_fb if f.get("workspace_type") == ws]
        combined.extend(d_fb)
    combined.sort(key=lambda x: str(x.get("submitted_at", "")), reverse=True)
    return combined[:limit]


@router.post("/models/recalibrate", response_model=RecalibrateResponse)
def recalibrate_confidence(
    _admin: AuthUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> RecalibrateResponse:
    """Ordinary production recalibration: requires defensible minimum verified LIVE non-simulation feedback samples."""
    live_fb = [
        f
        for f in repo.list_feedback(db, limit=500)
        if f.get("workspace_type") == "live"
        and not f.get("is_sensitivity_run", False)
        and not f.get("is_fault_injection", False)
    ]
    res = recalibration_engine.recalibrate(live_fb, is_demo_mode=False)
    repo.log_event(
        db,
        event_type="CONFIDENCE_RECALIBRATION",
        entity_id=res.new_version,
        payload=res.model_dump(),
    )
    db.commit()
    return res


@router.post("/feedback/demo-batch")
def run_demo_feedback_batch(
    _admin: AuthUser = Depends(require_roles("admin")),
    demo_db: Session = Depends(get_demo_db),
) -> dict[str, Any]:
    """Isolated demonstration feedback batch + recalibration (never touches live DB or live model registry)."""
    if get_settings().APP_ENV.lower() == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo batch learning endpoint is disabled in production.",
        )
    from backend.app.schemas import DecisionType, FeedbackSubmission

    decs = repo.list_decisions(demo_db, limit=20)
    submitted = []
    for d in decs:
        if d.outcome_status == "VERIFIED":
            continue
        case = case_loader.get_case(d.case_id)
        if case is None or case.ground_truth_outcome is None:
            continue
        gt = case.ground_truth_outcome
        corr = DecisionType(case.expected_decision) if case.expected_decision in {"APPROVE", "REJECT", "MANUAL_REVIEW"} else d.final_decision
        fb = repo.submit_feedback(
            demo_db,
            d.decision_id,
            FeedbackSubmission(
                actual_invoice_validity=gt.actual_invoice_validity,
                confirmed_fraud=gt.actual_fraud_indicator,
                actual_policy_compliance=gt.verified_policy_compliance,
                corrected_decision=corr,
                auditor_notes=f"Verified demo batch outcome: {gt.auditor_findings}",
            ),
        )
        submitted.append(fb.model_dump())

    demo_fb = [{**f, "workspace_type": "demo"} for f in repo.list_feedback(demo_db, limit=500)]
    recal = recalibration_engine.recalibrate(demo_fb, min_feedback_samples=1, is_demo_mode=True)
    repo.log_event(
        demo_db,
        event_type="DEMO_BATCH_FEEDBACK_RECALIBRATION",
        entity_id=recal.new_version,
        payload=recal.model_dump(),
    )
    demo_db.commit()
    return {
        "newly_verified_count": len(submitted),
        "recalibration": recal.model_dump(),
    }


@router.get("/models/versions")
def get_model_versions(
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
) -> dict[str, Any]:
    settings = get_settings()
    reg_path = settings.MODELS_DIR / "model_registry.json"
    if not reg_path.exists():
        return {"active_risk_model": None, "active_confidence_model": None, "history": []}
    return json.loads(reg_path.read_text(encoding="utf-8"))


@router.get("/metrics", response_model=MetricsOverview)
def get_metrics(
    workspace_type: Optional[str] = Query(default=None),
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> MetricsOverview:
    return repo.get_metrics_overview(db, workspace_type=workspace_type, demo_db=demo_db)


@router.post("/workspace/reset-demo")
def reset_demo_workspace(
    _admin: AuthUser = Depends(require_roles("admin")),
    demo_db: Session = Depends(get_demo_db),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Reset ONLY the isolated demo database (data/trustchain_demo.db). Never deletes live audit history."""
    if get_settings().APP_ENV.lower() == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Demo workspace reset endpoint is disabled in production.",
        )
    from backend.app.database.models import AuditEventORM, DecisionRecordORM, FeedbackRecordORM

    demo_db.query(FeedbackRecordORM).delete()
    removed = demo_db.query(DecisionRecordORM).delete()
    demo_db.query(AuditEventORM).delete()
    demo_db.commit()

    seeded = 0
    # Seed 4 representative real BPI 2019 procurement cases + synthetic demo scenarios
    bpi_list = case_loader.list_cases(limit=40, include_synthetic=False, environment="real_world")
    demo_list = case_loader.list_cases(limit=6, include_synthetic=False, environment="synthetic_testing")
    for summary in (bpi_list[:4] + demo_list[:6]):
        case = case_loader.get_case(summary.case_id)
        if case is None:
            continue
        rec = orchestrator.evaluate(case, previous_record_hash="EPHEMERAL")
        repo.persist_chained_decision(demo_db, rec)
        seeded += 1

    preserved_live = db.query(DecisionRecordORM).count()
    return {
        "removed_demo_records": removed,
        "seeded_demo_records": seeded,
        "preserved_live_records": preserved_live,
    }


_EXPERIMENTS_CACHE: dict[str, Any] = {"mtime_key": None, "payload": None}


@router.get("/experiments/results")
def get_experiment_results(
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
) -> dict[str, Any]:
    settings = get_settings()
    metrics_dir = settings.REPORTS_DIR / "metrics"
    file_specs = [
        ("training_report.json", "training_report"),
        ("evaluation_report.json", "evaluation_report"),
        ("fault_injection_benchmark.json", "fault_injection_benchmark"),
        ("external_and_nli_benchmarks.json", "external_and_nli_benchmarks"),
        ("feedback_learning_report.json", "feedback_learning_report"),
        ("bpi2019_eda.json", "bpi2019_eda"),
        ("bpi2019_feature_audit.json", "bpi2019_feature_audit"),
    ]
    mtime_sig = tuple(
        (metrics_dir / fname).stat().st_mtime if (metrics_dir / fname).exists() else 0.0
        for fname, _ in file_specs
    )
    if _EXPERIMENTS_CACHE["mtime_key"] == mtime_sig and _EXPERIMENTS_CACHE["payload"] is not None:
        return _EXPERIMENTS_CACHE["payload"]

    out: dict[str, Any] = {}
    for fname, key in file_specs:
        p = metrics_dir / fname
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    bpi_sum = case_loader.get_bpi_dataset_summary()
    if bpi_sum:
        out["bpi2019_dataset_summary"] = bpi_sum
    reg_ext = settings.DATA_DIR / "external" / "dataset_registry.json"
    if reg_ext.exists():
        out["dataset_registry"] = json.loads(reg_ext.read_text(encoding="utf-8"))
    figures_dir = settings.REPORTS_DIR / "figures"
    if figures_dir.exists():
        out["figures"] = sorted([f.name for f in figures_dir.glob("*.png")])
    _EXPERIMENTS_CACHE["mtime_key"] = mtime_sig
    _EXPERIMENTS_CACHE["payload"] = out
    return out


@router.get("/experiments/figures/{filename}")
def get_experiment_figure(
    filename: str,
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
) -> FileResponse:
    settings = get_settings()
    try:
        target = resolve_within_directory(settings.REPORTS_DIR / "figures", filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not target.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Figure not found.")
    return FileResponse(target)


@router.get("/policies", response_model=dict[str, Any])
def get_policies(
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
) -> dict[str, Any]:
    return {
        "config_version": policy_engine.config_version,
        "policies": [p.model_dump() for p in policy_engine.rules],
    }


@router.put("/policies/{policy_id}", response_model=PolicyRule)
def update_policy(
    policy_id: str,
    patch: PolicyUpdateRequest,
    _admin: AuthUser = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> PolicyRule:
    try:
        updated = policy_engine.update_policy(policy_id, patch)
        repo.log_event(
            db,
            event_type="POLICY_UPDATED",
            entity_id=policy_id,
            payload=updated.model_dump(),
        )
        db.commit()
        return updated
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/audit/verify", response_model=IntegrityVerifyResponse)
def verify_audit_integrity(
    _user: AuthUser = Depends(require_roles("auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> IntegrityVerifyResponse:
    return repo.verify_integrity(db, demo_db=demo_db)


@router.get("/monitoring")
def get_operational_monitoring(
    _user: AuthUser = Depends(require_roles("analyst", "auditor", "admin")),
    db: Session = Depends(get_db),
    demo_db: Session = Depends(get_demo_db),
) -> dict[str, Any]:
    """Operational telemetry, NLI fallback rate, latency percentiles, artifact checks, and guarded drift status."""
    from backend.app.database.models import DecisionRecordORM
    from backend.app.services.confidence.engine import _verify_and_load_confidence_bundle
    from backend.app.services.decision.risk_engine import _verify_and_load_risk_bundle

    live_rows = db.query(DecisionRecordORM).order_by(DecisionRecordORM.id).all()
    demo_rows = demo_db.query(DecisionRecordORM).order_by(DecisionRecordORM.id).all()
    min_samples = 30

    def _summarize(rows: list[DecisionRecordORM]) -> dict[str, Any]:
        if not rows:
            return {"count": 0, "avg_latency_ms": 0.0, "p95_latency_ms": 0.0, "fallback_rate": 0.0, "override_rate": 0.0}
        lats = sorted(float(r.inference_latency_ms) for r in rows)
        p95_idx = min(len(lats) - 1, max(0, int(0.95 * (len(lats) - 1))))
        nli_fb = 0
        overrides = 0
        for r in rows:
            try:
                parsed = json.loads(r.record_json)
                if (parsed.get("operating_mode") or {}).get("nli_fallback_active"):
                    nli_fb += 1
                if (parsed.get("audit_findings") or {}).get("override_applied"):
                    overrides += 1
            except Exception:
                pass
        return {
            "count": len(rows),
            "avg_latency_ms": round(sum(lats) / len(lats), 2),
            "p95_latency_ms": round(lats[p95_idx], 2),
            "fallback_rate": round(nli_fb / len(rows), 4),
            "override_rate": round(overrides / len(rows), 4),
        }

    drift_status = "INSUFFICIENT_SAMPLE_SIZE"
    drift_details: dict[str, Any] = {"min_samples_required": min_samples, "observed_live_samples": len(live_rows)}
    if len(live_rows) >= min_samples:
        avg_risk = sum(r.risk_probability for r in live_rows) / len(live_rows)
        avg_conf = sum(r.decision_confidence for r in live_rows) / len(live_rows)
        mr_rate = sum(1 for r in live_rows if r.final_decision == "MANUAL_REVIEW") / len(live_rows)
        # Training baseline reference from evaluation_report: risk mean ~0.13, mr ~0.27
        drift_flag = avg_risk > 0.35 or avg_conf < 0.72 or mr_rate > 0.65
        drift_status = "ELEVATED_SHIFT_WARNING" if drift_flag else "NOMINAL"
        drift_details.update({
            "live_avg_risk_probability": round(avg_risk, 4),
            "live_avg_confidence": round(avg_conf, 4),
            "live_manual_review_rate": round(mr_rate, 4),
        })

    risk_ok = True
    conf_ok = True
    try:
        _verify_and_load_risk_bundle()
    except Exception:
        risk_ok = False
    try:
        _verify_and_load_confidence_bundle()
    except Exception:
        conf_ok = False

    return {
        "status": "ok" if (risk_ok and conf_ok) else "degraded",
        "model_artifact_integrity": {"risk_model_ok": risk_ok, "confidence_model_ok": conf_ok},
        "drift_status": drift_status,
        "drift_details": drift_details,
        "live_telemetry": _summarize(live_rows),
        "demo_telemetry": _summarize(demo_rows),
    }
