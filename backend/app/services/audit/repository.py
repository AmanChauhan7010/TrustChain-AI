"""SQLite Persistence & Tamper-Evident Audit Repository."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import desc, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.security import canonical_sha256, resolve_within_directory
from backend.app.database.models import (
    AuditEventORM,
    DecisionRecordORM,
    FeedbackRecordORM,
    UploadedDocumentORM,
)
from backend.app.schemas import (
    DecisionAuditRecord,
    DecisionSummary,
    DecisionType,
    FeedbackRecordResponse,
    FeedbackSubmission,
    IntegrityVerifyResponse,
    MetricsOverview,
    PolicyStatus,
)
from backend.app.services.decision.orchestrator import DecisionOrchestrator
from backend.app.services.feedback.engine import ErrorAttributionEngine


_CHAIN_LOCKS: dict[str, threading.Lock] = {}
_CHAIN_LOCKS_GUARD = threading.Lock()


def _get_chain_lock(db: Session) -> threading.Lock:
    bind = db.get_bind()
    key = str(getattr(bind, "url", id(bind)))
    with _CHAIN_LOCKS_GUARD:
        lock = _CHAIN_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _CHAIN_LOCKS[key] = lock
        return lock


class AuditRepository:
    """Persists decision records, append-only audit events, feedback, and verifies integrity."""

    def __init__(self) -> None:
        self.attribution_engine = ErrorAttributionEngine()

    def get_last_record_hash(self, db: Session) -> str:
        last = db.query(DecisionRecordORM).order_by(desc(DecisionRecordORM.id)).first()
        return str(last.record_hash) if last else "GENESIS"

    def persist_chained_decision(self, db: Session, record: DecisionAuditRecord) -> DecisionAuditRecord:
        """Atomically assign previous_record_hash, recompute record_hash, and commit under DB write mutex."""
        lock = _get_chain_lock(db)
        with lock:
            if str(getattr(db.get_bind(), "dialect", None) and db.get_bind().dialect.name) == "sqlite":
                # Ensure SQLAlchemy session starts an immediate write lock cleanly without overlapping uncommitted state
                if db.in_transaction():
                    db.rollback()
                db.execute(text("BEGIN IMMEDIATE"))
            prev_hash = self.get_last_record_hash(db)
            record.previous_record_hash = prev_hash
            record.record_hash = DecisionOrchestrator.compute_record_hash(record)
            return self.save_decision(db, record)

    def save_decision(self, db: Session, record: DecisionAuditRecord) -> DecisionAuditRecord:
        inv_ref = next((r for r in record.input_document_references if r.get("doc_type") == "INVOICE"), {})
        v_ref = next((r for r in record.input_document_references if r.get("doc_type") == "VENDOR"), {})
        inv_amt = float(
            next((e.extracted_value for e in record.evidence_objects if e.field_name == "invoice_amount"), 0.0)
        )
        policy_fails = sum(1 for p in record.policy_evaluations if p.status == PolicyStatus.FAIL)

        orm_obj = DecisionRecordORM(
            decision_id=record.decision_id,
            case_id=record.case_id,
            invoice_id=str(inv_ref.get("id", record.case_id)),
            vendor_id=str(v_ref.get("id", "UNKNOWN")),
            invoice_amount=inv_amt,
            timestamp=record.timestamp,
            provisional_decision=record.provisional_decision.value,
            final_decision=record.final_decision.value,
            risk_probability=record.risk_prediction.invalid_invoice_probability,
            decision_confidence=record.confidence_estimate.decision_confidence,
            evidence_completeness=record.confidence_estimate.evidence_completeness,
            contradiction_count=len(record.contradictions),
            policy_fail_count=policy_fails,
            outcome_status=record.outcome_status,
            inference_latency_ms=record.inference_latency_ms,
            workspace_type=record.workspace_type,
            record_hash=record.record_hash,
            previous_record_hash=record.previous_record_hash,
            record_json=record.model_dump_json(),
        )
        db.add(orm_obj)
        self.log_event(
            db,
            event_type="DECISION_EVALUATED",
            entity_id=record.decision_id,
            payload={
                "case_id": record.case_id,
                "final_decision": record.final_decision.value,
                "record_hash": record.record_hash,
            },
        )
        db.commit()
        return record

    def log_event(self, db: Session, event_type: str, entity_id: str, payload: dict[str, Any]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        ev_id = f"EVT-{uuid.uuid4().hex[:12].upper()}"
        ev_hash = canonical_sha256({"event_id": ev_id, "event_type": event_type, "entity_id": entity_id, "timestamp": now_iso, "payload": payload})
        db.add(
            AuditEventORM(
                event_id=ev_id,
                event_type=event_type,
                entity_id=entity_id,
                timestamp=now_iso,
                payload_json=json.dumps(payload, default=str),
                event_hash=ev_hash,
            )
        )

    def get_decision(self, db: Session, decision_id: str) -> Optional[DecisionAuditRecord]:
        row = db.query(DecisionRecordORM).filter(DecisionRecordORM.decision_id == decision_id).first()
        if not row:
            return None
        record = DecisionAuditRecord(**json.loads(row.record_json))
        # Hydrate feedback history from FeedbackRecordORM (keeps original record_json immutable!)
        fb_rows = (
            db.query(FeedbackRecordORM)
            .filter(FeedbackRecordORM.decision_id == decision_id)
            .order_by(FeedbackRecordORM.id)
            .all()
        )
        record.feedback_history = [
            FeedbackRecordResponse(
                feedback_id=fb.feedback_id,
                decision_id=fb.decision_id,
                submitted_at=fb.submitted_at,
                actual_invoice_validity=fb.actual_invoice_validity,
                confirmed_fraud=fb.confirmed_fraud,
                actual_policy_compliance=fb.actual_policy_compliance,
                corrected_decision=DecisionType(fb.corrected_decision),
                decision_was_correct=fb.decision_was_correct,
                auditor_notes=fb.auditor_notes,
                error_attribution=json.loads(fb.error_attribution_json),
            )
            for fb in fb_rows
        ]
        record.outcome_status = row.outcome_status
        return record

    def list_decisions(
        self,
        db: Session,
        limit: int = 100,
        decision_filter: Optional[str] = None,
        workspace_type: Optional[str] = None,
        demo_db: Optional[Session] = None,
    ) -> list[DecisionSummary]:
        ws = "demo" if workspace_type == "synthetic_testing" else workspace_type
        cols = (
            DecisionRecordORM.decision_id,
            DecisionRecordORM.case_id,
            DecisionRecordORM.invoice_id,
            DecisionRecordORM.vendor_id,
            DecisionRecordORM.invoice_amount,
            DecisionRecordORM.timestamp,
            DecisionRecordORM.provisional_decision,
            DecisionRecordORM.final_decision,
            DecisionRecordORM.risk_probability,
            DecisionRecordORM.decision_confidence,
            DecisionRecordORM.evidence_completeness,
            DecisionRecordORM.contradiction_count,
            DecisionRecordORM.policy_fail_count,
            DecisionRecordORM.outcome_status,
            DecisionRecordORM.inference_latency_ms,
            DecisionRecordORM.workspace_type,
            DecisionRecordORM.record_hash,
        )
        rows = []
        if ws in {None, "all", "live"}:
            q = db.query(*cols)
            if decision_filter:
                q = q.filter(DecisionRecordORM.final_decision == decision_filter)
            if ws == "live":
                q = q.filter(DecisionRecordORM.workspace_type == "live")
            rows.extend(q.order_by(desc(DecisionRecordORM.id)).limit(limit).all())
        if demo_db is not None and ws in {None, "all", "real_world", "demo", "simulation", "fault_injection"}:
            qd = demo_db.query(*cols)
            if decision_filter:
                qd = qd.filter(DecisionRecordORM.final_decision == decision_filter)
            if ws in {"real_world", "demo", "simulation", "fault_injection"}:
                qd = qd.filter(DecisionRecordORM.workspace_type == ws)
            rows.extend(qd.order_by(desc(DecisionRecordORM.id)).limit(limit).all())

        rows.sort(key=lambda r: r.timestamp, reverse=True)
        rows = rows[:limit]
        return [
            DecisionSummary(
                decision_id=r.decision_id,
                case_id=r.case_id,
                invoice_id=r.invoice_id,
                vendor_id=r.vendor_id,
                invoice_amount=r.invoice_amount,
                timestamp=r.timestamp,
                provisional_decision=DecisionType(r.provisional_decision),
                final_decision=DecisionType(r.final_decision),
                risk_probability=r.risk_probability,
                decision_confidence=r.decision_confidence,
                evidence_completeness=r.evidence_completeness,
                contradiction_count=r.contradiction_count,
                policy_fail_count=r.policy_fail_count,
                outcome_status=r.outcome_status,
                inference_latency_ms=r.inference_latency_ms,
                workspace_type=r.workspace_type,
                record_hash=r.record_hash,
            )
            for r in rows
        ]

    def submit_feedback(
        self, db: Session, decision_id: str, submission: FeedbackSubmission
    ) -> FeedbackRecordResponse:
        record = self.get_decision(db, decision_id)
        if record is None:
            raise KeyError(f"Decision '{decision_id}' not found.")
        existing_fb = (
            db.query(FeedbackRecordORM).filter(FeedbackRecordORM.decision_id == decision_id).first()
        )
        if existing_fb is not None or record.outcome_status == "VERIFIED":
            raise ValueError(
                f"Duplicate feedback rejected: outcome feedback already recorded for decision '{decision_id}'."
            )

        attribution = self.attribution_engine.attribute(record, submission)
        fb_id = f"FB-{uuid.uuid4().hex[:10].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()
        was_correct = record.final_decision == submission.corrected_decision

        fb_orm = FeedbackRecordORM(
            feedback_id=fb_id,
            decision_id=decision_id,
            submitted_at=now_iso,
            actual_invoice_validity=submission.actual_invoice_validity,
            confirmed_fraud=submission.confirmed_fraud,
            actual_policy_compliance=submission.actual_policy_compliance,
            corrected_decision=submission.corrected_decision.value,
            decision_was_correct=was_correct,
            auditor_notes=submission.auditor_notes,
            error_attribution_json=attribution.model_dump_json(),
            confidence_components_json=json.dumps(record.confidence_estimate.components),
        )
        db.add(fb_orm)

        # Update status flag only (immutable record_json & record_hash remain untouched!)
        row = db.query(DecisionRecordORM).filter(DecisionRecordORM.decision_id == decision_id).first()
        if row:
            row.outcome_status = "VERIFIED"

        self.log_event(
            db,
            event_type="OUTCOME_FEEDBACK_RECORDED",
            entity_id=decision_id,
            payload={
                "feedback_id": fb_id,
                "corrected_decision": submission.corrected_decision.value,
                "error_category": attribution.primary_error_category,
            },
        )
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise ValueError(
                f"Duplicate feedback rejected: outcome feedback already recorded for decision '{decision_id}'."
            ) from exc

        return FeedbackRecordResponse(
            feedback_id=fb_id,
            decision_id=decision_id,
            submitted_at=now_iso,
            actual_invoice_validity=submission.actual_invoice_validity,
            confirmed_fraud=submission.confirmed_fraud,
            actual_policy_compliance=submission.actual_policy_compliance,
            corrected_decision=submission.corrected_decision,
            decision_was_correct=was_correct,
            auditor_notes=submission.auditor_notes,
            error_attribution=attribution,
        )

    def list_feedback(self, db: Session, limit: int = 100) -> list[dict[str, Any]]:
        rows = db.query(FeedbackRecordORM).order_by(desc(FeedbackRecordORM.id)).limit(limit).all()
        dec_ids = [fb.decision_id for fb in rows]
        dec_map: dict[str, DecisionRecordORM] = {}
        if dec_ids:
            for drow in db.query(DecisionRecordORM).filter(DecisionRecordORM.decision_id.in_(dec_ids)).all():
                dec_map[drow.decision_id] = drow
        out = []
        for fb in rows:
            drow = dec_map.get(fb.decision_id)
            ws = drow.workspace_type if drow is not None else "unknown"
            is_sens = False
            is_fault = False
            if drow is not None:
                try:
                    parsed = json.loads(drow.record_json)
                    is_sens = bool(parsed.get("is_sensitivity_run", False))
                    is_fault = bool((parsed.get("operating_mode") or {}).get("is_fault_injection", False))
                except Exception:
                    pass
            out.append(
                {
                    "feedback_id": fb.feedback_id,
                    "decision_id": fb.decision_id,
                    "workspace_type": ws,
                    "is_sensitivity_run": is_sens,
                    "is_fault_injection": is_fault,
                    "submitted_at": fb.submitted_at,
                    "actual_invoice_validity": fb.actual_invoice_validity,
                    "confirmed_fraud": fb.confirmed_fraud,
                    "actual_policy_compliance": fb.actual_policy_compliance,
                    "corrected_decision": fb.corrected_decision,
                    "decision_was_correct": fb.decision_was_correct,
                    "auditor_notes": fb.auditor_notes,
                    "error_attribution": json.loads(fb.error_attribution_json),
                    "confidence_components": json.loads(fb.confidence_components_json),
                }
            )
        return out

    @staticmethod
    def _verify_single_db_chain(
        session: Session, label: str
    ) -> tuple[int, int, int, int, list[dict[str, Any]], set[str]]:
        from backend.app.services.evidence.extractor import compute_evidence_provenance_hash

        rows = session.query(DecisionRecordORM).order_by(DecisionRecordORM.id).all()
        corrupted: list[dict[str, Any]] = []
        expected_prev = "GENESIS"
        verified = 0
        prov_verified = 0
        prov_corrupted = 0
        schema_versions: set[str] = set()

        for row in rows:
            record = DecisionAuditRecord(**json.loads(row.record_json))
            schema_ver = getattr(record, "hash_schema_version", "1.0") or "1.0"
            schema_versions.add(schema_ver)
            recomputed = DecisionOrchestrator.compute_record_hash(record, schema_version=schema_ver)
            chain_match = row.previous_record_hash == expected_prev and record.previous_record_hash == expected_prev
            hash_match = (row.record_hash == recomputed) and (record.record_hash == recomputed)

            corrupted_ev_ids: list[str] = []
            for ev in record.evidence_objects:
                expected_ev_hash = compute_evidence_provenance_hash(ev)
                if ev.provenance_hash == expected_ev_hash:
                    prov_verified += 1
                else:
                    prov_corrupted += 1
                    corrupted_ev_ids.append(ev.evidence_id)

            prov_match = len(corrupted_ev_ids) == 0
            if hash_match and chain_match and prov_match:
                verified += 1
            else:
                corrupted.append(
                    {
                        "chain_scope": label,
                        "decision_id": row.decision_id,
                        "schema_version": schema_ver,
                        "hash_match": hash_match,
                        "chain_match": chain_match,
                        "provenance_match": prov_match,
                        "corrupted_evidence_ids": corrupted_ev_ids,
                        "stored_hash": row.record_hash,
                        "recomputed_hash": recomputed,
                    }
                )
            expected_prev = row.record_hash
        return len(rows), verified, prov_verified, prov_corrupted, corrupted, schema_versions

    def verify_integrity(self, db: Session, demo_db: Optional[Session] = None) -> IntegrityVerifyResponse:
        settings = get_settings()
        live_tot, live_ver, p_ver, p_cor, live_corrupted, live_schemas = self._verify_single_db_chain(db, "live")
        live_valid = len(live_corrupted) == 0

        demo_tot = demo_ver = 0
        demo_corrupted: list[dict[str, Any]] = []
        demo_valid = True
        demo_schemas: set[str] = set()
        if demo_db is not None:
            demo_tot, demo_ver, dp_ver, dp_cor, demo_corrupted, demo_schemas = self._verify_single_db_chain(demo_db, "demo")
            p_ver += dp_ver
            p_cor += dp_cor
            demo_valid = len(demo_corrupted) == 0

        # Independently verify stored SHA-256 hashes against actual uploaded document bytes on disk
        doc_verified = 0
        doc_corrupted = 0
        doc_unavailable = 0
        all_corrupted = list(live_corrupted) + list(demo_corrupted)
        for doc_row in db.query(UploadedDocumentORM).all():
            try:
                target = resolve_within_directory(settings.UPLOAD_DIR, doc_row.filename)
                if not target.exists():
                    doc_unavailable += 1
                    continue
                actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
                if actual_sha == doc_row.sha256:
                    doc_verified += 1
                else:
                    doc_corrupted += 1
                    all_corrupted.append(
                        {
                            "chain_scope": "uploaded_file_bytes",
                            "document_id": doc_row.document_id,
                            "filename": doc_row.filename,
                            "stored_sha256": doc_row.sha256,
                            "actual_sha256": actual_sha,
                        }
                    )
            except Exception:
                doc_unavailable += 1

        all_schemas = sorted(live_schemas | demo_schemas)
        return IntegrityVerifyResponse(
            total_records=live_tot + demo_tot,
            verified_records=live_ver + demo_ver,
            provenance_verified_count=p_ver,
            provenance_corrupted_count=p_cor,
            document_files_verified=doc_verified,
            document_files_corrupted=doc_corrupted,
            document_files_unavailable=doc_unavailable,
            corrupted_records=all_corrupted,
            chain_valid=live_valid and demo_valid and doc_corrupted == 0,
            live_chain_valid=live_valid and doc_corrupted == 0,
            demo_chain_valid=demo_valid,
            hash_schema_versions=all_schemas,
            verification_timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def get_metrics_overview(
        self,
        db: Session,
        workspace_type: Optional[str] = None,
        demo_db: Optional[Session] = None,
    ) -> MetricsOverview:
        ws = "demo" if workspace_type == "synthetic_testing" else workspace_type
        cols = (
            DecisionRecordORM.decision_id,
            DecisionRecordORM.case_id,
            DecisionRecordORM.final_decision,
            DecisionRecordORM.risk_probability,
            DecisionRecordORM.decision_confidence,
            DecisionRecordORM.contradiction_count,
            DecisionRecordORM.policy_fail_count,
            DecisionRecordORM.outcome_status,
        )
        rows = []
        fb_rows: list[bool] = []
        if ws in {None, "all", "live"}:
            q = db.query(*cols)
            if ws == "live":
                q = q.filter(DecisionRecordORM.workspace_type == "live")
            live_rows = q.all()
            rows.extend(live_rows)
            if live_rows:
                dec_ids = [r.decision_id for r in live_rows]
                fb_rows.extend(
                    bool(r[0])
                    for r in db.query(FeedbackRecordORM.decision_was_correct)
                    .filter(FeedbackRecordORM.decision_id.in_(dec_ids))
                    .all()
                )
        if demo_db is not None and ws in {None, "all", "real_world", "demo", "simulation", "fault_injection"}:
            qd = demo_db.query(*cols)
            if ws in {"real_world", "demo", "simulation", "fault_injection"}:
                qd = qd.filter(DecisionRecordORM.workspace_type == ws)
            d_rows = qd.all()
            rows.extend(d_rows)
            if d_rows:
                dec_ids = [r.decision_id for r in d_rows]
                fb_rows.extend(
                    bool(r[0])
                    for r in demo_db.query(FeedbackRecordORM.decision_was_correct)
                    .filter(FeedbackRecordORM.decision_id.in_(dec_ids))
                    .all()
                )

        total = len(rows)
        unique_cases = len({r.case_id for r in rows})
        integrity = self.verify_integrity(db, demo_db=demo_db)
        if total == 0:
            return MetricsOverview(
                total_decisions=0,
                unique_cases_count=0,
                approved_count=0,
                rejected_count=0,
                manual_review_count=0,
                manual_review_rate=0.0,
                avg_confidence=0.0,
                avg_risk_probability=0.0,
                total_contradictions_detected=0,
                total_policy_violations=0,
                verified_outcomes_count=0,
                outcome_verification_rate=0.0,
                decision_accuracy_on_verified=None,
                audit_integrity_valid=integrity.chain_valid,
            )

        approved = sum(1 for r in rows if r.final_decision == DecisionType.APPROVE.value)
        rejected = sum(1 for r in rows if r.final_decision == DecisionType.REJECT.value)
        manual = sum(1 for r in rows if r.final_decision == DecisionType.MANUAL_REVIEW.value)
        verified_count = sum(1 for r in rows if r.outcome_status == "VERIFIED")
        acc_verified = round(sum(1 for ok in fb_rows if ok) / len(fb_rows), 4) if fb_rows else None

        risk_bins = [
            {"bucket": "0-20%", "count": sum(1 for r in rows if r.risk_probability < 0.2)},
            {"bucket": "20-40%", "count": sum(1 for r in rows if 0.2 <= r.risk_probability < 0.4)},
            {"bucket": "40-60%", "count": sum(1 for r in rows if 0.4 <= r.risk_probability < 0.6)},
            {"bucket": "60-80%", "count": sum(1 for r in rows if 0.6 <= r.risk_probability < 0.8)},
            {"bucket": "80-100%", "count": sum(1 for r in rows if r.risk_probability >= 0.8)},
        ]
        conf_bins = [
            {"bucket": "<55% (Low)", "count": sum(1 for r in rows if r.decision_confidence < 0.55)},
            {"bucket": "55-80% (Mod)", "count": sum(1 for r in rows if 0.55 <= r.decision_confidence < 0.80)},
            {"bucket": "80-100% (High)", "count": sum(1 for r in rows if r.decision_confidence >= 0.80)},
        ]

        return MetricsOverview(
            total_decisions=total,
            unique_cases_count=unique_cases,
            approved_count=approved,
            rejected_count=rejected,
            manual_review_count=manual,
            manual_review_rate=round(manual / total, 4),
            avg_confidence=round(sum(r.decision_confidence for r in rows) / total, 4),
            avg_risk_probability=round(sum(r.risk_probability for r in rows) / total, 4),
            total_contradictions_detected=sum(r.contradiction_count for r in rows),
            total_policy_violations=sum(r.policy_fail_count for r in rows),
            verified_outcomes_count=verified_count,
            outcome_verification_rate=round(verified_count / total, 4),
            decision_accuracy_on_verified=acc_verified,
            audit_integrity_valid=integrity.chain_valid,
            recent_decisions=self.list_decisions(db, limit=12, workspace_type=ws, demo_db=demo_db),
            decision_distribution=[
                {"name": "APPROVE", "value": approved},
                {"name": "REJECT", "value": rejected},
                {"name": "MANUAL_REVIEW", "value": manual},
            ],
            risk_distribution=risk_bins,
            confidence_distribution=conf_bins,
        )

    def save_uploaded_document(self, db: Session, doc_resp: Any) -> None:
        db.add(
            UploadedDocumentORM(
                document_id=doc_resp.document_id,
                filename=doc_resp.filename,
                file_type=doc_resp.file_type,
                size_bytes=doc_resp.size_bytes,
                sha256=doc_resp.sha256,
                extracted_json=json.dumps(doc_resp.extracted_fields, default=str),
                uploaded_at=datetime.now(timezone.utc).isoformat(),
            )
        )
        db.commit()

    @staticmethod
    def render_human_report(record: DecisionAuditRecord) -> str:
        lines = [
            f"======================================================================",
            f"TRUSTCHAIN AI — DECISION AUDIT REPORT",
            f"======================================================================",
            f"Decision ID        : {record.decision_id}",
            f"Case ID            : {record.case_id}",
            f"Timestamp          : {record.timestamp}",
            f"Provisional Dec.   : {record.provisional_decision.value}",
            f"Final Decision     : {record.final_decision.value}",
            f"Risk Probability   : {record.risk_prediction.invalid_invoice_probability:.4f} ({record.risk_prediction.predicted_risk_band})",
            f"Decision Confidence: {record.confidence_estimate.decision_confidence:.4f} ({record.confidence_estimate.confidence_band})",
            f"Evidence Complete. : {record.confidence_estimate.evidence_completeness:.4f}",
            f"Inference Latency  : {record.inference_latency_ms:.2f} ms",
            f"Policy Config Ver. : {record.policy_config_version}",
            f"Risk Model Ver.    : {record.risk_prediction.model_version}",
            f"Confidence Ver.    : {record.confidence_estimate.confidence_model_version}",
            f"Record SHA-256     : {record.record_hash}",
            f"Previous Hash      : {record.previous_record_hash}",
            f"",
            f"--- DECISION RATIONALE ---",
            *[f"  * {r}" for r in record.decision_rationale],
            f"",
            f"--- POLICY EVALUATIONS ---",
            *[f"  * [{p.status.value}] {p.policy_id} ({p.policy_name}, v{p.version}): {p.explanation}" for p in record.policy_evaluations],
            f"",
            f"--- CONTRADICTIONS ({len(record.contradictions)}) ---",
            *(
                [f"  * [{c.severity.value}] {c.conflict_type} ({c.detection_layer}): {c.explanation}" for c in record.contradictions]
                or ["  * None detected."]
            ),
            f"",
            f"--- MISSING INFORMATION ({len(record.missing_information)}) ---",
            *(
                [f"  * [{m.category}] {m.field_name}: {m.explanation}" for m in record.missing_information]
                or ["  * None."]
            ),
            f"",
            f"--- INDEPENDENT SELF-AUDIT CHECKS ---",
            *[f"  * [{'PASS' if c.passed else 'FAIL'}] {c.check_name}: {c.details}" for c in record.audit_findings.checks],
            f"",
            f"--- REQUIRED HUMAN ACTIONS ---",
            *([f"  * {a}" for a in record.required_human_actions] or ["  * None."]),
        ]
        return "\n".join(lines)
