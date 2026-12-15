"""SQLAlchemy ORM models for decisions, append-only audit events, feedback, and uploads."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import relationship

from backend.app.database.session import Base


class UserORM(Base):
    """Application user account storing salted PBKDF2-HMAC-SHA256 credentials and RBAC role."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    role = Column(String(32), nullable=False, default="analyst")  # analyst | auditor | admin
    password_hash = Column(String(256), nullable=False)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(String(64), nullable=False)


class DecisionRecordORM(Base):
    __tablename__ = "decision_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    decision_id = Column(String(64), unique=True, nullable=False, index=True)
    case_id = Column(String(64), nullable=False, index=True)
    invoice_id = Column(String(64), nullable=False, index=True)
    vendor_id = Column(String(64), nullable=False, index=True)
    invoice_amount = Column(Float, nullable=False)
    timestamp = Column(String(64), nullable=False)
    provisional_decision = Column(String(32), nullable=False)
    final_decision = Column(String(32), nullable=False, index=True)
    risk_probability = Column(Float, nullable=False)
    decision_confidence = Column(Float, nullable=False)
    evidence_completeness = Column(Float, nullable=False)
    contradiction_count = Column(Integer, nullable=False, default=0)
    policy_fail_count = Column(Integer, nullable=False, default=0)
    outcome_status = Column(String(32), nullable=False, default="PENDING_VERIFICATION")
    inference_latency_ms = Column(Float, nullable=False, default=0.0)
    workspace_type = Column(String(32), nullable=False, default="demo", index=True)
    record_hash = Column(String(128), nullable=False)
    previous_record_hash = Column(String(128), nullable=False)
    record_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("ix_dec_ws_id", "workspace_type", "id"),
        Index("ix_dec_ws_final", "workspace_type", "final_decision"),
    )

    feedback_items = relationship("FeedbackRecordORM", back_populates="decision", cascade="all, delete-orphan")


class FeedbackRecordORM(Base):
    __tablename__ = "feedback_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    feedback_id = Column(String(64), unique=True, nullable=False, index=True)
    decision_id = Column(String(64), ForeignKey("decision_records.decision_id"), unique=True, nullable=False, index=True)
    submitted_at = Column(String(64), nullable=False)
    actual_invoice_validity = Column(Boolean, nullable=False)
    confirmed_fraud = Column(Boolean, nullable=True)
    actual_policy_compliance = Column(Boolean, nullable=False)
    corrected_decision = Column(String(32), nullable=False)
    decision_was_correct = Column(Boolean, nullable=False)
    auditor_notes = Column(Text, nullable=False, default="")
    error_attribution_json = Column(Text, nullable=False)
    confidence_components_json = Column(Text, nullable=False)

    decision = relationship("DecisionRecordORM", back_populates="feedback_items")


class AuditEventORM(Base):
    """Append-only event log for evaluations, feedback, policy changes, and recalibrations."""
    __tablename__ = "audit_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(64), unique=True, nullable=False, index=True)
    event_type = Column(String(64), nullable=False, index=True)
    entity_id = Column(String(64), nullable=False, index=True)
    timestamp = Column(String(64), nullable=False)
    payload_json = Column(Text, nullable=False)
    event_hash = Column(String(128), nullable=False)


class UploadedDocumentORM(Base):
    __tablename__ = "uploaded_documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), unique=True, nullable=False, index=True)
    filename = Column(String(256), nullable=False)
    file_type = Column(String(32), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    sha256 = Column(String(128), nullable=False)
    extracted_json = Column(Text, nullable=False)
    uploaded_at = Column(String(64), nullable=False)
