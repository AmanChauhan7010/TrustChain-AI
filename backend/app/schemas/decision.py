"""Schemas for evidence, contradictions, policies, confidence, self-audit, graph, and feedback."""

from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class DecisionType(str, Enum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class PolicyStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    CONFLICTING = "CONFLICTING"
    MISSING = "MISSING"
    OUTDATED = "OUTDATED"


class ConflictSeverity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ResolutionStatus(str, Enum):
    UNRESOLVED = "UNRESOLVED"
    RESOLVED = "RESOLVED"
    UNCERTAIN = "UNCERTAIN"


class EvidenceObject(BaseModel):
    evidence_id: str
    document_id: str
    source_type: str
    source_name: str
    source_location: str
    page_number_or_record_id: str
    original_text_or_value: Any
    extracted_value: Any
    entity_id: str
    field_name: str
    extraction_timestamp: str
    source_timestamp: Optional[str] = None
    extraction_method: str
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    evidence_origin: str = "INDEPENDENTLY_VERIFIED"  # EXTRACTED_CLAIM | INDEPENDENTLY_VERIFIED | INFERRED | SIMULATED_OVERRIDE
    trusted_erp_value: Optional[Any] = None
    document_sha256: Optional[str] = None
    provenance_hash: str = ""


class ContradictionFinding(BaseModel):
    conflict_id: str
    evidence_a_id: str
    evidence_b_id: str
    conflict_type: str  # DETERMINISTIC | SEMANTIC_NLI
    detection_layer: str  # Layer1_Deterministic | Layer2_DeBERTa_NLI | Layer2_Fallback
    severity: ConflictSeverity
    model_confidence: float = Field(ge=0.0, le=1.0)
    explanation: str
    resolution_status: ResolutionStatus = ResolutionStatus.UNRESOLVED
    entity_id: str = ""
    field_name: str = ""


class MissingInfoItem(BaseModel):
    field_name: str
    category: str  # MISSING_DOCUMENT | MISSING_FIELD | UNVERIFIED | OUTDATED
    required_by_policies: list[str] = Field(default_factory=list)
    severity: str = "MEDIUM"
    explanation: str
    recommended_action: str


class PolicyRule(BaseModel):
    policy_id: str
    policy_name: str
    version: str
    effective_date: str
    active: bool = True
    condition: dict[str, Any]
    required_evidence: list[str] = Field(default_factory=list)
    severity: str
    recommended_action: str
    is_hard_block: bool = False
    explanation: str


class PolicyUpdateRequest(BaseModel):
    active: Optional[bool] = None
    severity: Optional[str] = None
    recommended_action: Optional[str] = None
    is_hard_block: Optional[bool] = None
    condition: Optional[dict[str, Any]] = None
    explanation: Optional[str] = None


class PolicyEvaluationResult(BaseModel):
    policy_id: str
    policy_name: str
    version: str
    status: PolicyStatus
    severity: str
    is_hard_block: bool
    recommended_action: str
    explanation: str
    evidence_ids: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)


class ShapFeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str  # INCREASES_RISK | DECREASES_RISK


class RiskPrediction(BaseModel):
    model_name: str
    model_version: str
    invalid_invoice_probability: float = Field(ge=0.0, le=1.0)
    predicted_risk_band: str  # LOW | MODERATE | HIGH
    top_features: list[ShapFeatureContribution] = Field(default_factory=list)
    feature_vector: dict[str, float] = Field(default_factory=dict)
    inference_mode: str = "trained_model"


class ConfidenceEstimate(BaseModel):
    decision_confidence: float = Field(ge=0.0, le=1.0)
    confidence_band: str  # HIGH | MODERATE | LOW
    confidence_model_version: str
    evidence_completeness: float = Field(ge=0.0, le=1.0)
    evidence_reliability: float = Field(ge=0.0, le=1.0)
    contradiction_uncertainty: float = Field(ge=0.0, le=1.0)
    base_model_uncertainty: float = Field(ge=0.0, le=1.0)
    abstention_recommended: bool
    thresholds_used: dict[str, float] = Field(default_factory=dict)
    components: dict[str, float] = Field(default_factory=dict)


class AuditCheckItem(BaseModel):
    check_name: str
    passed: bool
    severity: str
    details: str


class AuditFinding(BaseModel):
    audit_passed: bool
    provisional_decision: DecisionType
    audited_decision: DecisionType
    override_applied: bool
    override_reason: Optional[str] = None
    checks: list[AuditCheckItem] = Field(default_factory=list)
    required_human_actions: list[str] = Field(default_factory=list)
    audit_latency_ms: float = 0.0
    fault_injected: Optional[str] = None
    timestamp: str


class GraphNode(BaseModel):
    id: str
    node_type: str
    label: str
    status_style: str  # green | red | amber | blue | neutral
    data: dict[str, Any] = Field(default_factory=dict)
    position: dict[str, float] = Field(default_factory=lambda: {"x": 0.0, "y": 0.0})


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    relationship: str
    label: str = ""
    style_variant: str = "neutral"


class EvidenceGraphData(BaseModel):
    decision_id: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    stats: dict[str, int] = Field(default_factory=dict)


class ErrorAttributionResult(BaseModel):
    decision_id: str
    original_decision: str
    actual_outcome: str
    is_correct: bool
    primary_error_category: str
    attribution_certainty: str  # VERIFIED_CAUSE | SUSPECTED_CAUSE | NO_ERROR
    supporting_evidence: list[str] = Field(default_factory=list)
    recommended_corrective_action: str
    replay_notes: Optional[str] = None


class FeedbackSubmission(BaseModel):
    actual_invoice_validity: bool
    confirmed_fraud: Optional[bool] = None
    actual_policy_compliance: bool = True
    recommendation_appropriate: Optional[bool] = None
    corrected_decision: DecisionType
    auditor_notes: str = ""
    verified_error_category: Optional[str] = None


class FeedbackRecordResponse(BaseModel):
    feedback_id: str
    decision_id: str
    submitted_at: str
    actual_invoice_validity: bool
    confirmed_fraud: Optional[bool] = None
    actual_policy_compliance: bool
    corrected_decision: DecisionType
    decision_was_correct: bool
    auditor_notes: str
    error_attribution: ErrorAttributionResult


class DecisionAuditRecord(BaseModel):
    decision_id: str
    case_id: str
    timestamp: str
    input_document_references: list[dict[str, Any]]
    evidence_objects: list[EvidenceObject]
    contradictions: list[ContradictionFinding]
    missing_information: list[MissingInfoItem]
    applicable_policies: list[str]
    policy_evaluations: list[PolicyEvaluationResult]
    policy_config_version: str
    risk_prediction: RiskPrediction
    confidence_estimate: ConfidenceEstimate
    provisional_decision: DecisionType
    audit_findings: AuditFinding
    final_decision: DecisionType
    decision_rationale: list[str]
    required_human_actions: list[str]
    inference_latency_ms: float
    outcome_status: str = "PENDING_VERIFICATION"  # PENDING_VERIFICATION | VERIFIED
    feedback_history: list[FeedbackRecordResponse] = Field(default_factory=list)
    hash_schema_version: str = "2.0"
    record_hash: str = ""
    previous_record_hash: str = "GENESIS"
    is_sensitivity_run: bool = False
    workspace_type: str = "demo"
    operating_mode: dict[str, Any] = Field(default_factory=dict)


class DecisionSummary(BaseModel):
    decision_id: str
    case_id: str
    invoice_id: str
    vendor_id: str
    invoice_amount: float
    timestamp: str
    provisional_decision: DecisionType
    final_decision: DecisionType
    risk_probability: float
    decision_confidence: float
    evidence_completeness: float
    contradiction_count: int
    policy_fail_count: int
    outcome_status: str
    inference_latency_ms: float
    workspace_type: str = "demo"
    record_hash: str


class IntegrityVerifyResponse(BaseModel):
    total_records: int
    verified_records: int
    provenance_verified_count: int = 0
    provenance_corrupted_count: int = 0
    document_files_verified: int = 0
    document_files_corrupted: int = 0
    document_files_unavailable: int = 0
    corrupted_records: list[dict[str, Any]] = Field(default_factory=list)
    chain_valid: bool
    live_chain_valid: bool = True
    demo_chain_valid: bool = True
    hash_schema_versions: list[str] = Field(default_factory=list)
    verification_timestamp: str
    note: str = (
        "Local SHA-256 record hashes and hash chaining verify database consistency against "
        "accidental or unauthorized local modifications; this is not a distributed blockchain. "
        "Document content verification re-hashes original uploaded bytes on disk when available."
    )


class RecalibrateResponse(BaseModel):
    status: str
    previous_version: str
    new_version: str
    promoted: bool
    feedback_samples_used: int
    validation_samples_evaluated: int
    before_brier_score: float
    after_brier_score: float
    before_ece: float
    after_ece: float
    before_fa_per_invalid: float = 0.0
    after_fa_per_invalid: float = 0.0
    before_expected_cost: float = 0.0
    after_expected_cost: float = 0.0
    after_coverage: float = 0.0
    safety_gates: dict[str, bool] = Field(default_factory=dict)
    notes: str


class MetricsOverview(BaseModel):
    total_decisions: int
    unique_cases_count: int = 0
    approved_count: int
    rejected_count: int
    manual_review_count: int
    manual_review_rate: float
    avg_confidence: float
    avg_risk_probability: float
    total_contradictions_detected: int
    total_policy_violations: int
    verified_outcomes_count: int
    outcome_verification_rate: float
    decision_accuracy_on_verified: Optional[float] = None
    audit_integrity_valid: bool
    recent_decisions: list[DecisionSummary] = Field(default_factory=list)
    decision_distribution: list[dict[str, Any]] = Field(default_factory=list)
    risk_distribution: list[dict[str, Any]] = Field(default_factory=list)
    confidence_distribution: list[dict[str, Any]] = Field(default_factory=list)
