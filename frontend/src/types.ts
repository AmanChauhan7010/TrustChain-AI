export type DecisionType = "APPROVE" | "REJECT" | "MANUAL_REVIEW";
export type PolicyStatus = "PASS" | "FAIL" | "UNKNOWN" | "NOT_APPLICABLE";
export type WorkspaceFilter = "all" | "real_world" | "demo" | "live";

export interface CaseSummary {
  case_id: string;
  title: string;
  scenario_tag: string;
  data_origin?: string;
  workspace_type?: string;
  invoice_id: string;
  vendor_id: string;
  invoice_amount: number;
  currency: string;
  expected_decision?: string | null;
  item_category?: string | null;
  spend_area?: string | null;
  description: string;
}

export interface CaseBundle {
  case_id: string;
  title: string;
  scenario_tag: string;
  description: string;
  is_synthetic: boolean;
  data_origin?: string;
  workspace_type?: string;
  process_context?: Record<string, unknown>;
  invoice: {
    invoice_id: string;
    vendor_id: string;
    purchase_order_id?: string | null;
    invoice_amount: number;
    invoice_date: string;
    currency: string;
    item_count: number;
    tax_amount?: number | null;
    subtotal_amount?: number | null;
    freight_amount?: number | null;
    line_items?: Record<string, unknown>[];
    payment_terms?: string | null;
    bank_account_identifier?: string | null;
    is_duplicate_invoice: boolean;
    bank_account_changed: boolean;
    bank_change_approved: boolean;
    invoice_text?: string | null;
    source_document_id?: string | null;
    source_document_sha256?: string | null;
  };
  vendor?: {
    vendor_id: string;
    vendor_name?: string | null;
    registration_status?: string | null;
    vendor_age_days?: number | null;
    historical_transaction_count?: number | null;
    historical_dispute_rate?: number | null;
    historical_invalid_invoice_rate?: number | null;
    average_invoice_amount?: number | null;
    verified_bank_account?: boolean | null;
    registered_bank_account?: string | null;
    vendor_risk_indicators: string[];
    is_independently_verified?: boolean;
    source_document_id?: string | null;
    source_document_sha256?: string | null;
  } | null;
  purchase_order?: {
    purchase_order_id: string;
    approved_amount?: number | null;
    ordered_quantity?: number | null;
    authorized_vendor_id?: string | null;
    approval_timestamp?: string | null;
    purchase_order_status?: string | null;
    currency?: string | null;
    is_independently_verified?: boolean;
    source_document_id?: string | null;
    source_document_sha256?: string | null;
  } | null;
  delivery_receipt?: {
    delivery_id: string;
    purchase_order_id?: string | null;
    delivered_quantity?: number | null;
    delivery_status?: string | null;
    delivery_date?: string | null;
    damage_status?: string | null;
    delivery_notes?: string | null;
    inspection_notes?: string | null;
    is_independently_verified?: boolean;
    source_document_id?: string | null;
    source_document_sha256?: string | null;
  } | null;
  manager_approval?: {
    approval_id?: string | null;
    invoice_id: string;
    manager_approval_present: boolean;
    executive_approval_present: boolean;
    approver_role?: string | null;
    approval_timestamp?: string | null;
    is_independently_verified?: boolean;
    source_document_id?: string | null;
    source_document_sha256?: string | null;
  } | null;
  document_conflicts?: Record<string, unknown>[];
  expected_decision?: string | null;
}

export interface SensitivityOverride {
  invoice_amount?: number;
  po_approved_amount?: number;
  delivered_quantity?: number;
  ordered_quantity?: number;
  manager_approval_present?: boolean;
  executive_approval_present?: boolean;
  vendor_verified_bank_account?: boolean;
  vendor_registration_status?: string;
  is_duplicate_invoice?: boolean;
  bank_account_changed?: boolean;
  bank_change_approved?: boolean;
  delivery_notes?: string;
  inspection_notes?: string;
}

export interface EvidenceObject {
  evidence_id: string;
  document_id: string;
  source_type: string;
  source_name: string;
  source_location: string;
  page_number_or_record_id: string;
  original_text_or_value: unknown;
  extracted_value: unknown;
  entity_id: string;
  field_name: string;
  extraction_timestamp: string;
  source_timestamp?: string | null;
  extraction_method: string;
  extraction_confidence: number;
  verification_status: string;
  evidence_origin?: string;
  trusted_erp_value?: unknown;
  document_sha256?: string | null;
  provenance_hash: string;
}

export interface ContradictionFinding {
  conflict_id: string;
  evidence_a_id: string;
  evidence_b_id: string;
  conflict_type: string;
  detection_layer: string;
  severity: string;
  model_confidence: number;
  explanation: string;
  resolution_status: string;
  entity_id: string;
  field_name: string;
}

export interface MissingInfoItem {
  field_name: string;
  category: string;
  required_by_policies: string[];
  severity: string;
  explanation: string;
  recommended_action: string;
}

export interface PolicyEvaluationResult {
  policy_id: string;
  policy_name: string;
  version: string;
  status: PolicyStatus;
  severity: string;
  is_hard_block: boolean;
  recommended_action: string;
  explanation: string;
  evidence_ids: string[];
  missing_fields: string[];
}

export interface ShapFeatureContribution {
  feature: string;
  value: number;
  shap_value: number;
  direction: string;
}

export interface RiskPrediction {
  model_name: string;
  model_version: string;
  invalid_invoice_probability: number;
  predicted_risk_band: string;
  top_features: ShapFeatureContribution[];
  feature_vector: Record<string, number>;
  inference_mode: string;
}

export interface ConfidenceEstimate {
  decision_confidence: number;
  confidence_band: string;
  confidence_model_version: string;
  evidence_completeness: number;
  evidence_reliability: number;
  contradiction_uncertainty: number;
  base_model_uncertainty: number;
  abstention_recommended: boolean;
  thresholds_used: Record<string, number>;
  components: Record<string, number>;
}

export interface AuditFinding {
  audit_passed: boolean;
  provisional_decision: DecisionType;
  audited_decision: DecisionType;
  override_applied: boolean;
  override_reason?: string | null;
  checks: { check_name: string; passed: boolean; severity: string; details: string }[];
  required_human_actions: string[];
  audit_latency_ms?: number;
  fault_injected?: string | null;
  timestamp: string;
}

export interface ErrorAttributionResult {
  decision_id: string;
  original_decision: string;
  actual_outcome: string;
  is_correct: boolean;
  primary_error_category: string;
  attribution_certainty: string;
  supporting_evidence: string[];
  recommended_corrective_action: string;
  replay_notes?: string | null;
}

export interface FeedbackRecordResponse {
  feedback_id: string;
  decision_id: string;
  submitted_at: string;
  actual_invoice_validity: boolean;
  confirmed_fraud?: boolean | null;
  actual_policy_compliance: boolean;
  corrected_decision: DecisionType;
  decision_was_correct: boolean;
  auditor_notes: string;
  error_attribution: ErrorAttributionResult;
}

export interface DecisionAuditRecord {
  decision_id: string;
  case_id: string;
  timestamp: string;
  input_document_references: Record<string, unknown>[];
  evidence_objects: EvidenceObject[];
  contradictions: ContradictionFinding[];
  missing_information: MissingInfoItem[];
  applicable_policies: string[];
  policy_evaluations: PolicyEvaluationResult[];
  policy_config_version: string;
  risk_prediction: RiskPrediction;
  confidence_estimate: ConfidenceEstimate;
  provisional_decision: DecisionType;
  audit_findings: AuditFinding;
  final_decision: DecisionType;
  decision_rationale: string[];
  required_human_actions: string[];
  inference_latency_ms: number;
  outcome_status: string;
  feedback_history: FeedbackRecordResponse[];
  hash_schema_version?: string;
  record_hash: string;
  previous_record_hash: string;
  is_sensitivity_run: boolean;
  workspace_type?: string;
  operating_mode: Record<string, unknown>;
}

export interface DecisionSummary {
  decision_id: string;
  case_id: string;
  invoice_id: string;
  vendor_id: string;
  invoice_amount: number;
  timestamp: string;
  provisional_decision: DecisionType;
  final_decision: DecisionType;
  risk_probability: number;
  decision_confidence: number;
  evidence_completeness: number;
  contradiction_count: number;
  policy_fail_count: number;
  outcome_status: string;
  inference_latency_ms: number;
  workspace_type?: string;
  record_hash: string;
}

export interface GraphNodeData {
  id: string;
  node_type: string;
  label: string;
  status_style: "green" | "red" | "amber" | "blue" | "neutral";
  data: Record<string, unknown>;
  position: { x: number; y: number };
}

export interface GraphEdgeData {
  id: string;
  source: string;
  target: string;
  relationship: string;
  label: string;
  style_variant: string;
}

export interface EvidenceGraphData {
  decision_id: string;
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  stats: Record<string, number>;
}

export interface PolicyRule {
  policy_id: string;
  policy_name: string;
  version: string;
  effective_date: string;
  active: boolean;
  condition: Record<string, unknown>;
  required_evidence: string[];
  severity: string;
  recommended_action: string;
  is_hard_block: boolean;
  explanation: string;
}

export interface MetricsOverview {
  total_decisions: number;
  unique_cases_count?: number;
  approved_count: number;
  rejected_count: number;
  manual_review_count: number;
  manual_review_rate: number;
  avg_confidence: number;
  avg_risk_probability: number;
  total_contradictions_detected: number;
  total_policy_violations: number;
  verified_outcomes_count: number;
  outcome_verification_rate: number;
  decision_accuracy_on_verified?: number | null;
  audit_integrity_valid: boolean;
  recent_decisions: DecisionSummary[];
  decision_distribution: { name: string; value: number }[];
  risk_distribution: { bucket: string; count: number }[];
  confidence_distribution: { bucket: string; count: number }[];
}

export interface IntegrityVerifyResponse {
  total_records: number;
  verified_records: number;
  provenance_verified_count?: number;
  provenance_corrupted_count?: number;
  corrupted_records: Record<string, unknown>[];
  chain_valid: boolean;
  hash_schema_versions?: string[];
  verification_timestamp: string;
  note: string;
}

export interface RecalibrateResponse {
  status: string;
  previous_version: string;
  new_version: string;
  promoted: boolean;
  feedback_samples_used: number;
  validation_samples_evaluated: number;
  before_brier_score: number;
  after_brier_score: number;
  before_ece: number;
  after_ece: number;
  before_fa_per_invalid?: number;
  after_fa_per_invalid?: number;
  before_expected_cost?: number;
  after_expected_cost?: number;
  after_coverage?: number;
  safety_gates?: Record<string, boolean>;
  notes: string;
}

export interface DocumentUploadResponse {
  document_id: string;
  filename: string;
  document_role: string;
  file_type: string;
  size_bytes: number;
  sha256: string;
  extracted_fields: Record<string, unknown>;
  injection_warnings: string[];
  format_warnings?: string[];
  parsed_case_bundle?: CaseBundle | null;
}

export interface DocumentBundleUploadResponse {
  bundle_id: string;
  documents: DocumentUploadResponse[];
  parsed_case_bundle: CaseBundle;
  conflicts: Record<string, unknown>[];
}
