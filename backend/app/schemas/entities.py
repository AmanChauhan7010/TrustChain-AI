"""Domain entity schemas for invoices, vendors, POs, deliveries, and cases."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class VendorRecord(BaseModel):
    vendor_id: str
    vendor_name: Optional[str] = None
    registration_status: Optional[str] = None
    vendor_age_days: Optional[int] = None
    historical_transaction_count: Optional[int] = None
    historical_dispute_rate: Optional[float] = None
    historical_invalid_invoice_rate: Optional[float] = None
    average_invoice_amount: Optional[float] = None
    verified_bank_account: Optional[bool] = None
    registered_bank_account: Optional[str] = None
    vendor_risk_indicators: list[str] = Field(default_factory=list)
    is_independently_verified: bool = False
    verified_fields: dict[str, bool] = Field(default_factory=dict)
    authoritative_values: dict[str, Any] = Field(default_factory=dict)
    source_document_id: Optional[str] = None
    source_document_sha256: Optional[str] = None


class InvoiceRecord(BaseModel):
    invoice_id: str
    vendor_id: str
    purchase_order_id: Optional[str] = None
    invoice_amount: float
    invoice_date: str
    currency: Optional[str] = None
    item_count: Optional[int] = None
    tax_amount: Optional[float] = None
    subtotal_amount: Optional[float] = None
    freight_amount: Optional[float] = None
    line_items: list[dict[str, Any]] = Field(default_factory=list)
    payment_terms: Optional[str] = None
    bank_account_identifier: Optional[str] = None
    is_duplicate_invoice: bool = False
    bank_account_changed: bool = False
    bank_change_approved: bool = False
    invoice_text: Optional[str] = None
    source_document_id: Optional[str] = None
    source_document_sha256: Optional[str] = None


class PurchaseOrderRecord(BaseModel):
    purchase_order_id: str
    approved_amount: Optional[float] = None
    ordered_quantity: Optional[int] = None
    authorized_vendor_id: Optional[str] = None
    approval_timestamp: Optional[str] = None
    purchase_order_status: Optional[str] = None
    currency: Optional[str] = None
    line_items: list[dict[str, Any]] = Field(default_factory=list)
    po_text: Optional[str] = None
    is_independently_verified: bool = False
    verified_fields: dict[str, bool] = Field(default_factory=dict)
    authoritative_values: dict[str, Any] = Field(default_factory=dict)
    source_document_id: Optional[str] = None
    source_document_sha256: Optional[str] = None


class DeliveryReceiptRecord(BaseModel):
    delivery_id: str
    purchase_order_id: Optional[str] = None
    delivered_quantity: Optional[int] = None
    delivery_status: Optional[str] = None
    delivery_date: Optional[str] = None
    damage_status: Optional[str] = None
    delivery_notes: Optional[str] = None
    inspection_notes: Optional[str] = None
    line_items: list[dict[str, Any]] = Field(default_factory=list)
    is_independently_verified: bool = False
    verified_fields: dict[str, bool] = Field(default_factory=dict)
    authoritative_values: dict[str, Any] = Field(default_factory=dict)
    source_document_id: Optional[str] = None
    source_document_sha256: Optional[str] = None


class ManagerApprovalRecord(BaseModel):
    approval_id: Optional[str] = None
    invoice_id: str
    manager_approval_present: Optional[bool] = None
    executive_approval_present: Optional[bool] = None
    approver_role: Optional[str] = None
    approval_timestamp: Optional[str] = None
    approval_notes: Optional[str] = None
    is_independently_verified: bool = False
    verified_fields: dict[str, bool] = Field(default_factory=dict)
    authoritative_values: dict[str, Any] = Field(default_factory=dict)
    source_document_id: Optional[str] = None
    source_document_sha256: Optional[str] = None


class HistoricalPaymentRecord(BaseModel):
    payment_id: str
    vendor_id: str
    invoice_id: str
    payment_amount: float
    payment_date: str
    payment_status: str = "SETTLED"


class AuditOutcomeRecord(BaseModel):
    decision_id: Optional[str] = None
    case_id: Optional[str] = None
    actual_invoice_validity: bool
    actual_fraud_indicator: bool = False
    verified_policy_compliance: bool = True
    auditor_findings: str = ""
    actual_outcome_timestamp: Optional[str] = None
    confirmed_error_category: Optional[str] = None


class CaseBundle(BaseModel):
    case_id: str
    title: str
    scenario_tag: str = "standard"
    description: str = ""
    is_synthetic: bool = True
    data_origin: str = "synthetic_sandbox"  # "real_bpi2019" | "synthetic_sandbox" | "user_uploaded"
    workspace_type: str = "demo"  # "demo" | "live" | "external"
    invoice: InvoiceRecord
    vendor: Optional[VendorRecord] = None
    purchase_order: Optional[PurchaseOrderRecord] = None
    delivery_receipt: Optional[DeliveryReceiptRecord] = None
    manager_approval: Optional[ManagerApprovalRecord] = None
    historical_payments_count: int = 0
    process_context: dict[str, Any] = Field(default_factory=dict)
    unstructured_documents: list[dict[str, Any]] = Field(default_factory=list)
    document_conflicts: list[dict[str, Any]] = Field(default_factory=list)
    expected_decision: Optional[str] = None
    ground_truth_outcome: Optional[AuditOutcomeRecord] = None
    simulated_override_fields: list[str] = Field(default_factory=list)


class CaseSummary(BaseModel):
    case_id: str
    title: str
    scenario_tag: str
    data_origin: str = "synthetic_sandbox"
    workspace_type: str = "demo"
    invoice_id: str
    vendor_id: str
    invoice_amount: float
    currency: str
    expected_decision: Optional[str] = None
    item_category: Optional[str] = None
    spend_area: Optional[str] = None
    description: str = ""


class SensitivityOverride(BaseModel):
    """Parameters modifiable in interactive what-if sensitivity analysis."""
    invoice_amount: Optional[float] = None
    po_approved_amount: Optional[float] = None
    delivered_quantity: Optional[int] = None
    ordered_quantity: Optional[int] = None
    manager_approval_present: Optional[bool] = None
    executive_approval_present: Optional[bool] = None
    vendor_verified_bank_account: Optional[bool] = None
    vendor_registration_status: Optional[str] = None
    is_duplicate_invoice: Optional[bool] = None
    bank_account_changed: Optional[bool] = None
    bank_change_approved: Optional[bool] = None
    delivery_notes: Optional[str] = None
    inspection_notes: Optional[str] = None


class EvaluateDecisionRequest(BaseModel):
    case_id: Optional[str] = None
    case_bundle: Optional[CaseBundle] = None
    overrides: Optional[SensitivityOverride] = None
    use_llm_extraction: bool = False
    persist: Optional[bool] = None
    inject_fault_mode: Optional[str] = None
    workspace_type: Optional[str] = None


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    document_role: str = "invoice"
    file_type: str
    size_bytes: int
    sha256: str
    extracted_fields: dict[str, Any]
    injection_warnings: list[str] = Field(default_factory=list)
    format_warnings: list[str] = Field(default_factory=list)
    parsed_case_bundle: Optional[CaseBundle] = None
