"""Data and Document Ingestion Engine with multi-document bundle support, safe file handling, and zero evidence fabrication."""

from __future__ import annotations

import csv
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.core.security import (
    canonical_sha256,
    resolve_within_directory,
    sanitize_untrusted_text,
)
from backend.app.schemas import (
    CaseBundle,
    DeliveryReceiptRecord,
    DocumentUploadResponse,
    InvoiceRecord,
    ManagerApprovalRecord,
    PurchaseOrderRecord,
    VendorRecord,
)

logger = get_logger(__name__)


class DocumentIngestionEngine:
    """Safely ingests uploaded PDF, TXT, JSON, and CSV procurement documents without fabricating missing evidence."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def ingest_bytes(
        self,
        filename: str,
        content: bytes,
        document_role: str = "invoice",
        build_case: bool = True,
    ) -> DocumentUploadResponse:
        if not filename:
            raise ValueError("Filename is required.")
        ext = Path(filename).suffix.lower()
        if ext not in self.settings.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Allowed: {', '.join(self.settings.ALLOWED_EXTENSIONS)}"
            )
        if len(content) == 0:
            raise ValueError("Uploaded file is empty.")
        if len(content) > self.settings.max_upload_bytes:
            raise ValueError(
                f"File exceeds maximum allowed size of {self.settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        doc_id = f"DOC-{uuid.uuid4().hex[:10].upper()}"
        safe_target = resolve_within_directory(self.settings.UPLOAD_DIR, f"{doc_id}_{filename}")
        safe_target.write_bytes(content)

        # Canonical SHA-256 over raw file bytes
        import hashlib
        file_hash = hashlib.sha256(content).hexdigest()
        extracted_fields: dict[str, Any] = {}
        injection_warnings: list[str] = []
        format_warnings: list[str] = []
        parsed_bundle: CaseBundle | None = None

        if ext == ".pdf":
            raw_text, is_scanned_or_empty = self._read_pdf_text(content)
            sanitized, warnings = sanitize_untrusted_text(raw_text)
            injection_warnings.extend(warnings)
            if is_scanned_or_empty:
                format_warnings.append(
                    "Uploaded PDF has no extractable text (likely scanned or image-only); automated OCR is not enabled and case will route to MANUAL_REVIEW."
                )
                extracted_fields = {
                    "unsupported_format": "SCANNED_IMAGE_ONLY_PDF_NO_OCR",
                    "ocr_required": True,
                    "raw_text": sanitized,
                }
            else:
                extracted_fields = self._parse_key_value_text(sanitized)
                extracted_fields["raw_text"] = sanitized
        elif ext == ".txt":
            raw_text = content.decode("utf-8", errors="replace")
            sanitized, warnings = sanitize_untrusted_text(raw_text)
            injection_warnings.extend(warnings)
            extracted_fields = self._parse_key_value_text(sanitized)
            extracted_fields["raw_text"] = sanitized
        elif ext == ".json":
            raw_text = content.decode("utf-8", errors="replace")
            sanitized, warnings = sanitize_untrusted_text(raw_text)
            injection_warnings.extend(warnings)
            try:
                parsed_json = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON document: {exc.msg}") from exc
            if isinstance(parsed_json, dict):
                extracted_fields = parsed_json
                if "invoice" in parsed_json and "case_id" in parsed_json:
                    try:
                        raw_bundle = CaseBundle(**parsed_json)
                        from backend.app.services.verification.erp_registry import TrustedERPLedger

                        sanitized_bundle, _ = TrustedERPLedger().sanitize_and_authenticate_client_bundle(raw_bundle)
                        sanitized_bundle.scenario_tag = "uploaded_json_document"
                        parsed_bundle = sanitized_bundle
                    except Exception as exc:
                        logger.warning(f"JSON upload did not match full CaseBundle schema: {exc}")
            else:
                extracted_fields = {"records": parsed_json}
        elif ext == ".csv":
            raw_text = content.decode("utf-8", errors="replace")
            sanitized, warnings = sanitize_untrusted_text(raw_text)
            injection_warnings.extend(warnings)
            try:
                reader = csv.DictReader(io.StringIO(raw_text))
                rows = list(reader)
            except Exception as exc:
                raise ValueError(f"Malformed CSV document: {exc}") from exc
            extracted_fields = rows[0] if rows else {}
            extracted_fields["row_count"] = len(rows)

        if injection_warnings:
            logger.warning(f"Prompt-injection patterns flagged in {doc_id}: {injection_warnings}")

        if build_case and parsed_bundle is None and extracted_fields:
            parsed_bundle = self.build_case_from_documents(
                [
                    {
                        "document_id": doc_id,
                        "filename": safe_target.name,
                        "document_role": document_role,
                        "sha256": file_hash,
                        "fields": extracted_fields,
                    }
                ]
            )

        return DocumentUploadResponse(
            document_id=doc_id,
            filename=safe_target.name,
            document_role=document_role,
            file_type=ext.lstrip("."),
            size_bytes=len(content),
            sha256=file_hash,
            extracted_fields=extracted_fields,
            injection_warnings=injection_warnings,
            format_warnings=format_warnings,
            parsed_case_bundle=parsed_bundle,
        )

    def ingest_bundle(
        self, files_with_roles: list[tuple[str, bytes, str]]
    ) -> tuple[list[DocumentUploadResponse], CaseBundle]:
        """Ingest multiple categorized enterprise documents into one conflict-preserving CaseBundle."""
        if not files_with_roles:
            raise ValueError("At least one document must be uploaded.")
        responses: list[DocumentUploadResponse] = []
        docs_meta: list[dict[str, Any]] = []
        for fname, content, role in files_with_roles:
            resp = self.ingest_bytes(fname, content, document_role=role, build_case=False)
            responses.append(resp)
            docs_meta.append(
                {
                    "document_id": resp.document_id,
                    "filename": resp.filename,
                    "document_role": role,
                    "sha256": resp.sha256,
                    "fields": resp.extracted_fields,
                }
            )
        bundle = self.build_case_from_documents(docs_meta)
        return responses, bundle

    @staticmethod
    def _read_pdf_text(content: bytes) -> tuple[str, bool]:
        try:
            reader = PdfReader(io.BytesIO(content))
            if len(reader.pages) == 0:
                return "", True
            pages_text = []
            stripped_chars = 0
            for idx, page in enumerate(reader.pages[:20]):
                text = page.extract_text() or ""
                stripped_chars += len(re.sub(r"\s+", "", text))
                pages_text.append(f"[Page {idx + 1}]\n{text}")
            return "\n".join(pages_text), (stripped_chars < 20)
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable PDF document: {exc}") from exc

    @staticmethod
    def _parse_key_value_text(text: str) -> dict[str, Any]:
        """Deterministic rule-based parser for procurement document fields."""
        fields: dict[str, Any] = {}
        patterns = {
            "invoice_id": r"Invoice\s*ID\s*:\s*([A-Za-z0-9_-]+)",
            "vendor_id": r"Vendor\s*ID\s*:\s*([A-Za-z0-9_-]+)",
            "vendor_name": r"Vendor\s*Name\s*:\s*(.+)",
            "authorized_vendor_id": r"Authorized\s*Vendor\s*ID\s*:\s*([A-Za-z0-9_-]+)",
            "purchase_order_id": r"Purchase\s*Order\s*ID\s*:\s*([A-Za-z0-9_-]+)",
            "delivery_id": r"Delivery\s*ID\s*:\s*([A-Za-z0-9_-]+)",
            "approval_id": r"Approval\s*ID\s*:\s*([A-Za-z0-9_-]+)",
            "invoice_amount": r"Invoice\s*Amount\s*:\s*(?:INR|USD|\$)?\s*([0-9,]+(?:\.[0-9]+)?)",
            "po_approved_amount": r"(?:PO\s*)?Approved\s*Amount\s*:\s*(?:INR|USD|\$)?\s*([0-9,]+(?:\.[0-9]+)?)",
            "subtotal_amount": r"Subtotal\s*(?:Amount)?\s*:\s*(?:INR|USD|\$)?\s*([0-9,]+(?:\.[0-9]+)?)",
            "freight_amount": r"Freight\s*(?:Amount)?\s*:\s*(?:INR|USD|\$)?\s*([0-9,]+(?:\.[0-9]+)?)",
            "tax_amount": r"Tax\s*Amount\s*:\s*(?:INR|USD|\$)?\s*([0-9,]+(?:\.[0-9]+)?)",
            "currency": r"Currency\s*:\s*([A-Za-z]{3})",
            "invoice_date": r"Invoice\s*Date\s*:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})",
            "delivery_date": r"Delivery\s*Date\s*:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})",
            "po_approval_timestamp": r"(?:PO\s*)?Approval\s*(?:Timestamp|Date)\s*:\s*([0-9T:\-Z]+)",
            "purchase_order_status": r"(?:Purchase\s*Order|PO)\s*Status\s*:\s*([A-Za-z_]+)",
            "vendor_registration_status": r"Vendor\s*(?:Registration\s*)?Status\s*:\s*([A-Za-z_]+)",
            "vendor_age_days": r"Vendor\s*Age\s*Days\s*:\s*([0-9]+)",
            "historical_transaction_count": r"Historical\s*Transactions\s*:\s*([0-9]+)",
            "historical_dispute_rate": r"Historical\s*Dispute\s*Rate\s*:\s*([0-9]+(?:\.[0-9]+)?)",
            "historical_invalid_invoice_rate": r"Historical\s*Invalid\s*Rate\s*:\s*([0-9]+(?:\.[0-9]+)?)",
            "average_invoice_amount": r"Average\s*Invoice\s*Amount\s*:\s*(?:INR|USD|\$)?\s*([0-9,]+(?:\.[0-9]+)?)",
            "item_count": r"Item\s*Count\s*:\s*([0-9]+)",
            "ordered_quantity": r"Ordered\s*Quantity\s*:\s*([0-9]+)",
            "delivered_quantity": r"Delivered\s*Quantity\s*:\s*([0-9]+)",
            "bank_account_identifier": r"Bank\s*Account\s*:\s*([A-Za-z0-9_-]+)",
            "registered_bank_account": r"Registered\s*Bank\s*Account\s*:\s*([A-Za-z0-9_-]+)",
            "verified_bank_account": r"Verified\s*Bank\s*Account\s*:\s*(True|False|true|false|Yes|No)",
            "manager_approval_present": r"Manager\s*Approval\s*Present\s*:\s*(True|False|true|false|Yes|No)",
            "executive_approval_present": r"Executive\s*Approval\s*Present\s*:\s*(True|False|true|false|Yes|No)",
            "is_duplicate_invoice": r"Duplicate\s*Invoice\s*:\s*(True|False|true|false|Yes|No)",
            "delivery_status": r"Delivery\s*Status\s*:\s*([A-Za-z_]+)",
            "damage_status": r"Damage\s*Status\s*:\s*([A-Za-z_]+)",
            "delivery_notes": r"Delivery\s*Notes\s*:\s*(.+)",
            "inspection_notes": r"Inspection\s*Notes\s*:\s*(.+)",
            "approver_role": r"Approver\s*Role\s*:\s*(.+)",
        }
        float_keys = {
            "invoice_amount",
            "po_approved_amount",
            "tax_amount",
            "subtotal_amount",
            "freight_amount",
            "historical_dispute_rate",
            "historical_invalid_invoice_rate",
            "average_invoice_amount",
        }
        int_keys = {"item_count", "ordered_quantity", "delivered_quantity", "vendor_age_days", "historical_transaction_count"}
        bool_keys = {
            "manager_approval_present",
            "executive_approval_present",
            "verified_bank_account",
            "is_duplicate_invoice",
        }
        for key, pat in patterns.items():
            match = re.search(pat, text, re.IGNORECASE)
            if match:
                val = match.group(1).strip()
                if key in float_keys:
                    fields[key] = float(val.replace(",", ""))
                elif key in int_keys:
                    fields[key] = int(val)
                elif key in bool_keys:
                    fields[key] = val.lower() in {"true", "yes"}
                else:
                    fields[key] = val
        return fields

    @staticmethod
    def build_case_from_documents(docs: list[dict[str, Any]]) -> CaseBundle:
        """Assemble a CaseBundle strictly from actually uploaded documents without inventing missing evidence."""
        by_role: dict[str, list[dict[str, Any]]] = {}
        for d in docs:
            role = str(d.get("document_role") or "invoice").lower()
            by_role.setdefault(role, []).append(d)

        inv_doc = (by_role.get("invoice") or docs)[0]
        inv_f = inv_doc.get("fields") or {}
        inv_id = str(inv_f.get("invoice_id") or f"INV-{inv_doc['document_id']}")
        inv_vid = str(inv_f.get("vendor_id") or "UNKNOWN")
        inv_po_id = str(inv_f["purchase_order_id"]) if inv_f.get("purchase_order_id") else None
        inv_amt = float(inv_f.get("invoice_amount") or 0.0)
        inv_date = str(inv_f.get("invoice_date") or "")
        item_cnt = int(inv_f["item_count"]) if inv_f.get("item_count") is not None else None
        inv_currency = str(inv_f["currency"]) if inv_f.get("currency") else None

        # Populate PurchaseOrderRecord strictly from uploaded fields without fabricated status defaults
        # Independent verification is NEVER granted solely by file upload role!
        po_rec: PurchaseOrderRecord | None = None
        po_docs = by_role.get("purchase_order") or []
        if po_docs:
            pd0 = po_docs[0]
            pf = pd0.get("fields") or {}
            po_id_val = str(pf.get("purchase_order_id") or inv_po_id or f"PO-{pd0['document_id']}")
            po_rec = PurchaseOrderRecord(
                purchase_order_id=po_id_val,
                approved_amount=float(pf["po_approved_amount"]) if pf.get("po_approved_amount") is not None else None,
                ordered_quantity=int(pf["ordered_quantity"]) if pf.get("ordered_quantity") is not None else None,
                authorized_vendor_id=str(pf["authorized_vendor_id"]) if pf.get("authorized_vendor_id") else (str(pf["vendor_id"]) if pf.get("vendor_id") else None),
                approval_timestamp=str(pf["po_approval_timestamp"]) if pf.get("po_approval_timestamp") else None,
                purchase_order_status=str(pf["purchase_order_status"]) if pf.get("purchase_order_status") else None,
                currency=str(pf["currency"]) if pf.get("currency") else None,
                po_text=str(pf.get("raw_text") or "")[:1000] or None,
                is_independently_verified=False,
                source_document_id=pd0["document_id"],
                source_document_sha256=pd0["sha256"],
            )

        # Populate VendorRecord strictly from uploaded fields without defaulting verification
        vendor_rec: VendorRecord | None = None
        v_docs = by_role.get("vendor_record") or []
        if v_docs:
            vd0 = v_docs[0]
            vf = vd0.get("fields") or {}
            vid_val = str(vf.get("vendor_id") or inv_vid)
            vendor_rec = VendorRecord(
                vendor_id=vid_val,
                vendor_name=str(vf["vendor_name"]) if vf.get("vendor_name") else None,
                registration_status=str(vf["vendor_registration_status"]) if vf.get("vendor_registration_status") else None,
                vendor_age_days=int(vf["vendor_age_days"]) if vf.get("vendor_age_days") is not None else None,
                historical_transaction_count=int(vf["historical_transaction_count"]) if vf.get("historical_transaction_count") is not None else None,
                historical_dispute_rate=float(vf["historical_dispute_rate"]) if vf.get("historical_dispute_rate") is not None else None,
                historical_invalid_invoice_rate=float(vf["historical_invalid_invoice_rate"]) if vf.get("historical_invalid_invoice_rate") is not None else None,
                average_invoice_amount=float(vf["average_invoice_amount"]) if vf.get("average_invoice_amount") is not None else None,
                verified_bank_account=bool(vf["verified_bank_account"]) if vf.get("verified_bank_account") is not None else None,
                registered_bank_account=str(vf["registered_bank_account"]) if vf.get("registered_bank_account") else None,
                is_independently_verified=False,
                source_document_id=vd0["document_id"],
                source_document_sha256=vd0["sha256"],
            )

        # Delivery Receipt & Inspection Report without fabricating DELIVERED or NONE
        dlv_docs = by_role.get("delivery_receipt") or []
        insp_docs = by_role.get("inspection_report") or []
        dlv_rec: DeliveryReceiptRecord | None = None
        if dlv_docs or insp_docs:
            dd0 = (dlv_docs or insp_docs)[0]
            df = dd0.get("fields") or {}
            insp_f = (insp_docs[0].get("fields") or {}) if insp_docs else {}
            raw_dmg = insp_f.get("damage_status") if insp_f.get("damage_status") is not None else df.get("damage_status")
            dlv_rec = DeliveryReceiptRecord(
                delivery_id=str(df.get("delivery_id") or f"DLV-{dd0['document_id']}"),
                purchase_order_id=str(df["purchase_order_id"]) if df.get("purchase_order_id") else None,
                delivered_quantity=int(df["delivered_quantity"]) if df.get("delivered_quantity") is not None else None,
                delivery_status=str(df["delivery_status"]) if df.get("delivery_status") else None,
                delivery_date=str(df["delivery_date"]) if df.get("delivery_date") else None,
                damage_status=str(raw_dmg) if raw_dmg is not None else None,
                delivery_notes=str(df.get("delivery_notes") or df.get("raw_text") or "")[:600] or None,
                inspection_notes=str(insp_f.get("inspection_notes") or insp_f.get("raw_text") or df.get("inspection_notes") or "")[:600] or None,
                is_independently_verified=False,
                source_document_id=dd0["document_id"],
                source_document_sha256=dd0["sha256"],
            )
        elif inv_f.get("delivered_quantity") is not None or inv_f.get("delivery_notes") or inv_f.get("inspection_notes"):
            dlv_rec = DeliveryReceiptRecord(
                delivery_id=f"SELF-ASSERTED-DLV-{inv_doc['document_id']}",
                purchase_order_id=inv_po_id,
                delivered_quantity=int(inv_f["delivered_quantity"]) if inv_f.get("delivered_quantity") is not None else None,
                delivery_status=None,
                delivery_date=None,
                damage_status=str(inv_f["damage_status"]) if inv_f.get("damage_status") else None,
                delivery_notes=str(inv_f["delivery_notes"]) if inv_f.get("delivery_notes") else None,
                inspection_notes=str(inv_f["inspection_notes"]) if inv_f.get("inspection_notes") else None,
                is_independently_verified=False,
                source_document_id=inv_doc["document_id"],
                source_document_sha256=inv_doc["sha256"],
            )

        # Manager Approval: NEVER default manager_approval_present to True!
        apr_rec: ManagerApprovalRecord | None = None
        apr_docs = by_role.get("approval") or []
        if apr_docs:
            ad0 = apr_docs[0]
            af = ad0.get("fields") or {}
            apr_rec = ManagerApprovalRecord(
                approval_id=str(af.get("approval_id") or f"APR-{ad0['document_id']}"),
                invoice_id=str(af.get("invoice_id") or ""),
                manager_approval_present=bool(af["manager_approval_present"]) if af.get("manager_approval_present") is not None else None,
                executive_approval_present=bool(af["executive_approval_present"]) if af.get("executive_approval_present") is not None else None,
                approver_role=str(af["approver_role"]) if af.get("approver_role") else None,
                approval_timestamp=str(af["approval_timestamp"]) if af.get("approval_timestamp") else None,
                is_independently_verified=False,
                source_document_id=ad0["document_id"],
                source_document_sha256=ad0["sha256"],
            )

        unstructured = [
            {
                "document_id": d["document_id"],
                "document_role": d["document_role"],
                "source_name": d["filename"],
                "sha256": d["sha256"],
                "text": str((d.get("fields") or {}).get("raw_text") or ""),
            }
            for d in docs
            if (d.get("fields") or {}).get("raw_text")
        ]

        has_scanned_no_ocr = any(
            (d.get("fields") or {}).get("unsupported_format") == "SCANNED_IMAGE_ONLY_PDF_NO_OCR"
            for d in docs
        )
        raw_bundle = CaseBundle(
            case_id=f"UPLOAD-{inv_doc['document_id']}",
            title=f"Uploaded Case: {inv_id} ({len(docs)} doc{'s' if len(docs) > 1 else ''})",
            scenario_tag=(
                "scanned_pdf_no_ocr"
                if has_scanned_no_ocr
                else ("uploaded_document_bundle" if len(docs) > 1 else "uploaded_document")
            ),
            description=f"Constructed strictly from {len(docs)} uploaded document(s) without fabricated defaults.",
            is_synthetic=False,
            workspace_type="live",
            invoice=InvoiceRecord(
                invoice_id=inv_id,
                vendor_id=inv_vid,
                purchase_order_id=inv_po_id,
                invoice_amount=inv_amt,
                invoice_date=inv_date,
                currency=inv_currency,
                item_count=item_cnt,
                tax_amount=float(inv_f["tax_amount"]) if inv_f.get("tax_amount") is not None else None,
                subtotal_amount=float(inv_f["subtotal_amount"]) if inv_f.get("subtotal_amount") is not None else None,
                freight_amount=float(inv_f["freight_amount"]) if inv_f.get("freight_amount") is not None else None,
                bank_account_identifier=str(inv_f["bank_account_identifier"]) if inv_f.get("bank_account_identifier") else None,
                is_duplicate_invoice=bool(inv_f.get("is_duplicate_invoice", False)),
                invoice_text=str(inv_f.get("raw_text") or "")[:1500] or None,
                source_document_id=inv_doc["document_id"],
                source_document_sha256=inv_doc["sha256"],
            ),
            vendor=vendor_rec,
            purchase_order=po_rec,
            delivery_receipt=dlv_rec,
            manager_approval=apr_rec,
            unstructured_documents=unstructured,
            document_conflicts=[],
        )
        # Validate relationships and authenticate strictly against server-side ERP ledger
        from backend.app.services.verification.erp_registry import TrustedERPLedger

        verified_bundle, _ = TrustedERPLedger().sanitize_and_authenticate_client_bundle(raw_bundle)
        return verified_bundle
