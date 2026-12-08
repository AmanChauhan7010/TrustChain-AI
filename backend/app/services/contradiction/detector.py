"""Hybrid Contradiction Detection Engine.

Layer 1: Deterministic structural & cross-document validation.
Layer 2: Semantic Natural Language Inference (DeBERTa NLI) with entity/field/period
alignment checks, lazy cached model loading, batched inference, and offline fallback.
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import re
import threading
from datetime import datetime
from functools import lru_cache
from typing import Any, Optional

from backend.app.core.config import get_settings
from backend.app.core.logging import get_logger
from backend.app.schemas import (
    CaseBundle,
    ConflictSeverity,
    ContradictionFinding,
    EvidenceObject,
    ResolutionStatus,
)

logger = get_logger(__name__)

_MODEL_LOCK = threading.Lock()
_NLI_PIPELINE: dict[str, Any] = {"tokenizer": None, "model": None, "loaded": False, "error": None}


def reset_nli_cache() -> None:
    """Clear the cached NLI model state (used by tests to isolate configuration changes)."""
    with _MODEL_LOCK:
        _NLI_PIPELINE["tokenizer"] = None
        _NLI_PIPELINE["model"] = None
        _NLI_PIPELINE["loaded"] = False
        _NLI_PIPELINE["error"] = None


def _load_nli_model() -> tuple[Any, Any, Optional[str]]:
    """Lazy-load and cache the lightweight DeBERTa NLI model on CPU/MPS."""
    if _NLI_PIPELINE["loaded"]:
        return _NLI_PIPELINE["tokenizer"], _NLI_PIPELINE["model"], _NLI_PIPELINE["error"]
    with _MODEL_LOCK:
        if _NLI_PIPELINE["loaded"]:
            return _NLI_PIPELINE["tokenizer"], _NLI_PIPELINE["model"], _NLI_PIPELINE["error"]
        settings = get_settings()
        if not settings.ENABLE_NLI_MODEL:
            _NLI_PIPELINE["loaded"] = True
            _NLI_PIPELINE["error"] = "NLI model disabled by configuration."
            return None, None, _NLI_PIPELINE["error"]
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            torch.set_num_threads(1)
            try:
                tok = AutoTokenizer.from_pretrained(
                    settings.NLI_MODEL_NAME,
                    revision=settings.NLI_MODEL_REVISION,
                    local_files_only=True,
                )
                mod = AutoModelForSequenceClassification.from_pretrained(
                    settings.NLI_MODEL_NAME,
                    revision=settings.NLI_MODEL_REVISION,
                    local_files_only=True,
                )
            except Exception:
                tok = AutoTokenizer.from_pretrained(settings.NLI_MODEL_NAME, revision=settings.NLI_MODEL_REVISION)
                mod = AutoModelForSequenceClassification.from_pretrained(settings.NLI_MODEL_NAME, revision=settings.NLI_MODEL_REVISION)
            mod.eval()
            _NLI_PIPELINE["tokenizer"] = tok
            _NLI_PIPELINE["model"] = mod
            _NLI_PIPELINE["loaded"] = True
            _NLI_PIPELINE["error"] = None
            logger.info(f"Loaded NLI model: {settings.NLI_MODEL_NAME} (labels={mod.config.id2label})")
        except Exception as exc:
            _NLI_PIPELINE["loaded"] = True
            _NLI_PIPELINE["error"] = str(exc)
            logger.warning(f"Failed to load NLI model ({exc}); semantic fallback will be used.")
        return _NLI_PIPELINE["tokenizer"], _NLI_PIPELINE["model"], _NLI_PIPELINE["error"]


class ContradictionDetectionEngine:
    """Detects deterministic and semantic contradictions across case evidence."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def detect(
        self,
        case: CaseBundle,
        evidence_objects: list[EvidenceObject],
        use_nli: bool = True,
    ) -> tuple[list[ContradictionFinding], dict[str, Any]]:
        """Run Layer 1 (deterministic) and Layer 2 (semantic NLI) contradiction checks."""
        findings: list[ContradictionFinding] = []
        by_field: dict[str, EvidenceObject] = {e.field_name: e for e in evidence_objects}
        conflict_idx = 1

        def next_id() -> str:
            nonlocal conflict_idx
            cid = f"CONF-{case.case_id}-{conflict_idx:03d}"
            conflict_idx += 1
            return cid

        inv = case.invoice
        po = case.purchase_order
        dlv = case.delivery_receipt

        # --- LAYER 1: DETERMINISTIC VALIDATION ---
        # 0. Multi-document ingestion conflicts preserved from document_ingestor
        inv_anchor_ev = by_field.get("invoice_amount") or by_field.get("invoice_vendor_id")
        for conflict in case.document_conflicts:
            field = str(conflict.get("field_name") or conflict.get("field") or "document_conflict")
            ev_ref = by_field.get(field) or inv_anchor_ev
            ev_id = ev_ref.evidence_id if ev_ref else f"EV-{case.case_id}-001"
            expl = conflict.get("explanation") or (
                f"Conflicting claims across uploaded documents for '{field}': "
                f"doc {conflict.get('doc_a_id')}='{conflict.get('doc_a_val')}' vs "
                f"doc {conflict.get('doc_b_id')}='{conflict.get('doc_b_val')}'."
            )
            findings.append(
                ContradictionFinding(
                    conflict_id=next_id(),
                    evidence_a_id=ev_id,
                    evidence_b_id=ev_id,
                    conflict_type="DETERMINISTIC",
                    detection_layer="Layer1_MultiDocumentConflict",
                    severity=ConflictSeverity.HIGH,
                    model_confidence=1.0,
                    explanation=str(expl),
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    entity_id=inv.invoice_id,
                    field_name=field,
                )
            )

        # 1. Invoice vs PO amount mismatch (>5% tolerance)
        if po is not None and po.approved_amount is not None and po.approved_amount > 0 and "po_approved_amount" in by_field:
            rel_diff = abs(inv.invoice_amount - po.approved_amount) / po.approved_amount
            if rel_diff > 0.05:
                sev = ConflictSeverity.CRITICAL if rel_diff > 0.25 else ConflictSeverity.HIGH
                findings.append(
                    ContradictionFinding(
                        conflict_id=next_id(),
                        evidence_a_id=by_field["invoice_amount"].evidence_id,
                        evidence_b_id=by_field["po_approved_amount"].evidence_id,
                        conflict_type="DETERMINISTIC",
                        detection_layer="Layer1_Deterministic",
                        severity=sev,
                        model_confidence=1.0,
                        explanation=(
                            f"Invoice amount ({inv.currency or 'UNSPECIFIED'} {inv.invoice_amount:,.2f}) differs from PO "
                            f"approved amount ({inv.currency or 'UNSPECIFIED'} {po.approved_amount:,.2f}) by {rel_diff * 100:.2f}% (> 5% tolerance)."
                        ),
                        resolution_status=ResolutionStatus.UNRESOLVED,
                        entity_id=inv.invoice_id,
                        field_name="invoice_vs_po_amount",
                    )
                )

        # 2. Vendor ID mismatch between invoice and PO
        if (
            po is not None
            and po.authorized_vendor_id
            and inv.vendor_id.upper() != "UNKNOWN"
            and inv.vendor_id != po.authorized_vendor_id
            and "invoice_vendor_id" in by_field
            and "po_authorized_vendor_id" in by_field
        ):
            findings.append(
                ContradictionFinding(
                    conflict_id=next_id(),
                    evidence_a_id=by_field["invoice_vendor_id"].evidence_id,
                    evidence_b_id=by_field["po_authorized_vendor_id"].evidence_id,
                    conflict_type="DETERMINISTIC",
                    detection_layer="Layer1_Deterministic",
                    severity=ConflictSeverity.CRITICAL,
                    model_confidence=1.0,
                    explanation=(
                        f"Invoice vendor '{inv.vendor_id}' contradicts PO authorized vendor '{po.authorized_vendor_id}'."
                    ),
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    entity_id=inv.invoice_id,
                    field_name="vendor_identity",
                )
            )

        # 3. Duplicate invoice flag
        if inv.is_duplicate_invoice and "is_duplicate_invoice" in by_field:
            ev_id = by_field["is_duplicate_invoice"].evidence_id
            findings.append(
                ContradictionFinding(
                    conflict_id=next_id(),
                    evidence_a_id=ev_id,
                    evidence_b_id=ev_id,
                    conflict_type="DETERMINISTIC",
                    detection_layer="Layer1_Deterministic",
                    severity=ConflictSeverity.CRITICAL,
                    model_confidence=1.0,
                    explanation=f"Invoice {inv.invoice_id} conflicts with prior settled payment ledger (duplicate invoice).",
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    entity_id=inv.invoice_id,
                    field_name="duplicate_invoice",
                )
            )

        # 4. Delivery quantity vs PO ordered quantity mismatch
        if (
            po is not None
            and dlv is not None
            and po.ordered_quantity is not None
            and dlv.delivered_quantity is not None
            and po.ordered_quantity > 0
            and "delivered_quantity" in by_field
            and "ordered_quantity" in by_field
        ):
            qty_ratio = dlv.delivered_quantity / po.ordered_quantity
            if qty_ratio < 0.95 or dlv.delivered_quantity > po.ordered_quantity * 1.05:
                findings.append(
                    ContradictionFinding(
                        conflict_id=next_id(),
                        evidence_a_id=by_field["delivered_quantity"].evidence_id,
                        evidence_b_id=by_field["ordered_quantity"].evidence_id,
                        conflict_type="DETERMINISTIC",
                        detection_layer="Layer1_Deterministic",
                        severity=ConflictSeverity.HIGH,
                        model_confidence=1.0,
                        explanation=(
                            f"Delivered quantity ({dlv.delivered_quantity}) mismatches PO ordered quantity "
                            f"({po.ordered_quantity}; ratio {qty_ratio * 100:.1f}%)."
                        ),
                        resolution_status=ResolutionStatus.UNRESOLVED,
                        entity_id=dlv.delivery_id,
                        field_name="quantity_alignment",
                    )
                )

        # 5. Contradictory dates (Invoice date earlier than PO approval date)
        if po is not None and po.approval_timestamp and "invoice_date" in by_field and "po_approval_timestamp" in by_field:
            try:
                inv_dt = datetime.fromisoformat(inv.invoice_date[:10])
                po_dt = datetime.fromisoformat(po.approval_timestamp[:10])
                if inv_dt < po_dt:
                    findings.append(
                        ContradictionFinding(
                            conflict_id=next_id(),
                            evidence_a_id=by_field["invoice_date"].evidence_id,
                            evidence_b_id=by_field["po_approval_timestamp"].evidence_id,
                            conflict_type="DETERMINISTIC",
                            detection_layer="Layer1_Deterministic",
                            severity=ConflictSeverity.MEDIUM,
                            model_confidence=1.0,
                            explanation=(
                                f"Invoice date ({inv.invoice_date}) precedes PO approval date ({po.approval_timestamp[:10]})."
                            ),
                            resolution_status=ResolutionStatus.UNRESOLVED,
                            entity_id=inv.invoice_id,
                            field_name="chronology",
                        )
                    )
            except Exception:
                pass

        # 6. Unauthorized bank account change
        if case.vendor is not None and inv.bank_account_identifier:
            reg_acct = case.vendor.registered_bank_account
            if (inv.bank_account_changed or (reg_acct and inv.bank_account_identifier != reg_acct)) and not inv.bank_change_approved:
                ev_a = by_field.get("bank_account_identifier")
                ev_b = by_field.get("registered_bank_account")
                if ev_a and ev_b:
                    findings.append(
                        ContradictionFinding(
                            conflict_id=next_id(),
                            evidence_a_id=ev_a.evidence_id,
                            evidence_b_id=ev_b.evidence_id,
                            conflict_type="DETERMINISTIC",
                            detection_layer="Layer1_Deterministic",
                            severity=ConflictSeverity.CRITICAL,
                            model_confidence=1.0,
                            explanation=(
                                f"Invoice remittance account ({inv.bank_account_identifier}) differs from registered "
                                f"vendor account ({reg_acct}) without treasury approval."
                            ),
                            resolution_status=ResolutionStatus.UNRESOLVED,
                            entity_id=inv.invoice_id,
                            field_name="bank_account",
                        )
                    )

        # 7. Approval inconsistency (e.g., high-value > 50k marked approved=False while invoice claims approval)
        if (
            inv.invoice_text
            and "approved" in inv.invoice_text.lower()
            and case.manager_approval is not None
            and not case.manager_approval.manager_approval_present
            and "manager_approval_present" in by_field
        ):
            findings.append(
                ContradictionFinding(
                    conflict_id=next_id(),
                    evidence_a_id=by_field["manager_approval_present"].evidence_id,
                    evidence_b_id=by_field["invoice_amount"].evidence_id,
                    conflict_type="DETERMINISTIC",
                    detection_layer="Layer1_Deterministic",
                    severity=ConflictSeverity.HIGH,
                    model_confidence=0.95,
                    explanation="Invoice text references approval, but Manager Approval Ledger shows approval absent.",
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    entity_id=inv.invoice_id,
                    field_name="approval_consistency",
                )
            )

        # 8. Deterministic Line-Item & Procurement 3-Way Accounting Checks (A4)
        if inv.line_items or inv.subtotal_amount is not None or (po is not None and po.currency):
            from backend.app.services.procurement.three_way_verifier import ProcurementThreeWayVerifier

            twm_findings, _ = ProcurementThreeWayVerifier().verify(case, evidence_objects, next_id)
            findings.extend(twm_findings)

        # --- LAYER 2: SEMANTIC CONTRADICTION DETECTION (DeBERTa NLI) ---
        nli_mode = "disabled"
        if use_nli:
            text_pairs = self._collect_aligned_text_pairs(evidence_objects)
            if text_pairs:
                nli_results, nli_mode = self.classify_text_pairs(text_pairs)
                for (ev_a, ev_b), res in zip(text_pairs, nli_results):
                    label = res["label"]
                    c_prob = res["contradiction_prob"]
                    if label == "CONTRADICTION" and c_prob >= self.settings.NLI_CONTRADICTION_THRESHOLD:
                        findings.append(
                            ContradictionFinding(
                                conflict_id=next_id(),
                                evidence_a_id=ev_a.evidence_id,
                                evidence_b_id=ev_b.evidence_id,
                                conflict_type="SEMANTIC_NLI",
                                detection_layer=res["layer"],
                                severity=ConflictSeverity.HIGH if c_prob >= 0.80 else ConflictSeverity.MEDIUM,
                                model_confidence=round(c_prob, 4),
                                explanation=(
                                    f"Semantic contradiction ({c_prob * 100:.1f}% confidence) between "
                                    f"'{ev_a.source_name}' (\"{ev_a.extracted_value}\") and "
                                    f"'{ev_b.source_name}' (\"{ev_b.extracted_value}\")."
                                ),
                                resolution_status=(
                                    ResolutionStatus.UNRESOLVED
                                    if c_prob >= 0.75
                                    else ResolutionStatus.UNCERTAIN
                                ),
                                entity_id=ev_a.entity_id,
                                field_name="semantic_claim_alignment",
                            )
                        )
                    elif label == "UNCERTAIN" or (0.45 <= c_prob < self.settings.NLI_CONTRADICTION_THRESHOLD):
                        findings.append(
                            ContradictionFinding(
                                conflict_id=next_id(),
                                evidence_a_id=ev_a.evidence_id,
                                evidence_b_id=ev_b.evidence_id,
                                conflict_type="SEMANTIC_NLI",
                                detection_layer=res["layer"],
                                severity=ConflictSeverity.LOW,
                                model_confidence=round(c_prob, 4),
                                explanation=(
                                    f"Uncertain semantic alignment ({c_prob * 100:.1f}% contradiction score) between "
                                    f"'{ev_a.source_name}' and '{ev_b.source_name}'."
                                ),
                                resolution_status=ResolutionStatus.UNCERTAIN,
                                entity_id=ev_a.entity_id,
                                field_name="semantic_claim_alignment",
                            )
                        )

        return findings, {"nli_mode": nli_mode}

    @staticmethod
    def _is_pure_key_value_block(text: Any) -> bool:
        """True if text consists solely of structured 'Key: Value' metadata lines without prose."""
        lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
        if not lines:
            return True
        kv_pattern = re.compile(r"^[A-Za-z][A-Za-z0-9 _/-]{1,40}\s*:\s*\S+.*$")
        prose_keys = re.compile(r"^(delivery|inspection|note|notes|summary|comment|remarks|description|message|email|body)\b", re.IGNORECASE)
        for ln in lines:
            if prose_keys.match(ln):
                return False
            if not kv_pattern.match(ln):
                return False
        return True

    @classmethod
    def _collect_aligned_text_pairs(
        cls,
        evidence_objects: list[EvidenceObject],
    ) -> list[tuple[EvidenceObject, EvidenceObject]]:
        """Collect pairs of textual claims sharing entity and topic before NLI comparison."""
        deliv_evs = [e for e in evidence_objects if e.field_name == "delivery_claim_text"]
        insp_evs = [e for e in evidence_objects if e.field_name == "inspection_claim_text"]
        unstr_evs = [
            e
            for e in evidence_objects
            if e.field_name == "unstructured_claim_text" and not cls._is_pure_key_value_block(e.extracted_value)
        ]

        pairs: list[tuple[EvidenceObject, EvidenceObject]] = []
        for a in deliv_evs:
            for b in insp_evs:
                if a.entity_id == b.entity_id:
                    pairs.append((a, b))
        for a in deliv_evs + insp_evs:
            for b in unstr_evs:
                if a.entity_id == b.entity_id and a.document_id != b.document_id:
                    pairs.append((a, b))
        return pairs

    def classify_text_pairs(
        self, pairs: list[tuple[Any, Any]]
    ) -> tuple[list[dict[str, Any]], str]:
        """Classify (premise, hypothesis) or (EvidenceObject, EvidenceObject) pairs in batch."""
        str_pairs: list[tuple[str, str]] = []
        for a, b in pairs:
            text_a = str(a.extracted_value) if hasattr(a, "extracted_value") else str(a)
            text_b = str(b.extracted_value) if hasattr(b, "extracted_value") else str(b)
            str_pairs.append((text_a, text_b))

        tok, mod, err = _load_nli_model()
        fallback_reason = err or "NLI model disabled by configuration."
        if tok is not None and mod is not None:
            try:
                import torch

                premises = [p for p, _ in str_pairs]
                hypotheses = [h for _, h in str_pairs]
                inputs = tok(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    logits = mod(**inputs).logits
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()

                id2label = {int(k): str(v).upper() for k, v in mod.config.id2label.items()}
                results = []
                for row in probs:
                    scores = {id2label[i]: float(row[i]) for i in range(len(row))}
                    c_prob = scores.get("CONTRADICTION", 0.0)
                    e_prob = scores.get("ENTAILMENT", 0.0)
                    n_prob = scores.get("NEUTRAL", 0.0)
                    top_label = max(scores, key=scores.get)
                    results.append(
                        {
                            "label": top_label,
                            "contradiction_prob": c_prob,
                            "entailment_prob": e_prob,
                            "neutral_prob": n_prob,
                            "layer": "Layer2_DeBERTa_NLI",
                        }
                    )
                return results, "deberta_nli"
            except Exception as exc:
                logger.warning(f"NLI batch inference error, falling back to heuristic: {exc}")
                fallback_reason = f"NLI inference error: {exc}"

        # Offline heuristic fallback if model cannot run
        fallback_results = [self._heuristic_nli(p, h) for p, h in str_pairs]
        return fallback_results, f"offline_heuristic_fallback ({fallback_reason})"

    @staticmethod
    def _heuristic_nli(text_a: str, text_b: str) -> dict[str, Any]:
        """Lightweight deterministic lexical contradiction heuristic for offline fallback."""
        a_low, b_low = text_a.lower(), text_b.lower()
        positive_cues = ("all", "delivered successfully", "complete", "in full", "confirmed", "zero damaged", "active")
        negative_cues = ("undelivered", "remain", "backordered", "short-shipped", "damage", "cancelled", "no manager", "missing", "unverified")
        a_pos = any(k in a_low for k in positive_cues)
        b_neg = any(k in b_low for k in negative_cues)
        b_pos = any(k in b_low for k in positive_cues)
        a_neg = any(k in a_low for k in negative_cues)

        if (a_pos and b_neg) or (b_pos and a_neg):
            return {
                "label": "CONTRADICTION",
                "contradiction_prob": 0.84,
                "entailment_prob": 0.05,
                "neutral_prob": 0.11,
                "layer": "Layer2_Fallback",
            }
        # Check quantity mismatch strictly on unit/item quantities (never dates or IDs)
        qty_pat = r"\b(\d+)\s*(?:units?|sensors?|items?|pcs|pieces|cartons?|boxes?|pumps?)\b"
        nums_a = set(re.findall(qty_pat, a_low))
        nums_b = set(re.findall(qty_pat, b_low))
        if nums_a and nums_b and nums_a != nums_b:
            return {
                "label": "UNCERTAIN",
                "contradiction_prob": 0.52,
                "entailment_prob": 0.20,
                "neutral_prob": 0.28,
                "layer": "Layer2_Fallback",
            }
        return {
            "label": "ENTAILMENT" if a_pos and b_pos else "NEUTRAL",
            "contradiction_prob": 0.08,
            "entailment_prob": 0.72 if a_pos and b_pos else 0.22,
            "neutral_prob": 0.20 if a_pos and b_pos else 0.70,
            "layer": "Layer2_Fallback",
        }
