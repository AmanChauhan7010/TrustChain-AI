"""Dynamic Evidence Graph Generator using NetworkX and React Flow coordinates.

Constructs a directed multi-layer graph directly from a DecisionAuditRecord's actual
entities, evidence objects, policy evaluations, contradictions, risk prediction,
provisional/audited decisions, and recorded actual outcomes. Never hardcoded.
"""

from __future__ import annotations

import networkx as nx

from backend.app.schemas import (
    DecisionAuditRecord,
    DecisionType,
    EvidenceGraphData,
    GraphEdge,
    GraphNode,
    PolicyStatus,
    VerificationStatus,
)


class EvidenceGraphGenerator:
    """Builds interactive NetworkX-backed evidence graphs formatted for React Flow."""

    def build(self, record: DecisionAuditRecord) -> EvidenceGraphData:
        G = nx.DiGraph()
        nodes: dict[str, GraphNode] = {}
        edges: list[GraphEdge] = []

        def add_node(
            nid: str,
            ntype: str,
            label: str,
            style: str,
            data: dict,
            layer: int,
        ) -> None:
            G.add_node(nid, layer=layer)
            nodes[nid] = GraphNode(
                id=nid,
                node_type=ntype,
                label=label,
                status_style=style,
                data={**data, "layer": layer},
            )

        def add_edge(src: str, tgt: str, rel: str, style: str = "neutral", label: str = "") -> None:
            if src not in nodes or tgt not in nodes:
                return
            eid = f"E-{len(edges) + 1:03d}-{src}-{tgt}"
            G.add_edge(src, tgt, relationship=rel)
            edges.append(
                GraphEdge(
                    id=eid,
                    source=src,
                    target=tgt,
                    relationship=rel,
                    label=label or rel,
                    style_variant=style,
                )
            )

        # Layer 0: Source Entities (Invoice, Vendor, PO, Delivery)
        doc_refs_by_type = {}
        for ref in record.input_document_references:
            doc_refs_by_type[ref.get("doc_type", "DOC")] = ref

        inv_ref = doc_refs_by_type.get("INVOICE", {"id": record.case_id, "label": "Invoice"})
        inv_node_id = f"DOC_{inv_ref['id']}"
        add_node(inv_node_id, "Invoice", f"Invoice: {inv_ref['id']}", "neutral", inv_ref, layer=0)

        if "VENDOR" in doc_refs_by_type:
            v_ref = doc_refs_by_type["VENDOR"]
            v_nid = f"DOC_{v_ref.get('source_document_id') or v_ref['id']}"
            add_node(v_nid, "Vendor", f"Vendor: {v_ref['id']}", "neutral", v_ref, layer=0)
            add_edge(v_nid, inv_node_id, "REGISTERED_FOR", "neutral", label="vendor")

        if "PURCHASE_ORDER" in doc_refs_by_type:
            po_ref = doc_refs_by_type["PURCHASE_ORDER"]
            po_nid = f"DOC_{po_ref.get('source_document_id') or po_ref['id']}"
            add_node(po_nid, "PurchaseOrder", f"PO: {po_ref['id']}", "neutral", po_ref, layer=0)

        if "DELIVERY_RECEIPT" in doc_refs_by_type:
            dlv_ref = doc_refs_by_type["DELIVERY_RECEIPT"]
            dlv_nid = f"DOC_{dlv_ref.get('source_document_id') or dlv_ref['id']}"
            add_node(dlv_nid, "DeliveryReceipt", f"Delivery: {dlv_ref['id']}", "neutral", dlv_ref, layer=0)

        # Layer 1: Extracted Evidence Claims (bounded to key material claims to keep graph clear + complete)
        ev_by_id = {e.evidence_id: e for e in record.evidence_objects}
        conflict_ev_ids = set()
        for c in record.contradictions:
            conflict_ev_ids.add(c.evidence_a_id)
            conflict_ev_ids.add(c.evidence_b_id)

        for ev in record.evidence_objects:
            if ev.evidence_id in conflict_ev_ids:
                ev_style = "red"
            elif ev.verification_status in {VerificationStatus.MISSING, VerificationStatus.UNVERIFIED, VerificationStatus.OUTDATED}:
                ev_style = "amber"
            else:
                ev_style = "green"

            val_preview = str(ev.extracted_value)
            if len(val_preview) > 28:
                val_preview = val_preview[:25] + "..."
            add_node(
                ev.evidence_id,
                "EvidenceClaim",
                f"{ev.field_name}: {val_preview}",
                ev_style,
                ev.model_dump(),
                layer=1,
            )
            doc_nid = f"DOC_{ev.document_id}"
            if doc_nid not in nodes:
                add_node(doc_nid, "Document", f"Doc: {ev.document_id}", "neutral", {"source_name": ev.source_name}, layer=0)
            add_edge(doc_nid, ev.evidence_id, "PROVIDES_CLAIM", "neutral", label="provides")

        # Layer 2: Contradictions, Missing Info, Policies, ML Risk Prediction -> Layer 3 Independent Self-Audit -> Layer 4 Final Decision
        audit_nid = f"AUDIT_{record.decision_id}"
        audit_style = "green" if record.audit_findings.audit_passed else "amber"
        decision_node_id = f"DECISION_{record.decision_id}"
        dec_style = (
            "green"
            if record.final_decision == DecisionType.APPROVE
            else ("red" if record.final_decision == DecisionType.REJECT else "amber")
        )

        for c in record.contradictions:
            cid = c.conflict_id
            add_node(
                cid,
                "Conflict",
                f"{c.conflict_type}: {c.field_name}",
                "red",
                c.model_dump(),
                layer=2,
            )
            add_edge(c.evidence_a_id, cid, "CONTRADICTS", "red")
            if c.evidence_b_id != c.evidence_a_id:
                add_edge(c.evidence_b_id, cid, "CONTRADICTS", "red")
            add_edge(cid, audit_nid, "AUDITED_BY", "red")

        for pol in record.policy_evaluations:
            if pol.status == PolicyStatus.NOT_APPLICABLE:
                continue
            pid = f"POL_{pol.policy_id}"
            p_style = "green" if pol.status == PolicyStatus.PASS else ("red" if pol.status == PolicyStatus.FAIL else "amber")
            add_node(
                pid,
                "CompanyPolicy",
                f"{pol.policy_id}: {pol.policy_name} [{pol.status.value}]",
                p_style,
                pol.model_dump(),
                layer=2,
            )
            for eid in pol.evidence_ids[:3]:
                rel = "VIOLATES" if pol.status == PolicyStatus.FAIL else "VERIFIED_BY"
                add_edge(eid, pid, rel, "red" if pol.status == PolicyStatus.FAIL else "green")
            if pol.status == PolicyStatus.FAIL:
                add_edge(pid, audit_nid, "VIOLATES", "red")
            elif pol.status == PolicyStatus.UNKNOWN:
                add_edge(pid, audit_nid, "REQUIRES", "amber")
            else:
                add_edge(pid, audit_nid, "SUPPORTS", "green")

        for idx_m, m in enumerate(record.missing_information):
            if m.severity == "LOW" and len(record.missing_information) > 4:
                continue
            mid = f"MISS_{idx_m + 1:02d}_{m.field_name}"
            add_node(
                mid,
                "MissingInfo",
                f"Missing: {m.field_name}",
                "amber",
                m.model_dump(),
                layer=2,
            )
            add_edge(mid, audit_nid, "REQUIRES", "amber", label="escalates")

        risk_nid = f"RISK_{record.decision_id}"
        risk_prob = record.risk_prediction.invalid_invoice_probability
        add_node(
            risk_nid,
            "RiskPrediction",
            f"ML Risk: {risk_prob * 100:.1f}% ({record.risk_prediction.predicted_risk_band})",
            "blue",
            record.risk_prediction.model_dump(),
            layer=2,
        )
        add_edge(risk_nid, audit_nid, "INFLUENCES", "blue")

        # Layer 3: Independent Self-Audit -> Layer 4: Final Decision (hero outcome)
        add_node(
            audit_nid,
            "AuditFinding",
            f"Self-Audit: {'PASSED' if record.audit_findings.audit_passed else 'INTERVENED'}",
            audit_style,
            record.audit_findings.model_dump(),
            layer=3,
        )

        add_node(
            decision_node_id,
            "Decision",
            f"Final: {record.final_decision.value} ({record.confidence_estimate.decision_confidence * 100:.1f}% conf)",
            dec_style,
            {
                "decision_id": record.decision_id,
                "provisional_decision": record.provisional_decision.value,
                "final_decision": record.final_decision.value,
                "confidence": record.confidence_estimate.decision_confidence,
                "rationale": record.decision_rationale,
                "audit_passed": record.audit_findings.audit_passed,
                "override_reason": record.audit_findings.override_reason,
            },
            layer=4,
        )
        add_edge(audit_nid, decision_node_id, "FINALIZES", dec_style, label="final verdict")

        # Layer 5: Actual Outcome (if feedback has been submitted)
        for fb in record.feedback_history:
            out_nid = f"OUTCOME_{fb.feedback_id}"
            out_style = "green" if fb.decision_was_correct else "red"
            add_node(
                out_nid,
                "ActualOutcome",
                f"Actual: {fb.corrected_decision.value} ({'Match' if fb.decision_was_correct else 'Error'})",
                out_style,
                fb.model_dump(),
                layer=5,
            )
            add_edge(decision_node_id, out_nid, "RESOLVED_BY", out_style)

        # Ensure any Layer 0 source entity without outgoing evidence edges links to inv_node_id
        for nid, node in list(nodes.items()):
            if node.data.get("layer") == 0 and G.out_degree(nid) == 0 and nid != inv_node_id:
                add_edge(nid, inv_node_id, "LINKS_TO", "neutral")

        # Compute deterministic layered layout coordinates for React Flow
        layers: dict[int, list[str]] = {}
        for nid, node in nodes.items():
            lyr = int(node.data.get("layer", 0))
            layers.setdefault(lyr, []).append(nid)

        for lyr, nids in layers.items():
            x_base = lyr * 310.0
            total = len(nids)
            for i, nid in enumerate(nids):
                y_pos = (i - (total - 1) / 2.0) * 115.0 + 350.0
                nodes[nid].position = {"x": round(x_base, 1), "y": round(y_pos, 1)}

        return EvidenceGraphData(
            decision_id=record.decision_id,
            nodes=list(nodes.values()),
            edges=edges,
            stats={
                "node_count": len(nodes),
                "edge_count": len(edges),
                "nx_weakly_connected_components": nx.number_weakly_connected_components(G) if len(G) > 0 else 0,
            },
        )
