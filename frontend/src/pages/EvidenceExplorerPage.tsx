import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import dagre from "@dagrejs/dagre";
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  MiniMap,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Eye,
  Layers,
  Maximize2,
  Minimize2,
  RotateCcw,
  Search,
  X,
} from "lucide-react";
import { api } from "../api";
import { OriginBadge } from "../components/Badges";
import type { DecisionSummary, EvidenceGraphData, GraphEdgeData, GraphNodeData, WorkspaceFilter } from "../types";

type GraphViewMode = "decision_path" | "conflicts_risks" | "policies" | "full";

const TYPE_META: Record<string, { badge: string; accent: string }> = {
  Invoice: { badge: "Source Invoice", accent: "#2563EB" },
  Vendor: { badge: "Vendor Master", accent: "#0F172A" },
  PurchaseOrder: { badge: "Purchase Order", accent: "#2563EB" },
  DeliveryReceipt: { badge: "Delivery GRN", accent: "#0F172A" },
  Document: { badge: "Source Document", accent: "#475569" },
  EvidenceClaim: { badge: "Evidence Claim", accent: "#0284C7" },
  EvidenceCluster: { badge: "Evidence Group", accent: "#0284C7" },
  CompanyPolicy: { badge: "Policy Rule", accent: "#059669" },
  PolicyCluster: { badge: "Policy Group", accent: "#059669" },
  Conflict: { badge: "Contradiction", accent: "#DC2626" },
  MissingInfo: { badge: "Missing Evidence", accent: "#D97706" },
  MissingCluster: { badge: "Missing Info Group", accent: "#D97706" },
  RiskPrediction: { badge: "ML Risk Engine", accent: "#4F46E5" },
  AuditFinding: { badge: "Independent Self-Audit", accent: "#4F46E5" },
  Decision: { badge: "Final Decision", accent: "#0F172A" },
  ActualOutcome: { badge: "Verified Outcome", accent: "#16A34A" },
};

const STATUS_BORDER: Record<string, string> = {
  green: "border-[#86EFAC] bg-[#FFFFFF]",
  red: "border-[#FCA5A5] bg-[#FEF2F2]/75",
  amber: "border-[#FCD34D] bg-[#FFFBEB]/75",
  blue: "border-[#A5B4FC] bg-[#EEF2FF]/75",
  neutral: "border-[#CBD5E1] bg-[#FFFFFF]",
};

const STATUS_DOT: Record<string, string> = {
  green: "#16A34A",
  red: "#DC2626",
  amber: "#D97706",
  blue: "#4F46E5",
  neutral: "#64748B",
};

interface CustomNodePayload extends Record<string, unknown> {
  rawNode: GraphNodeData;
  dimmed: boolean;
  highlighted: boolean;
}

const TrustChainNode: React.FC<NodeProps> = ({ data }) => {
  const payload = data as CustomNodePayload;
  const n = payload.rawNode;
  const meta = TYPE_META[n.node_type] || { badge: n.node_type, accent: "#64748B" };
  const borderCls = STATUS_BORDER[n.status_style] || STATUS_BORDER.neutral;
  const dotColor = STATUS_DOT[n.status_style] || STATUS_DOT.neutral;
  const isDecisionHero = n.node_type === "Decision";
  const isCluster = n.node_type.endsWith("Cluster");
  const isAudit = n.node_type === "AuditFinding";

  return (
    <div
      className={`${isDecisionHero ? "w-[236px] py-3 px-3.5 shadow-md ring-1 ring-slate-200" : "w-[214px] py-2 px-2.5 shadow-xs"} rounded-xl border transition-all ${borderCls} ${
        payload.highlighted ? "ring-2 ring-[#2563EB] shadow-md" : ""
      } ${payload.dimmed ? "opacity-60" : "opacity-100"}`}
      style={{
        borderLeftWidth: isDecisionHero ? "6px" : "4px",
        borderLeftColor: dotColor,
      }}
    >
      <Handle type="target" position={Position.Left} className="!w-2 !h-2 !bg-slate-400 !border-white" />
      <div className="flex items-center justify-between gap-1.5 mb-1">
        <span
          className="text-[10px] font-bold uppercase tracking-wider truncate flex items-center gap-1"
          style={{ color: meta.accent }}
        >
          {isCluster && <Layers className="w-3 h-3 shrink-0" />}
          <span>{meta.badge}</span>
        </span>
        <span className="w-2.5 h-2.5 rounded-full shrink-0" style={{ backgroundColor: dotColor }} />
      </div>
      <div
        className={`${
          isDecisionHero ? "text-[13px] font-bold" : isAudit ? "text-xs font-bold" : "text-xs font-semibold"
        } text-[#0F172A] leading-snug line-clamp-2`}
      >
        {n.label}
      </div>
      {isCluster && (
        <div className="mt-1 text-[10px] text-[#64748B] font-medium">
          Click to inspect or expand group
        </div>
      )}
      {isDecisionHero && typeof n.data?.provisional_decision === "string" && (
        <div className="mt-1 text-[10px] text-[#475569]">
          Provisional: {String(n.data.provisional_decision)} · {n.data.audit_passed ? "Self-Audit Passed" : "Self-Audit Intervened"}
        </div>
      )}
      <Handle type="source" position={Position.Right} className="!w-2 !h-2 !bg-slate-400 !border-white" />
    </div>
  );
};

const NODE_TYPES = { trustNode: TrustChainNode };

function buildDecisionStorySubgraph(
  graph: EvidenceGraphData,
  expandedClusters: Set<string>
): { nodes: GraphNodeData[]; edges: GraphEdgeData[] } {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const nodesMap = new Map<string, GraphNodeData>();
  const edgeMap = new Map<string, GraphEdgeData>();

  const addNode = (n: GraphNodeData) => {
    nodesMap.set(n.id, n);
  };
  const addEdge = (source: string, target: string, label: string, style: string) => {
    if (!nodesMap.has(source) || !nodesMap.has(target) || source === target) return;
    const key = `${source}->${target}`;
    if (!edgeMap.has(key)) {
      edgeMap.set(key, {
        id: `SE-${edgeMap.size + 1}-${key}`,
        source,
        target,
        relationship: label,
        label,
        style_variant: style,
      });
    }
  };

  // 1. Source Layer: keep core business docs (Invoice, Vendor, PO, DeliveryReceipt) + extra Doc nodes linked cleanly
  const sourceTypes = new Set(["Invoice", "Vendor", "PurchaseOrder", "DeliveryReceipt", "Document"]);
  const sourceNodes = graph.nodes.filter((n) => sourceTypes.has(n.node_type));
  const primaryInv = sourceNodes.find((n) => n.node_type === "Invoice") || sourceNodes[0];

  for (const s of sourceNodes.slice(0, 5)) addNode(s);
  const keptSourceIds = new Set(Array.from(nodesMap.keys()));

  // Map every original node ID -> canonical source representative
  const mapSource = (origId: string): string | null => {
    if (keptSourceIds.has(origId)) return origId;
    return primaryInv ? primaryInv.id : null;
  };

  // 2. Evidence Claims: keep conflict-linked claims individually; group verified & other unverified claims into expandable clusters
  const conflictEvIds = new Set<string>();
  for (const n of graph.nodes) {
    if (n.node_type === "Conflict") {
      if (typeof n.data?.evidence_a_id === "string") conflictEvIds.add(n.data.evidence_a_id);
      if (typeof n.data?.evidence_b_id === "string") conflictEvIds.add(n.data.evidence_b_id);
    }
  }

  const verifiedClaims: GraphNodeData[] = [];
  const unverifiedClaims: GraphNodeData[] = [];
  const keptDirectClaims: GraphNodeData[] = [];

  for (const n of graph.nodes) {
    if (n.node_type !== "EvidenceClaim") continue;
    if (conflictEvIds.has(n.id)) {
      keptDirectClaims.push(n);
    } else if (n.status_style === "green") {
      verifiedClaims.push(n);
    } else {
      unverifiedClaims.push(n);
    }
  }

  for (const c of keptDirectClaims) addNode(c);

  const verClusterId = "CLUSTER_EVIDENCE_VERIFIED";
  if (verifiedClaims.length > 0) {
    if (expandedClusters.has(verClusterId)) {
      for (const c of verifiedClaims) addNode(c);
    } else {
      addNode({
        id: verClusterId,
        node_type: "EvidenceCluster",
        label: `Verified Evidence (${verifiedClaims.length} fields)`,
        status_style: "green",
        data: {
          cluster_id: verClusterId,
          cluster_kind: "evidence",
          count: verifiedClaims.length,
          members: verifiedClaims.map((m) => ({ id: m.id, label: m.label, data: m.data })),
          summary: `${verifiedClaims.length} fields authenticated against source/simulated ERP master.`,
        },
        position: { x: 0, y: 0 },
      });
    }
  }

  const unvClusterId = "CLUSTER_EVIDENCE_UNVERIFIED";
  if (unverifiedClaims.length > 0) {
    if (expandedClusters.has(unvClusterId)) {
      for (const c of unverifiedClaims) addNode(c);
    } else {
      addNode({
        id: unvClusterId,
        node_type: "EvidenceCluster",
        label: `Extracted / Unverified Claims (${unverifiedClaims.length})`,
        status_style: "amber",
        data: {
          cluster_id: unvClusterId,
          cluster_kind: "evidence",
          count: unverifiedClaims.length,
          members: unverifiedClaims.map((m) => ({ id: m.id, label: m.label, data: m.data })),
          summary: `${unverifiedClaims.length} self-asserted or unverified claim(s) awaiting independent verification.`,
        },
        position: { x: 0, y: 0 },
      });
    }
  }

  const mapEvidence = (evId: string): string | null => {
    if (nodesMap.has(evId)) return evId;
    const node = byId.get(evId);
    if (!node || node.node_type !== "EvidenceClaim") return null;
    return node.status_style === "green" ? verClusterId : unvClusterId;
  };

  // Connect Sources -> Evidence Claims / Clusters
  for (const e of graph.edges) {
    const src = mapSource(e.source);
    const tgt = mapEvidence(e.target);
    if (src && tgt) {
      addEdge(src, tgt, "provides", "neutral");
    }
  }
  // Ensure every kept source connects forward cleanly
  if (primaryInv) {
    for (const s of keptSourceIds) {
      if (s !== primaryInv.id) {
        const hasOut = Array.from(edgeMap.values()).some((ed) => ed.source === s);
        if (!hasOut) addEdge(s, primaryInv.id, "linked", "neutral");
      }
    }
  }

  // 3. Conflicts, Missing Info, Policies & ML Risk
  const auditNode = graph.nodes.find((n) => n.node_type === "AuditFinding");
  const decisionNode = graph.nodes.find((n) => n.node_type === "Decision");
  const outcomeNodes = graph.nodes.filter((n) => n.node_type === "ActualOutcome");
  const riskNode = graph.nodes.find((n) => n.node_type === "RiskPrediction");

  for (const n of graph.nodes) {
    if (n.node_type === "Conflict") {
      addNode(n);
    }
  }

  // Missing Info: keep up to 2 individually; cluster if >=3
  const missingNodes = graph.nodes.filter((n) => n.node_type === "MissingInfo");
  const missClusterId = "CLUSTER_MISSING_INFO";
  if (missingNodes.length <= 2 || expandedClusters.has(missClusterId)) {
    for (const m of missingNodes) addNode(m);
  } else {
    addNode({
      id: missClusterId,
      node_type: "MissingCluster",
      label: `Missing Evidence (${missingNodes.length} gaps)`,
      status_style: "amber",
      data: {
        cluster_id: missClusterId,
        cluster_kind: "missing",
        count: missingNodes.length,
        members: missingNodes.map((m) => ({ id: m.id, label: m.label, data: m.data })),
        summary: `${missingNodes.length} required evidence gaps escalated to manual review.`,
      },
      position: { x: 0, y: 0 },
    });
  }

  // Policies: keep FAIL policies individually; group PASS and UNKNOWN policies into concise summaries
  const policyNodes = graph.nodes.filter((n) => n.node_type === "CompanyPolicy");
  const failPolicies = policyNodes.filter((p) => p.status_style === "red");
  const passPolicies = policyNodes.filter((p) => p.status_style === "green");
  const unknownPolicies = policyNodes.filter((p) => p.status_style !== "red" && p.status_style !== "green");

  for (const fp of failPolicies) addNode(fp);

  const passClusterId = "CLUSTER_POLICIES_PASS";
  if (passPolicies.length > 0) {
    if (expandedClusters.has(passClusterId)) {
      for (const pp of passPolicies) addNode(pp);
    } else {
      addNode({
        id: passClusterId,
        node_type: "PolicyCluster",
        label: `Passing Policies (${passPolicies.length} rules)`,
        status_style: "green",
        data: {
          cluster_id: passClusterId,
          cluster_kind: "policy",
          count: passPolicies.length,
          members: passPolicies.map((m) => ({ id: m.id, label: m.label, data: m.data })),
          summary: `${passPolicies.length} applicable enterprise rules evaluated to PASS.`,
        },
        position: { x: 0, y: 0 },
      });
    }
  }

  const unkClusterId = "CLUSTER_POLICIES_UNKNOWN";
  if (unknownPolicies.length > 0) {
    if (unknownPolicies.length <= 2 || expandedClusters.has(unkClusterId)) {
      for (const up of unknownPolicies) addNode(up);
    } else {
      addNode({
        id: unkClusterId,
        node_type: "PolicyCluster",
        label: `Incomplete Policies (${unknownPolicies.length} UNKNOWN)`,
        status_style: "amber",
        data: {
          cluster_id: unkClusterId,
          cluster_kind: "policy",
          count: unknownPolicies.length,
          members: unknownPolicies.map((m) => ({ id: m.id, label: m.label, data: m.data })),
          summary: `${unknownPolicies.length} policies returned UNKNOWN due to missing/unverified evidence.`,
        },
        position: { x: 0, y: 0 },
      });
    }
  }

  if (riskNode) addNode(riskNode);
  if (auditNode) addNode(auditNode);
  if (decisionNode) addNode(decisionNode);
  for (const o of outcomeNodes) addNode(o);

  const mapLayer2 = (origId: string): string | null => {
    if (nodesMap.has(origId)) return origId;
    const node = byId.get(origId);
    if (!node) return null;
    if (node.node_type === "MissingInfo") return missClusterId;
    if (node.node_type === "CompanyPolicy") {
      if (node.status_style === "red") return origId;
      return node.status_style === "green" ? passClusterId : unkClusterId;
    }
    return null;
  };

  for (const e of graph.edges) {
    const srcEv = mapEvidence(e.source);
    const tgtL2 = mapLayer2(e.target);
    if (srcEv && tgtL2) {
      addEdge(srcEv, tgtL2, e.label || e.relationship, e.style_variant);
    }
    const srcL2 = mapLayer2(e.source);
    if (srcL2 && auditNode && e.target === auditNode.id) {
      addEdge(srcL2, auditNode.id, e.label || e.relationship, e.style_variant);
    }
    if (e.source === riskNode?.id && auditNode) {
      addEdge(riskNode.id, auditNode.id, "risk score", "blue");
    }
    if (auditNode && decisionNode && e.source === auditNode.id && e.target === decisionNode.id) {
      addEdge(auditNode.id, decisionNode.id, e.label || "final verdict", decisionNode.status_style);
    }
    if (decisionNode && outcomeNodes.some((o) => o.id === e.target)) {
      addEdge(decisionNode.id, e.target, "verified outcome", e.style_variant);
    }
  }

  // Guarantee evidence -> risk connection so RiskPrediction never sits detached
  if (riskNode) {
    const evRep = nodesMap.has(verClusterId)
      ? verClusterId
      : nodesMap.has(unvClusterId)
      ? unvClusterId
      : keptDirectClaims[0]?.id || primaryInv?.id;
    if (evRep) addEdge(evRep, riskNode.id, "features", "blue");
    if (auditNode) addEdge(riskNode.id, auditNode.id, "risk gate", "blue");
  }
  if (nodesMap.has(missClusterId) && auditNode) {
    const evSrc = nodesMap.has(unvClusterId) ? unvClusterId : primaryInv?.id;
    if (evSrc) addEdge(evSrc, missClusterId, "gaps", "amber");
    addEdge(missClusterId, auditNode.id, "escalates", "amber");
  }

  return {
    nodes: Array.from(nodesMap.values()),
    edges: Array.from(edgeMap.values()),
  };
}

function filterSubgraph(
  graph: EvidenceGraphData,
  mode: GraphViewMode,
  expandedClusters: Set<string>
): { nodes: GraphNodeData[]; edges: GraphEdgeData[] } {
  if (mode === "full") {
    return { nodes: graph.nodes, edges: graph.edges };
  }
  if (mode === "decision_path") {
    return buildDecisionStorySubgraph(graph, expandedClusters);
  }

  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const keep = new Set<string>();

  if (mode === "conflicts_risks") {
    for (const n of graph.nodes) {
      if (["Conflict", "MissingInfo", "RiskPrediction", "AuditFinding", "Decision", "ActualOutcome"].includes(n.node_type)) {
        keep.add(n.id);
      }
    }
    for (const e of graph.edges) {
      if (keep.has(e.target) && byId.get(e.source)?.node_type === "EvidenceClaim") keep.add(e.source);
    }
    for (const e of graph.edges) {
      if (keep.has(e.target) && ["Document", "Invoice", "Vendor", "PurchaseOrder", "DeliveryReceipt"].includes(byId.get(e.source)?.node_type || "")) {
        keep.add(e.source);
      }
    }
    const inv = graph.nodes.find((n) => n.node_type === "Invoice");
    if (inv) keep.add(inv.id);
  } else if (mode === "policies") {
    for (const n of graph.nodes) {
      if (["CompanyPolicy", "AuditFinding", "Decision"].includes(n.node_type)) keep.add(n.id);
    }
    for (const e of graph.edges) {
      if (keep.has(e.target) && byId.get(e.source)?.node_type === "EvidenceClaim") keep.add(e.source);
    }
  }

  const nodes = graph.nodes.filter((n) => keep.has(n.id));
  const edges = graph.edges.filter((e) => keep.has(e.source) && keep.has(e.target));
  return { nodes, edges };
}

function layoutDagreLR(
  nodes: GraphNodeData[],
  edges: GraphEdgeData[],
  highlightedIds: Set<string> | null
): { rfNodes: Node[]; rfEdges: Edge[] } {
  const g = new dagre.graphlib.Graph();
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({ rankdir: "LR", nodesep: 28, ranksep: 58, marginx: 20, marginy: 20 });

  for (const n of nodes) {
    const w = n.node_type === "Decision" ? 240 : 218;
    const h = n.node_type === "Decision" ? 78 : 66;
    g.setNode(n.id, { width: w, height: h });
  }
  for (const e of edges) {
    g.setEdge(e.source, e.target);
  }
  dagre.layout(g);

  const rfNodes: Node[] = nodes.map((n) => {
    const w = n.node_type === "Decision" ? 240 : 218;
    const h = n.node_type === "Decision" ? 78 : 66;
    const pos = g.node(n.id) || { x: n.position.x, y: n.position.y };
    const isSel = highlightedIds ? highlightedIds.has(n.id) : false;
    const isDim = highlightedIds ? !highlightedIds.has(n.id) : false;
    return {
      id: n.id,
      type: "trustNode",
      position: { x: pos.x - w / 2, y: pos.y - h / 2 },
      data: {
        rawNode: n,
        highlighted: isSel,
        dimmed: isDim,
      },
    };
  });

  const edgeColors: Record<string, string> = {
    green: "#16A34A",
    red: "#DC2626",
    amber: "#D97706",
    blue: "#4F46E5",
    neutral: "#94A3B8",
  };

  const rfEdges: Edge[] = edges.map((e) => {
    const active = highlightedIds ? highlightedIds.has(e.source) && highlightedIds.has(e.target) : true;
    const stroke = active
      ? highlightedIds
        ? "#2563EB"
        : edgeColors[e.style_variant] || "#94A3B8"
      : "#CBD5E1";
    return {
      id: e.id,
      source: e.source,
      target: e.target,
      label: e.label,
      type: "smoothstep",
      animated: Boolean(highlightedIds && active),
      style: {
        stroke,
        strokeWidth: highlightedIds && active ? 2.4 : 1.6,
        opacity: active ? 1 : 0.45,
      },
      labelStyle: { fontSize: 10, fill: "#475569", fontWeight: 500 },
      labelBgStyle: { fill: "#FFFFFF", fillOpacity: 0.92 },
      markerEnd: { type: MarkerType.ArrowClosed, color: stroke, width: 14, height: 14 },
    };
  });

  return { rfNodes, rfEdges };
}

function getConnectedPathIds(startId: string, edges: GraphEdgeData[]): Set<string> {
  const adjFwd = new Map<string, string[]>();
  const adjBwd = new Map<string, string[]>();
  for (const e of edges) {
    adjFwd.set(e.source, [...(adjFwd.get(e.source) || []), e.target]);
    adjBwd.set(e.target, [...(adjBwd.get(e.target) || []), e.source]);
  }
  const visited = new Set<string>([startId]);
  const bfs = (map: Map<string, string[]>) => {
    const q = [startId];
    while (q.length > 0) {
      const cur = q.shift()!;
      for (const nxt of map.get(cur) || []) {
        if (!visited.has(nxt)) {
          visited.add(nxt);
          q.push(nxt);
        }
      }
    }
  };
  bfs(adjFwd);
  bfs(adjBwd);
  return visited;
}

const InspectorRow: React.FC<{ label: string; value: React.ReactNode }> = ({ label, value }) => (
  <div className="flex flex-col gap-0.5 py-1.5 border-b border-[#F1F5F9] last:border-b-0">
    <span className="text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">{label}</span>
    <div className="text-xs text-[#0F172A] break-words">{value}</div>
  </div>
);

const GraphCanvasInner: React.FC<{
  decisionId: string | null;
  workspaceFilter: WorkspaceFilter;
  onSelectDecision: (id: string) => void;
}> = ({ decisionId, workspaceFilter, onSelectDecision }) => {
  const { fitView } = useReactFlow();
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const [decisions, setDecisions] = useState<DecisionSummary[]>([]);
  const [graphData, setGraphData] = useState<EvidenceGraphData | null>(null);
  const [viewMode, setViewMode] = useState<GraphViewMode>("decision_path");
  const [expandedClusters, setExpandedClusters] = useState<Set<string>>(new Set());
  const [selectedNode, setSelectedNode] = useState<GraphNodeData | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [showMiniMap, setShowMiniMap] = useState(false);
  const [showLegend, setShowLegend] = useState(false);
  const [showTechJson, setShowTechJson] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [copiedHash, setCopiedHash] = useState<string | null>(null);

  useEffect(() => {
    api
      .getDecisions(60, workspaceFilter)
      .then((list) => {
        setDecisions(list);
        if (!decisionId && list.length > 0) onSelectDecision(list[0].decision_id);
      })
      .catch(() => {});
  }, [workspaceFilter]);

  useEffect(() => {
    if (!decisionId) return;
    setSelectedNode(null);
    setExpandedClusters(new Set());
    setShowTechJson(false);
    api.getDecisionGraph(decisionId).then(setGraphData).catch(() => {});
  }, [decisionId]);

  const sub = useMemo(() => {
    if (!graphData) return { nodes: [], edges: [] };
    return filterSubgraph(graphData, viewMode, expandedClusters);
  }, [graphData, viewMode, expandedClusters]);

  const highlightedIds = useMemo(() => {
    if (selectedNode) {
      return getConnectedPathIds(selectedNode.id, sub.edges);
    }
    if (searchQuery.trim()) {
      const q = searchQuery.trim().toLowerCase();
      const matched = sub.nodes.filter((n) => n.label.toLowerCase().includes(q) || n.node_type.toLowerCase().includes(q));
      if (matched.length > 0) return new Set(matched.map((m) => m.id));
    }
    return null;
  }, [selectedNode, searchQuery, sub]);

  const { rfNodes, rfEdges } = useMemo(
    () => layoutDagreLR(sub.nodes, sub.edges, highlightedIds),
    [sub, highlightedIds]
  );

  useEffect(() => {
    const minZ = viewMode === "decision_path" ? 0.45 : 0.25;
    const t = setTimeout(() => fitView({ padding: 0.08, minZoom: minZ, maxZoom: 1.15, duration: 200 }), 140);
    return () => clearTimeout(t);
  }, [decisionId, viewMode, rfNodes.length, expandedClusters, fullscreen, Boolean(selectedNode), fitView]);

  const copyText = (val: string, label: string) => {
    navigator.clipboard.writeText(val);
    setCopiedHash(label);
    setTimeout(() => setCopiedHash(null), 1600);
  };

  const toggleCluster = (clusterId: string) => {
    setExpandedClusters((prev) => {
      const nxt = new Set(prev);
      if (nxt.has(clusterId)) nxt.delete(clusterId);
      else nxt.add(clusterId);
      return nxt;
    });
    setSelectedNode(null);
  };

  const handleExportSvg = useCallback(() => {
    if (!wrapperRef.current) return;
    const svg = wrapperRef.current.querySelector("svg");
    if (!svg) return;
    const xml = new XMLSerializer().serializeToString(svg);
    const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${decisionId || "evidence"}_graph.svg`;
    a.click();
    URL.revokeObjectURL(url);
  }, [decisionId]);

  const handleExportJson = useCallback(() => {
    if (!graphData) return;
    const blob = new Blob([JSON.stringify(graphData, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${decisionId || "evidence"}_graph.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [graphData, decisionId]);

  // Derived provenance context for selected node
  const relatedConflicts = useMemo(() => {
    if (!selectedNode || !graphData) return [];
    return graphData.nodes.filter(
      (n) =>
        n.node_type === "Conflict" &&
        (n.data?.evidence_a_id === selectedNode.id ||
          n.data?.evidence_b_id === selectedNode.id ||
          n.id === selectedNode.id)
    );
  }, [selectedNode, graphData]);

  const decisionImpactNotes = useMemo(() => {
    if (!selectedNode || !graphData) return [];
    const notes: string[] = [];
    const downstream = graphData.edges
      .filter((e) => e.source === selectedNode.id)
      .map((e) => graphData.nodes.find((n) => n.id === e.target))
      .filter(Boolean) as GraphNodeData[];
    for (const d of downstream) {
      notes.push(`${d.node_type}: ${d.label}`);
    }
    if (selectedNode.node_type === "Decision" && Array.isArray(selectedNode.data?.rationale)) {
      for (const r of selectedNode.data.rationale as string[]) notes.push(r);
    }
    return notes;
  }, [selectedNode, graphData]);

  return (
    <div className={`space-y-3 ${fullscreen ? "fixed inset-0 z-50 bg-[#F8FAFC] p-4 flex flex-col" : ""}`}>
      {/* Top Graph Toolbar */}
      <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select Decision Record"
            value={decisionId || ""}
            onChange={(e) => onSelectDecision(e.target.value)}
            className="text-xs font-medium border border-[#E2E8F0] rounded-lg px-2.5 py-1.5 bg-[#F8FAFC] text-[#0F172A] max-w-[230px]"
          >
            {decisions.map((d) => (
              <option key={d.decision_id} value={d.decision_id}>
                {d.invoice_id} ({d.final_decision})
              </option>
            ))}
          </select>

          <div className="inline-flex bg-[#F1F5F9] p-0.5 rounded-lg border border-[#E2E8F0] text-[11px]">
            {(
              [
                { id: "decision_path", label: "Decision Path" },
                { id: "conflicts_risks", label: "Conflicts & Risks" },
                { id: "policies", label: "Policy Dependencies" },
                { id: "full", label: "Full Graph" },
              ] as { id: GraphViewMode; label: string }[]
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  setViewMode(m.id);
                  setSelectedNode(null);
                }}
                className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                  viewMode === m.id ? "bg-white text-[#0F172A] shadow-2xs" : "text-[#64748B] hover:text-[#0F172A]"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#94A3B8] absolute left-2.5 top-2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search node..."
              className="pl-8 pr-2.5 py-1 text-xs border border-[#E2E8F0] rounded-lg bg-[#F8FAFC] w-36 focus:outline-none focus:border-[#2563EB]"
            />
          </div>

          {(selectedNode || searchQuery || expandedClusters.size > 0) && (
            <button
              type="button"
              onClick={() => {
                setSelectedNode(null);
                setSearchQuery("");
                setExpandedClusters(new Set());
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-blue-200 bg-blue-50 hover:bg-blue-100 text-xs font-semibold text-[#2563EB]"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Reset Selection</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => fitView({ padding: 0.14, duration: 240 })}
            className="px-2.5 py-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-xs font-medium text-[#475569]"
          >
            Fit
          </button>

          <button
            type="button"
            onClick={() => setShowMiniMap((v) => !v)}
            className={`hidden sm:inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-medium ${
              showMiniMap ? "border-[#2563EB] bg-blue-50 text-[#2563EB]" : "border-[#E2E8F0] bg-white text-[#475569]"
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Map</span>
          </button>

          <button
            type="button"
            onClick={() => setShowLegend((v) => !v)}
            className="px-2.5 py-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-xs font-medium text-[#475569]"
          >
            Legend
          </button>

          <button
            type="button"
            onClick={handleExportSvg}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-xs font-medium text-[#475569]"
            title="Download SVG snapshot"
          >
            <Download className="w-3.5 h-3.5" />
            <span>SVG</span>
          </button>

          <button
            type="button"
            onClick={handleExportJson}
            className="hidden sm:inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-xs font-medium text-[#475569]"
          >
            <span>JSON</span>
          </button>

          <button
            type="button"
            onClick={() => setFullscreen((f) => !f)}
            className="p-1.5 rounded-lg border border-[#E2E8F0] bg-white hover:bg-slate-50 text-[#475569]"
            aria-label="Toggle fullscreen graph"
          >
            {fullscreen ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* Collapsible Compact Legend */}
      {showLegend && (
        <div className="bg-white border border-[#E2E8F0] rounded-xl px-4 py-2.5 flex flex-wrap items-center gap-4 text-[11px] text-[#475569]">
          <span className="font-semibold text-[#0F172A]">
            Showing {rfNodes.length} of {graphData?.nodes.length || 0} underlying nodes:
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#16A34A]" /> Verified / Pass / Approve
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#D97706]" /> Extracted Claim / Missing / Review
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#DC2626]" /> Conflict / Fail / Reject
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#4F46E5]" /> ML Risk / Self-Audit Gate
          </span>
        </div>
      )}

      {/* Main Split Canvas + Structured Provenance Inspector */}
      <div className={`grid grid-cols-1 ${selectedNode ? "lg:grid-cols-12" : ""} gap-4 ${fullscreen ? "flex-1 min-h-0" : ""}`}>
        <div
          ref={wrapperRef}
          className={`${selectedNode ? "lg:col-span-8" : ""} bg-white border border-[#E2E8F0] rounded-xl overflow-hidden relative ${
            fullscreen ? "h-full min-h-[520px]" : "h-[600px]"
          }`}
        >
          <ReactFlow
            nodes={rfNodes}
            edges={rfEdges}
            nodeTypes={NODE_TYPES}
            onNodeClick={(_, node) => {
              const p = node.data as CustomNodePayload;
              setSelectedNode(p.rawNode);
              setShowTechJson(false);
            }}
            onPaneClick={() => setSelectedNode(null)}
            fitView
            minZoom={0.25}
            maxZoom={1.6}
          >
            <Background color="#E2E8F0" gap={22} size={1} />
            <Controls showInteractive={false} />
            {showMiniMap && <MiniMap pannable zoomable />}
          </ReactFlow>

          <div
            data-testid="graph-stats-bar"
            className="absolute bottom-3 left-14 bg-white/95 border border-[#E2E8F0] rounded-lg px-3 py-1 text-[11px] font-medium text-[#475569] shadow-2xs pointer-events-none"
          >
            {viewMode === "decision_path"
              ? "Concise Decision Story"
              : viewMode === "conflicts_risks"
              ? "Conflicts & Risk Signals"
              : viewMode === "policies"
              ? "Policy Dependency Subgraph"
              : "Complete Evidence Trace"}{" "}
            ({rfNodes.length} visible nodes · {rfEdges.length} links)
          </div>
        </div>

        {/* Structured Human-Readable Provenance Inspector */}
        {selectedNode && (
          <div className="lg:col-span-4 bg-white border border-[#E2E8F0] rounded-xl p-4 space-y-3.5 overflow-y-auto max-h-[600px]">
            <div className="flex items-start justify-between gap-2 pb-3 border-b border-[#E2E8F0]">
              <div className="min-w-0">
                <div className="text-[10px] font-bold uppercase tracking-wider text-[#2563EB]">
                  {TYPE_META[selectedNode.node_type]?.badge || selectedNode.node_type}
                </div>
                <h3 className="text-sm font-bold text-[#0F172A] mt-0.5 break-words">{selectedNode.label}</h3>
              </div>
              <button
                type="button"
                aria-label="Close inspector"
                onClick={() => setSelectedNode(null)}
                className="p-1 rounded-lg text-[#64748B] hover:bg-slate-100 shrink-0"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Expandable Cluster Controls & Member List */}
            {Array.isArray(selectedNode.data?.members) && (
              <div className="space-y-2.5">
                <div className="p-3 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] text-xs text-[#475569]">
                  {String(selectedNode.data.summary || "")}
                </div>
                <button
                  type="button"
                  onClick={() => toggleCluster(String(selectedNode.data.cluster_id))}
                  className="w-full py-1.5 px-3 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-xs font-semibold"
                >
                  Expand Group into Individual Graph Nodes ({(selectedNode.data.members as unknown[]).length})
                </button>
                <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
                  {(selectedNode.data.members as { id: string; label: string; data: Record<string, unknown> }[]).map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => {
                        const found = graphData?.nodes.find((gn) => gn.id === m.id);
                        if (found) setSelectedNode(found);
                      }}
                      className="w-full text-left p-2 rounded-lg border border-[#E2E8F0] hover:border-[#2563EB] hover:bg-blue-50/40 text-xs flex items-center justify-between gap-2"
                    >
                      <span className="font-medium text-[#0F172A] truncate">{m.label}</span>
                      <span className="text-[10px] text-[#2563EB] shrink-0">Inspect →</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Verification Status Badge */}
            {typeof selectedNode.data?.evidence_origin === "string" && (
              <div className="flex items-center justify-between text-xs py-1">
                <span className="font-semibold text-[#475569]">Verification Status</span>
                <OriginBadge
                  origin={String(selectedNode.data.evidence_origin)}
                  verificationStatus={String(selectedNode.data.verification_status || "")}
                />
              </div>
            )}

            {/* Structured Field Metadata */}
            {!Array.isArray(selectedNode.data?.members) && (
              <div className="rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] px-3 py-1.5">
                {selectedNode.data?.doc_type != null && (
                  <InspectorRow label="Source Entity Type" value={String(selectedNode.data.doc_type)} />
                )}
                {selectedNode.data?.id != null && (
                  <InspectorRow label="Record Identifier" value={<span className="font-mono-code">{String(selectedNode.data.id)}</span>} />
                )}
                {selectedNode.data?.source_document_sha256 != null && (
                  <InspectorRow
                    label="Source Document SHA-256"
                    value={<span className="font-mono-code text-[10px] break-all">{String(selectedNode.data.source_document_sha256)}</span>}
                  />
                )}
                {selectedNode.data?.field_name != null && (
                  <InspectorRow label="Evidence Field" value={String(selectedNode.data.field_name)} />
                )}
                {selectedNode.data?.extracted_value !== undefined && (
                  <InspectorRow
                    label="Extracted Claim Value"
                    value={<span className="font-mono-code font-semibold">{String(selectedNode.data.extracted_value)}</span>}
                  />
                )}
                {selectedNode.data?.trusted_erp_value !== undefined && selectedNode.data?.trusted_erp_value !== null && (
                  <InspectorRow
                    label="Simulated Trusted ERP Value"
                    value={
                      <span className="font-mono-code font-semibold text-[#15803D]">
                        {String(selectedNode.data.trusted_erp_value)}
                      </span>
                    }
                  />
                )}
                {selectedNode.data?.source_name != null && (
                  <InspectorRow label="Source Document" value={String(selectedNode.data.source_name)} />
                )}
                {selectedNode.data?.source_location != null && (
                  <InspectorRow
                    label="Source Location"
                    value={<span className="font-mono-code text-[11px]">{String(selectedNode.data.source_location)}</span>}
                  />
                )}
                {selectedNode.data?.final_decision != null && (
                  <InspectorRow
                    label="Final Audited Verdict"
                    value={
                      <span className="font-semibold">
                        {String(selectedNode.data.final_decision)} (Provisional: {String(selectedNode.data.provisional_decision)})
                      </span>
                    }
                  />
                )}
                {selectedNode.data?.confidence != null && (
                  <InspectorRow
                    label="Decision Confidence"
                    value={<span className="tabular-nums font-semibold">{(Number(selectedNode.data.confidence) * 100).toFixed(1)}%</span>}
                  />
                )}
                {selectedNode.data?.invalid_invoice_probability != null && (
                  <InspectorRow
                    label="ML Invalid Risk Probability"
                    value={
                      <span className="tabular-nums font-semibold">
                        {(Number(selectedNode.data.invalid_invoice_probability) * 100).toFixed(1)}% ({String(selectedNode.data.predicted_risk_band)})
                      </span>
                    }
                  />
                )}
                {selectedNode.data?.explanation != null && (
                  <InspectorRow label="Evaluation Detail" value={String(selectedNode.data.explanation)} />
                )}
                {selectedNode.data?.override_reason != null && (
                  <InspectorRow label="Self-Audit Intervention" value={String(selectedNode.data.override_reason)} />
                )}
              </div>
            )}

            {/* Related Contradictions */}
            {relatedConflicts.length > 0 && (
              <div className="p-3 rounded-lg bg-[#FEF2F2] border border-[#FECACA] space-y-1 text-xs">
                <div className="text-[10px] font-bold uppercase tracking-wider text-[#B91C1C]">
                  Related Contradiction ({relatedConflicts.length})
                </div>
                {relatedConflicts.map((rc) => (
                  <p key={rc.id} className="text-[#7F1D1D] leading-snug">
                    {String(rc.data?.explanation || rc.label)}
                  </p>
                ))}
              </div>
            )}

            {/* Decision Impact */}
            {decisionImpactNotes.length > 0 && (
              <div className="p-3 rounded-lg bg-[#EEF2FF]/60 border border-[#C7D2FE] space-y-1 text-xs">
                <div className="text-[10px] font-bold uppercase tracking-wider text-[#4338CA]">
                  Impact on Decision
                </div>
                <ul className="space-y-0.5 text-[#312E81] list-disc pl-4">
                  {decisionImpactNotes.slice(0, 5).map((note, idx) => (
                    <li key={idx} className="leading-snug">{note}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Cryptographic Hashes */}
            {(typeof selectedNode.data?.provenance_hash === "string" ||
              (typeof selectedNode.data?.document_sha256 === "string" && selectedNode.data.document_sha256)) && (
              <div className="space-y-2">
                {typeof selectedNode.data?.provenance_hash === "string" && (
                  <div className="p-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] space-y-1 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-[#475569] text-[11px]">Provenance SHA-256</span>
                      <button
                        type="button"
                        onClick={() => copyText(String(selectedNode.data.provenance_hash), "prov")}
                        className="inline-flex items-center gap-1 text-[11px] text-[#2563EB] hover:underline"
                      >
                        <Copy className="w-3 h-3" />
                        <span>{copiedHash === "prov" ? "Copied" : "Copy"}</span>
                      </button>
                    </div>
                    <div className="font-mono-code text-[10px] text-[#0F172A] break-all">
                      {String(selectedNode.data.provenance_hash)}
                    </div>
                  </div>
                )}

                {typeof selectedNode.data?.document_sha256 === "string" && selectedNode.data.document_sha256 && (
                  <div className="p-2.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] space-y-1 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-[#475569] text-[11px]">Document SHA-256</span>
                      <button
                        type="button"
                        onClick={() => copyText(String(selectedNode.data.document_sha256), "doc")}
                        className="inline-flex items-center gap-1 text-[11px] text-[#2563EB] hover:underline"
                      >
                        <Copy className="w-3 h-3" />
                        <span>{copiedHash === "doc" ? "Copied" : "Copy"}</span>
                      </button>
                    </div>
                    <div className="font-mono-code text-[10px] text-[#0F172A] break-all">
                      {String(selectedNode.data.document_sha256)}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Expandable Technical Details Raw JSON */}
            <div className="border border-[#E2E8F0] rounded-lg overflow-hidden">
              <button
                type="button"
                onClick={() => setShowTechJson((s) => !s)}
                className="w-full px-3 py-2 bg-[#F8FAFC] hover:bg-slate-100 flex items-center justify-between text-[11px] font-semibold text-[#475569]"
              >
                <span>Technical Details (Raw JSON)</span>
                {showTechJson ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              </button>
              {showTechJson && (
                <pre className="p-3 bg-white text-[10px] font-mono-code text-[#0F172A] overflow-x-auto max-h-56 border-t border-[#E2E8F0]">
                  {JSON.stringify(selectedNode.data, null, 2)}
                </pre>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export const EvidenceExplorerPage: React.FC<{
  decisionId: string | null;
  workspaceFilter: WorkspaceFilter;
  onSelectDecision: (id: string) => void;
}> = (props) => (
  <ReactFlowProvider>
    <GraphCanvasInner {...props} />
  </ReactFlowProvider>
);
