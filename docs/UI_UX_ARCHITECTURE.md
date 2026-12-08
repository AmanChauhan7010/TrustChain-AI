# TrustChain AI — UI/UX Architecture & Component Map

## 1. Application Shell (`frontend/src/App.tsx`)
- **3 Navigation Groups:**
  - `WORKSPACE`: Overview, Evaluate Invoice, Decision Intelligence, Evidence Explorer
  - `GOVERNANCE`: Audit Center, Policy Rules, Outcome Feedback
  - `AI ANALYTICS`: Model Performance
- **Workspace Filter Toggle (`All | Demo | Live`):** Isolates user-uploaded live evaluations from seeded demonstration scenarios via `workspace_type` query parameters on `/api/metrics` and `/api/decisions`.
- **Guided Demo Mode (`GuidedDemoDrawer.tsx`):** Non-blocking 7-step interactive walkthrough covering Clean Baseline Approval (`DEMO-001`), Zero Fabricated Evidence Guard (`TEST-1`), Cross-Document NLI Contradiction (`DEMO-003`), Hierarchical Evidence Graph, Controlled Self-Auditor Override, Audit Hash Chain Verification, and Outcome Feedback & Safety Gates.

## 2. Redesigned 8 Pages
1. **Overview (`OverviewPage.tsx`):** 4 top KPI cards, 2 Recharts distributions (Decision & Risk), searchable/filterable evaluation table.
2. **Evaluate Invoice (`NewDecisionPage.tsx`):** Categorized 5-role multi-document uploader (`invoice`, `purchase_order`, `delivery_receipt`, `inspection_report`, `vendor_record`), one-click `TEST-1` & 4-Doc Bundle sample triggers, honest 6-stage execution tracker, Sandbox fault-injection mode (blocked in production with HTTP `403`), and ephemeral What-If sensitivity simulator.
3. **Decision Intelligence (`DecisionIntelligencePage.tsx`):** Above-the-fold verdict hero, Provisional → Self-Audit → Final journey banner, and 5 structured sub-tabs (Summary & Rationale, Policy Rules, Contradictions & NLI, Risk & SHAP with non-causal disclosure, Self-Audit Checks & JSON).
4. **Evidence Explorer (`EvidenceExplorerPage.tsx`):** `@dagrejs/dagre` left-to-right hierarchical DAG layout (`Decision Path` default concise view, `Conflicts & Risks`, `Policy Dependencies`, `Full Graph`), custom typed React Flow nodes (`TrustChainNode`), connected ancestor/descendant lineage highlighting on click, node search, collapsible minimap, fullscreen toggle, SVG/JSON export, and right-hand Provenance Drawer with one-click SHA-256 copy controls.
5. **Audit Center (`AuditCenterPage.tsx`):** Schema `v2.0` + provenance hash verification banner, horizontal chained block preview, immutable audit ledger table with JSON & TXT exports.
6. **Policy Rules (`PolicyManagementPage.tsx`):** Versioned YAML policy cards with right slide-over editing drawer (`PUT /policies/{id}`).
7. **Outcome Feedback (`OutcomeFeedbackPage.tsx`):** Post-decision auditor feedback form (HTTP `409` duplicate prevention), error attribution ledger, and 5-gate validation recalibration console with Before/After chart.
8. **Model Performance (`ModelPerformancePage.tsx`):** 7-tab scientific console surfacing held-out metrics, matched coverage baselines, confidence calibration curves, 5-module ablation, fault-injection benchmark, external 3-way matching diagnostic + NLI benchmarks, and validation-gated feedback results.
