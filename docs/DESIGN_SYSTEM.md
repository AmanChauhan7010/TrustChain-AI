# TrustChain AI — Enterprise Design System (White-First SaaS)

## 1. Visual Philosophy & Surface Hierarchy
TrustChain AI uses a **white-first, high-contrast enterprise SaaS design language** engineered for compliance officers, financial controllers, and audit engineers:

| Token Role | Hex Value | Usage |
| :--- | :--- | :--- |
| Canvas Background | `#F8FAFC` | Application viewport background |
| Primary Card Surface | `#FFFFFF` | Cards, sidebar, sticky top bar, tables, graph nodes |
| Subtle Muted Surface | `#F1F5F9` | Segmented tab rails, table headers, input backgrounds |
| Hairline Border | `#E2E8F0` | 1px card, table, and navigation dividers |
| Primary Text | `#0F172A` | Headings, KPI figures, table primary cells |
| Secondary Text | `#475569` | Descriptions, policy explanations, rationales |
| Muted Label | `#64748B` | Micro-labels, axis ticks, hash previews |
| Brand Primary | `#2563EB` | Primary CTAs, active nav pills, trace links |
| AI Accent | `#4F46E5` | Self-audit badges, Guided Demo chrome, ML indicators |

## 2. Semantic Decision & Verification Badges
- **APPROVE / PASS / Independently Verified:** `#ECFDF5` fill, `#15803D` text, `#BBF7D0` border
- **REJECT / FAIL / CRITICAL:** `#FEF2F2` fill, `#B91C1C` text, `#FECACA` border
- **MANUAL_REVIEW / UNKNOWN / Extracted Claim:** `#FFFBEB` fill, `#B45309` text, `#FDE68A` border
- **NOT_APPLICABLE / Pending:** `#F1F5F9` fill, `#64748B` text, `#E2E8F0` border

## 3. Typography & Numeric Discipline
- **UI Sans:** `Inter, Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, sans-serif`
- **Tabular Numerals:** `.tabular-nums` applied to KPI counters, probabilities, risk percentages, currency amounts, and table columns.
- **Monospace Provenance:** `.font-mono-code` applied strictly to decision IDs, policy versions, and SHA-256 hashes.

## 4. Layout & Responsive Breakpoints
- Desktop (`1440px` / `1280px`): Persistent `248px` left sidebar + max-`1440px` main canvas + sticky `56px` utility topbar.
- Mobile (`390px`): Sidebar collapses to hamburger drawer; KPI grids stack cleanly to `1` column; data tables wrap inside `overflow-x-auto` containers without page-level horizontal scroll.
