import React, { useEffect, useState } from "react";
import { CheckCircle2, Edit3, ShieldCheck, X } from "lucide-react";
import { api } from "../api";
import { SectionCard, SeverityBadge } from "../components/Badges";
import type { PolicyRule } from "../types";

export const PolicyManagementPage: React.FC = () => {
  const [version, setVersion] = useState("1.0.0");
  const [rules, setRules] = useState<PolicyRule[]>([]);
  const [editing, setEditing] = useState<PolicyRule | null>(null);
  const [editThreshold, setEditThreshold] = useState("");
  const [editActive, setEditActive] = useState(true);
  const [editHardBlock, setEditHardBlock] = useState(false);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const load = async () => {
    const res = await api.getPolicies();
    setVersion(res.config_version);
    setRules(res.policies);
  };

  useEffect(() => {
    load();
  }, []);

  const openEditor = (p: PolicyRule) => {
    setEditing(p);
    const cond = p.condition || {};
    const num = cond.threshold ?? cond.max_relative_diff ?? cond.min_ratio ?? "";
    setEditThreshold(String(num));
    setEditActive(p.active);
    setEditHardBlock(p.is_hard_block);
  };

  const handleSave = async () => {
    if (!editing) return;
    setErrMsg(null);
    const cond = { ...editing.condition };
    if (editThreshold !== "") {
      const parsed = Number(editThreshold);
      if (Number.isNaN(parsed)) {
        setErrMsg("Threshold must be a valid number.");
        return;
      }
      if ("threshold" in cond) {
        if (parsed < 0) {
          setErrMsg("Numeric threshold must be >= 0.");
          return;
        }
        cond.threshold = parsed;
      } else if ("max_relative_diff" in cond) {
        if (parsed < 0 || parsed > 1) {
          setErrMsg("max_relative_diff must be between 0.0 and 1.0.");
          return;
        }
        cond.max_relative_diff = parsed;
      } else if ("min_ratio" in cond) {
        if (parsed < 0 || parsed > 1) {
          setErrMsg("min_ratio must be between 0.0 and 1.0.");
          return;
        }
        cond.min_ratio = parsed;
      }
    }
    setSaving(true);
    try {
      await api.updatePolicy(editing.policy_id, {
        active: editActive,
        is_hard_block: editHardBlock,
        condition: cond,
      });
      await load();
      setToast(`Updated ${editing.policy_id} in YAML registry cleanly.`);
      setEditing(null);
      setTimeout(() => setToast(null), 2500);
    } catch (e: unknown) {
      setErrMsg(e instanceof Error ? e.message : "Failed to update policy.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-[#E2E8F0] rounded-xl px-5 py-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <ShieldCheck className="w-5 h-5 text-[#2563EB]" />
          <div>
            <div className="text-sm font-semibold text-[#0F172A]">Active Policy Config v{version}</div>
            <div className="text-xs text-[#64748B]">
              {rules.filter((r) => r.active).length} active rules · Changes persist live with semantic version increments
            </div>
          </div>
        </div>
        {toast && (
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-[#ECFDF5] border border-[#BBF7D0] text-xs font-medium text-[#15803D]">
            <CheckCircle2 className="w-3.5 h-3.5" />
            <span>{toast}</span>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {rules.map((p) => (
          <SectionCard key={p.policy_id}>
            <div className="flex items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <span className="font-mono-code text-xs font-bold text-[#2563EB]">{p.policy_id}</span>
                  <span className="text-xs font-semibold text-[#0F172A]">{p.policy_name}</span>
                  <span className="text-[10px] font-mono-code text-[#64748B]">v{p.version}</span>
                </div>
                <p className="text-xs text-[#475569]">{p.explanation}</p>
              </div>
              <button
                type="button"
                onClick={() => openEditor(p)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] hover:bg-slate-100 text-xs font-medium text-[#0F172A] shrink-0"
              >
                <Edit3 className="w-3 h-3" />
                <span>Edit</span>
              </button>
            </div>

            <div className="mt-3 pt-3 border-t border-[#F1F5F9] flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="flex items-center gap-2">
                <SeverityBadge severity={p.severity} />
                <span
                  className={`px-2 py-0.5 rounded font-medium ${
                    p.active ? "bg-[#ECFDF5] text-[#15803D]" : "bg-slate-100 text-[#64748B]"
                  }`}
                >
                  {p.active ? "Enabled" : "Disabled"}
                </span>
                <span className="px-2 py-0.5 rounded bg-slate-100 text-[#475569]">
                  {p.is_hard_block ? "Hard Reject" : "Manual Escalation"}
                </span>
              </div>
              <span className="font-mono-code text-[#64748B]">
                Action: {p.recommended_action}
              </span>
            </div>
          </SectionCard>
        ))}
      </div>

      {/* Right Slide-Over Policy Edit Drawer */}
      {editing && (
        <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/30 backdrop-blur-xs">
          <div className="w-full max-w-md bg-white h-full border-l border-[#E2E8F0] p-6 flex flex-col justify-between shadow-2xl">
            <div className="space-y-5">
              <div className="flex items-center justify-between border-b border-[#E2E8F0] pb-4">
                <div>
                  <div className="text-xs font-mono-code font-bold text-[#2563EB]">{editing.policy_id}</div>
                  <h3 className="text-base font-bold text-[#0F172A]">{editing.policy_name}</h3>
                </div>
                <button
                  type="button"
                  onClick={() => setEditing(null)}
                  className="p-1.5 rounded-lg text-[#64748B] hover:bg-slate-100"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <p className="text-xs text-[#475569]">{editing.explanation}</p>
              {errMsg && (
                <div className="p-2.5 rounded-lg bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#B91C1C]">
                  {errMsg}
                </div>
              )}

              <div className="space-y-4 text-xs">
                {"threshold" in editing.condition ||
                "max_relative_diff" in editing.condition ||
                "min_ratio" in editing.condition ? (
                  <label className="block space-y-1">
                    <span className="font-semibold text-[#0F172A]">Numeric Threshold / Tolerance</span>
                    <input
                      type="number"
                      step="0.01"
                      value={editThreshold}
                      onChange={(e) => setEditThreshold(e.target.value)}
                      className="w-full px-3 py-2 border border-[#E2E8F0] rounded-lg bg-[#F8FAFC]"
                    />
                  </label>
                ) : null}

                <label className="flex items-center gap-2.5 p-3 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={editActive}
                    onChange={(e) => setEditActive(e.target.checked)}
                  />
                  <span className="font-semibold text-[#0F172A]">Rule Active in Production Evaluation</span>
                </label>

                <label className="flex items-center gap-2.5 p-3 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={editHardBlock}
                    onChange={(e) => setEditHardBlock(e.target.checked)}
                  />
                  <span className="font-semibold text-[#0F172A]">Hard-Blocking Reject on Failure</span>
                </label>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2 pt-4 border-t border-[#E2E8F0]">
              <button
                type="button"
                onClick={() => setEditing(null)}
                className="px-4 py-2 rounded-lg border border-[#E2E8F0] text-xs font-semibold text-[#475569]"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={handleSave}
                className="px-4 py-2 rounded-lg bg-[#2563EB] hover:bg-blue-700 text-white text-xs font-semibold"
              >
                {saving ? "Saving..." : "Save Policy Update"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
