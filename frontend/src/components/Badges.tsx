import React from "react";
import type { DecisionType, PolicyStatus } from "../types";

export const DecisionBadge: React.FC<{ decision: DecisionType | string; size?: "sm" | "lg" }> = ({
  decision,
  size = "sm",
}) => {
  const styles: Record<string, string> = {
    APPROVE: "bg-[#ECFDF5] text-[#15803D] border-[#BBF7D0]",
    REJECT: "bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]",
    MANUAL_REVIEW: "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]",
  };
  const dot: Record<string, string> = {
    APPROVE: "bg-[#16A34A]",
    REJECT: "bg-[#DC2626]",
    MANUAL_REVIEW: "bg-[#D97706]",
  };
  const pad = size === "lg" ? "px-3.5 py-1.5 text-sm font-semibold" : "px-2.5 py-0.5 text-xs font-semibold";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border tracking-tight ${pad} ${
        styles[decision] || "bg-slate-100 text-slate-700 border-slate-200"
      }`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${dot[decision] || "bg-slate-400"}`} />
      <span>{decision}</span>
    </span>
  );
};

export const PolicyStatusBadge: React.FC<{ status: PolicyStatus | string }> = ({ status }) => {
  const styles: Record<string, string> = {
    PASS: "bg-[#ECFDF5] text-[#15803D] border-[#BBF7D0]",
    FAIL: "bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]",
    UNKNOWN: "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]",
    NOT_APPLICABLE: "bg-slate-100 text-slate-600 border-slate-200",
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-semibold border ${
        styles[status] || "bg-slate-100 text-slate-700 border-slate-200"
      }`}
    >
      {status}
    </span>
  );
};

export const SeverityBadge: React.FC<{ severity: string }> = ({ severity }) => {
  const s = (severity || "").toUpperCase();
  const cls =
    s === "CRITICAL"
      ? "bg-[#FEF2F2] text-[#B91C1C] border-[#FECACA]"
      : s === "HIGH"
      ? "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]"
      : s === "MEDIUM"
      ? "bg-blue-50 text-blue-700 border-blue-200"
      : "bg-slate-100 text-slate-600 border-slate-200";
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold border ${cls}`}>
      {s || "INFO"}
    </span>
  );
};

export const OriginBadge: React.FC<{ origin?: string; verificationStatus?: string }> = ({
  origin,
  verificationStatus,
}) => {
  const o = (origin || "").toUpperCase();
  const isVerified = o === "INDEPENDENTLY_VERIFIED" || verificationStatus === "VERIFIED";
  const cls = isVerified
    ? "bg-[#ECFDF5] text-[#15803D] border-[#BBF7D0]"
    : "bg-[#FFFBEB] text-[#B45309] border-[#FDE68A]";
  const label = isVerified ? "Independently Verified" : o === "EXTRACTED_CLAIM" ? "Extracted Claim" : verificationStatus || "Unverified";
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium border ${cls}`}>
      {label}
    </span>
  );
};

export const KpiCard: React.FC<{
  label: string;
  value: string | number;
  sublabel?: string;
  accent?: "default" | "green" | "red" | "amber" | "blue" | "indigo";
  icon?: React.ReactNode;
}> = ({ label, value, sublabel, accent = "default", icon }) => {
  const iconBg: Record<string, string> = {
    default: "bg-slate-100 text-slate-600",
    green: "bg-[#ECFDF5] text-[#16A34A]",
    red: "bg-[#FEF2F2] text-[#DC2626]",
    amber: "bg-[#FFFBEB] text-[#D97706]",
    blue: "bg-blue-50 text-[#2563EB]",
    indigo: "bg-indigo-50 text-[#4F46E5]",
  };
  return (
    <div className="bg-white border border-[#E2E8F0] rounded-xl p-4 shadow-[0_1px_2px_rgba(15,23,42,0.04)] hover:shadow-[0_4px_12px_rgba(15,23,42,0.06)] transition-shadow">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">{label}</span>
        {icon && (
          <span className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 ${iconBg[accent]}`}>
            {icon}
          </span>
        )}
      </div>
      <div className="mt-2.5 text-2xl font-bold tracking-tight text-[#0F172A] tabular-nums">{value}</div>
      {sublabel && <div className="mt-1 text-xs text-[#64748B] leading-snug">{sublabel}</div>}
    </div>
  );
};

export const SectionCard: React.FC<{
  title?: string;
  subtitle?: string;
  rightAction?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}> = ({ title, subtitle, rightAction, children, className = "" }) => (
  <section
    className={`bg-white border border-[#E2E8F0] rounded-xl shadow-[0_1px_2px_rgba(15,23,42,0.04)] ${className}`}
  >
    {(title || rightAction) && (
      <div className="px-5 py-4 border-b border-[#E2E8F0] flex flex-wrap items-center justify-between gap-3">
        <div>
          {title && <h2 className="text-sm font-semibold text-[#0F172A] tracking-tight">{title}</h2>}
          {subtitle && <p className="text-xs text-[#64748B] mt-0.5">{subtitle}</p>}
        </div>
        {rightAction && <div className="flex items-center gap-2">{rightAction}</div>}
      </div>
    )}
    <div className="p-5">{children}</div>
  </section>
);
