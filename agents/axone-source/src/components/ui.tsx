"use client";

import type { ReactNode } from "react";
import { Loader2 } from "lucide-react";
import { FUNCTION_META, STATUS_META } from "./types";

export function Panel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`rounded-2xl border border-line bg-panel ${className}`}>{children}</section>;
}

export function Eyebrow({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <p className={`font-mono text-[10px] font-semibold tracking-[0.18em] text-muted uppercase ${className}`}>{children}</p>
  );
}

export function Bar({ value, color = "#c8f169", className = "" }: { value: number; color?: string; className?: string }) {
  return (
    <div className={`h-1.5 overflow-hidden rounded-full bg-white/[0.07] ${className}`}>
      <div
        className="h-full rounded-full transition-[width] duration-500"
        style={{ width: `${Math.max(0, Math.min(100, value * 100))}%`, background: color }}
      />
    </div>
  );
}

export function FunctionBadge({ code, withLabel = false }: { code: string; withLabel?: boolean }) {
  const meta = FUNCTION_META[code] ?? FUNCTION_META.T;
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 font-mono text-[10px] font-bold"
      style={{ color: meta.color, background: meta.soft }}
    >
      {code}
      {withLabel && <span className="font-sans font-semibold">{meta.label}</span>}
    </span>
  );
}

export function StatusPill({ status }: { status: string }) {
  const colors: Record<string, string> = {
    en_attente: "#f2c14e",
    en_cours: "#c8f169",
    pause: "#ff8a3d",
    termine: "#9aa18c",
    annule: "#777d6d",
    erreur: "#ff7a9e",
  };
  const color = colors[status] ?? "#9aa18c";
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-black/25 px-2 py-0.5 text-[11px] font-semibold text-cream/85">
      <span className={`h-1.5 w-1.5 rounded-full ${status === "en_cours" ? "animate-pulse-dot" : ""}`} style={{ background: color }} />
      {STATUS_META[status] ?? status}
    </span>
  );
}

export function Stat({ label, value, hint, accent }: { label: string; value: ReactNode; hint?: string; accent?: string }) {
  return (
    <div className="min-w-0">
      <Eyebrow>{label}</Eyebrow>
      <p className="mt-1 truncate text-xl font-semibold tracking-tight" style={accent ? { color: accent } : undefined}>
        {value}
      </p>
      {hint && <p className="mt-0.5 text-[11px] leading-snug text-muted">{hint}</p>}
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2">
      <Loader2 className="h-4 w-4 animate-spin" />
      {label}
    </span>
  );
}

export function Slider({
  label,
  value,
  display,
  min,
  max,
  step = 1,
  hint,
  onChange,
}: {
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step?: number;
  hint?: string;
  onChange: (value: number) => void;
}) {
  return (
    <label className="block">
      <span className="flex items-baseline justify-between gap-3">
        <span className="text-xs font-semibold text-cream/85">{label}</span>
        <span className="font-mono text-xs font-bold text-lime">{display}</span>
      </span>
      <input
        type="range"
        className="mt-2 w-full"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {hint && <span className="mt-1 block text-[11px] leading-snug text-muted">{hint}</span>}
    </label>
  );
}

export const inputClass =
  "w-full rounded-xl border border-line bg-black/25 px-3 py-2.5 text-sm text-cream placeholder:text-muted/60 outline-none transition focus:border-lime/60 focus:ring-2 focus:ring-lime/15";

export const primaryButton =
  "inline-flex items-center justify-center gap-2 rounded-xl bg-lime px-4 py-2.5 text-sm font-bold text-[#141a08] transition hover:bg-[#d8ff82] active:translate-y-px disabled:cursor-not-allowed disabled:opacity-45";

export const ghostButton =
  "inline-flex items-center justify-center gap-2 rounded-xl border border-line bg-white/[0.03] px-3.5 py-2.5 text-sm font-semibold text-cream/90 transition hover:border-cream/25 hover:bg-white/[0.06] active:translate-y-px disabled:cursor-not-allowed disabled:opacity-45";
