import type { ReactNode } from "react";

export const cx = (...parts: (string | false | undefined | null)[]) => parts.filter(Boolean).join(" ");

export function Card({ title, actions, children, className }: {
  title?: string; actions?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={cx("glass rounded-2xl border border-line p-4 sm:p-5", className)}>
      {(title || actions) && (
        <header className="mb-3 flex flex-wrap items-center justify-between gap-2">
          {title && <h2 className="text-sm font-semibold tracking-tight text-ink">{title}</h2>}
          {actions}
        </header>
      )}
      {children}
    </section>
  );
}

export function Badge({ tone = "neutral", children }: {
  tone?: "ok" | "warn" | "bad" | "info" | "neutral"; children: ReactNode;
}) {
  const tones: Record<string, string> = {
    ok: "bg-emerald-50 text-emerald-700 ring-emerald-200",
    warn: "bg-amber-50 text-amber-700 ring-amber-200",
    bad: "bg-red-50 text-red-700 ring-red-200",
    info: "bg-indigo-50 text-indigo-700 ring-indigo-200",
    neutral: "bg-slate-100 text-slate-600 ring-slate-200",
  };
  return (
    <span className={cx("inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1", tones[tone])}>
      {children}
    </span>
  );
}

export function Button({ children, onClick, disabled, variant = "primary", type = "button" }: {
  children: ReactNode; onClick?: () => void; disabled?: boolean; variant?: "primary" | "ghost"; type?: "button" | "submit";
}) {
  const styles =
    variant === "primary"
      ? "brand-gradient text-white shadow-sm hover:opacity-95"
      : "bg-white text-ink ring-1 ring-line hover:bg-slate-50";
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={cx("min-h-11 rounded-xl px-4 text-sm font-medium transition disabled:opacity-50", styles)}
    >
      {children}
    </button>
  );
}

export function Slider({ label, value, min, max, step = 1, onChange, hint }: {
  label: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; hint?: string;
}) {
  return (
    <label className="block">
      <div className="mb-1 flex items-center justify-between text-sm">
        <span className="font-medium text-ink">{label}</span>
        <span className="tabular-nums text-accent font-semibold">{value}</span>
      </div>
      <input
        type="range"
        className="h-11 w-full"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {hint && <p className="text-xs text-muted">{hint}</p>}
    </label>
  );
}

/** Radial gauge for 0..1 KPIs (or 0..max for latency). */
export function Gauge({ label, value, max = 1, format, tone = "info" }: {
  label: string; value: number | null | undefined; max?: number; format?: (v: number) => string;
  tone?: "ok" | "warn" | "bad" | "info";
}) {
  const v = value ?? 0;
  const pct = Math.max(0, Math.min(1, v / max));
  const stroke = { ok: "#059669", warn: "#d97706", bad: "#dc2626", info: "#4f46e5" }[tone];
  const r = 36;
  const c = 2 * Math.PI * r;
  return (
    <div className="flex flex-col items-center gap-1">
      <svg viewBox="0 0 100 100" className="h-24 w-24 sm:h-28 sm:w-28" role="img" aria-label={`${label} ${value ?? "n/a"}`}>
        <circle cx="50" cy="50" r={r} fill="none" stroke="#e2e8f0" strokeWidth="10" />
        <circle
          cx="50" cy="50" r={r} fill="none" stroke={stroke} strokeWidth="10" strokeLinecap="round"
          strokeDasharray={`${c * pct} ${c}`} transform="rotate(-90 50 50)"
        />
        <text x="50" y="54" textAnchor="middle" className="fill-ink text-[15px] font-semibold">
          {value == null ? "n/a" : format ? format(v) : v.toFixed(2)}
        </text>
      </svg>
      <span className="text-center text-xs text-muted">{label}</span>
    </div>
  );
}
