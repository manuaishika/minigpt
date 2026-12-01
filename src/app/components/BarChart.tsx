/** Horizontal bar chart (CSS only) for comparing a handful of measured values. */
export function BarChart({ rows, unit, format = (v) => v.toFixed(1) }: { rows: { label: string; value: number; tone?: 'cpu' | 'gpu' | 'best'; note?: string }[]; unit: string; format?: (v: number) => string }) {
  const max = Math.max(...rows.map((r) => r.value), 1e-9);
  const color = (t?: string) => (t === 'cpu' ? 'var(--warn)' : t === 'best' ? 'var(--ok)' : 'var(--accent)');
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {rows.map((r) => (
        <div key={r.label} title={r.note}>
          <div className="row small" style={{ justifyContent: 'space-between', marginBottom: 4, flexWrap: 'nowrap' }}>
            <span style={{ color: 'var(--text-2)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{r.label}</span>
            <span className="mono">{format(r.value)} <span className="faint">{unit}</span></span>
          </div>
          <div style={{ height: 8, background: 'var(--surface-3)', borderRadius: 4, overflow: 'hidden' }}>
            <div style={{ width: `${Math.max(0.5, (100 * r.value) / max)}%`, height: '100%', background: color(r.tone), opacity: 0.9 }} />
          </div>
        </div>
      ))}
    </div>
  );
}
