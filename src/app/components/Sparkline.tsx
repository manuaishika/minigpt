/** Minimal SVG line chart for live series (no chart library). */
export interface Series {
  values: (number | undefined)[];
  color: string;
  label: string;
  fill?: boolean;
}

export function Sparkline({ series, height = 64, max, highlight, format = (v: number) => v.toFixed(1) }: {
  series: Series[];
  height?: number;
  max?: number;
  highlight?: number | null;
  format?: (v: number) => string;
}) {
  const W = 300;
  const n = Math.max(2, ...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== undefined && Number.isFinite(v)));
  const top = max ?? (all.length ? Math.max(...all) * 1.12 : 1);
  const x = (i: number) => (i / (n - 1)) * W;
  const y = (v: number) => height - 2 - (Math.min(v, top) / (top || 1)) * (height - 6);
  const last = series.map((s) => [...s.values].reverse().find((v) => v !== undefined));
  return (
    <div>
      <svg className="spark" viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" height={height}>
        {[0.25, 0.5, 0.75].map((f) => (
          <line key={f} x1={0} x2={W} y1={height * f} y2={height * f} stroke="rgba(255,255,255,0.05)" />
        ))}
        {highlight !== null && highlight !== undefined && <line x1={x(highlight)} x2={x(highlight)} y1={0} y2={height} stroke="rgba(157,180,255,0.5)" />}
        {series.map((s) => {
          const pts = s.values.map((v, i) => (v === undefined ? null : `${x(i).toFixed(1)},${y(v).toFixed(1)}`)).filter(Boolean) as string[];
          if (pts.length < 2) return null;
          return (
            <g key={s.label}>
              {s.fill && <polygon points={`${pts[0].split(',')[0]},${height} ${pts.join(' ')} ${pts[pts.length - 1].split(',')[0]},${height}`} fill={s.color} opacity={0.1} />}
              <polyline points={pts.join(' ')} fill="none" stroke={s.color} strokeWidth={1.4} vectorEffect="non-scaling-stroke" />
            </g>
          );
        })}
      </svg>
      <div className="row small" style={{ gap: 14, marginTop: 4 }}>
        {series.map((s, i) => (
          <span key={s.label} className="faint" style={{ fontFamily: 'var(--mono)', fontSize: 11 }}>
            <span style={{ display: 'inline-block', width: 8, height: 2, background: s.color, verticalAlign: 'middle', marginRight: 5 }} />
            {s.label} {last[i] !== undefined ? <span style={{ color: 'var(--text-2)' }}>{format(last[i]!)}</span> : '—'}
          </span>
        ))}
      </div>
    </div>
  );
}
