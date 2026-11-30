import { useRef, useState } from 'react';
import { type BenchResult, type BenchmarkReport, reportToCsv, runBenchmarkSuite } from '../../benchmark/suite';
import { download, fmtMs, manager, useManager } from '../hooks/store';

const SUITES: { id: BenchResult['suite']; label: string }[] = [
  { id: 'model', label: 'End-to-end model (CPU vs GPU, FP32/FP16/INT8, KV cache on/off)' },
  { id: 'matmul', label: 'Matrix multiplication kernels (naive vs tiled vs matvec, tile configs)' },
  { id: 'attention', label: 'Attention (CPU vs fused vs unfused GPU)' },
  { id: 'kernel-profile', label: 'Per-kernel decode profile (timestamp queries)' },
];

function Table({ rows }: { rows: BenchResult[] }) {
  return (
    <table className="data">
      <thead>
        <tr><th>Benchmark</th><th>Backend</th><th>Config</th><th>wall median</th><th>wall p95</th><th>GPU median</th><th>n</th><th>Derived</th></tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i}>
            <td>{r.name}</td>
            <td className={r.backend === 'webgpu' ? 'status-pass' : 'status-unsupported'}>{r.backend}</td>
            <td className="mono small">{String(r.params.engine ?? r.params.kernel ?? '')}{r.params.weights ? ` · ${r.params.weights}` : ''}</td>
            <td className="num">{r.wall.n ? fmtMs(r.wall.median) : '—'}</td>
            <td className="num">{r.wall.p95 !== null ? fmtMs(r.wall.p95) : '—'}</td>
            <td className="num">{r.gpu ? fmtMs(r.gpu.median) : '—'}</td>
            <td className="num">{r.gpu?.n ?? r.wall.n}</td>
            <td className="mono small">{Object.entries(r.derived ?? {}).map(([k, v]) => `${k}=${v.toFixed(2)}`).join(' ')}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function BenchmarkPage() {
  const s = useManager();
  const [quick, setQuick] = useState(true);
  const [selected, setSelected] = useState<Set<BenchResult['suite']>>(new Set(['model', 'matmul', 'attention', 'kernel-profile']));
  const [log, setLog] = useState<string[]>([]);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  async function run() {
    if (!s.model) return;
    setRunning(true);
    setError(null);
    setLog([]);
    setReport(null);
    abort.current = new AbortController();
    try {
      const rt = await manager.initGpu();
      const r = await runBenchmarkSuite(rt, s.model, { quick, suites: [...selected], signal: abort.current.signal, onProgress: (m) => setLog((l) => [...l, m]) });
      setReport(r);
      if (!rt) setError('WebGPU unavailable: only CPU benchmarks were run.');
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="page">
      <div className="card">
        <h2>Benchmark Lab <span className="sub">all figures measured live on this device; nothing is estimated</span></h2>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {SUITES.map((x) => (
            <label key={x.id} className="row small">
              <input type="checkbox" checked={selected.has(x.id)} onChange={(e) => setSelected((p) => { const n = new Set(p); if (e.target.checked) n.add(x.id); else n.delete(x.id); return n; })} />
              {x.label}
            </label>
          ))}
          <label className="row small muted">
            <input type="checkbox" checked={quick} onChange={(e) => setQuick(e.target.checked)} /> quick mode (fewer repetitions and configurations)
          </label>
        </div>
        <div className="row" style={{ marginTop: 12 }}>
          <button className="btn primary" disabled={running || !s.model} onClick={() => void run()} data-testid="run-bench">{running ? 'Running…' : 'Run benchmarks'}</button>
          <button className="btn danger" disabled={!running} onClick={() => abort.current?.abort()}>Stop</button>
          {report && (
            <>
              <button className="btn" onClick={() => download('iris-gpt-benchmark.json', JSON.stringify(report, null, 1), 'application/json')}>Export JSON</button>
              <button className="btn" onClick={() => download('iris-gpt-benchmark.csv', reportToCsv(report), 'text/csv')}>Export CSV</button>
            </>
          )}
        </div>
        <p className="faint small">
          Method: warm-up iterations are discarded; medians over repeated runs; p95 only with ≥ 20 samples. GPU time uses timestamp queries when available
          {manager.runtime?.has('timestamp-query') ? ' (available on this device)' : ' (NOT available here: only wall time is reported)'}. Expect the full run to take a few minutes.
        </p>
        {error && <div className="banner err">{error}</div>}
        {log.length > 0 && <pre className="log" data-testid="bench-log">{log.join('\n')}</pre>}
      </div>
      {report && (['model', 'matmul', 'attention', 'kernel-profile'] as const).map((suite) => {
        const rows = report.results.filter((r) => r.suite === suite);
        return rows.length ? (
          <div className="card" key={suite} data-testid={`bench-${suite}`}>
            <h2>{SUITES.find((x) => x.id === suite)!.label}</h2>
            <div style={{ overflow: 'auto' }}><Table rows={rows} /></div>
          </div>
        ) : null;
      })}
    </div>
  );
}
