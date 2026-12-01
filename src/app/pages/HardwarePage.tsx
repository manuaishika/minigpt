import { useState } from 'react';
import { OPTIONAL_FEATURES } from '../../gpu/runtime/gpuRuntime';
import { SELF_TESTS, type SelfTestResult, runSelfTests } from '../../gpu/selftest/gpuSelfTest';
import { download, fmtBytes, manager, useManager } from '../hooks/store';

export function HardwarePage() {
  const s = useManager();
  const cap = s.capability;
  const [results, setResults] = useState<SelfTestResult[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function selfTest() {
    setError(null);
    setResults([]);
    setRunning(true);
    try {
      const rt = await manager.initGpu();
      if (!rt) throw new Error(`WebGPU unavailable: ${manager.state.capability?.reason}`);
      await runSelfTests(rt, { baseUrl: './', onResult: (r) => setResults((x) => [...x, r]) });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  }

  const passed = results.filter((r) => r.status === 'pass').length;
  const failed = results.filter((r) => r.status === 'fail').length;
  const unsupported = results.filter((r) => r.status === 'unsupported').length;

  return (
    <div className="page">
      <section>
        <div className="eyebrow">Hardware</div>
        <h1 className="display">The adapter, its limits, and a <i>proof</i> it computes correctly.</h1>
        <p className="lede">Capabilities are queried at runtime, never hard-coded. The self-test runs every kernel and the full model on this GPU and compares against CPU / NumPy references.</p>
      </section>
      <div className="grid cols-2">
        <div className="card">
          <h2>GPU adapter</h2>
          {!cap && <div className="muted">Initialising…</div>}
          {cap && !cap.available && (
            <div className="banner err" data-testid="webgpu-unavailable">
              WebGPU is not available: {cap.reason}
            </div>
          )}
          {cap?.adapter && (
            <dl className="kv" data-testid="adapter-info">
              <dt>Vendor</dt><dd>{cap.adapter.vendor}</dd>
              <dt>Architecture</dt><dd>{cap.adapter.architecture}</dd>
              <dt>Device</dt><dd>{cap.adapter.device}</dd>
              <dt>Description</dt><dd>{cap.adapter.description}</dd>
              <dt>Fallback adapter</dt><dd>{String(cap.adapter.isFallbackAdapter)}{cap.adapter.isFallbackAdapter ? ' (software / reduced-capability adapter)' : ''}</dd>
              <dt>Subgroup size</dt><dd>{cap.adapter.subgroupMinSize !== undefined ? `${cap.adapter.subgroupMinSize}–${cap.adapter.subgroupMaxSize}` : 'n/a'}</dd>
              <dt>Browser</dt><dd>{cap.userAgent}</dd>
            </dl>
          )}
          <p className="faint small">
            Values come from <code>GPUAdapter.info</code> and <code>device.limits</code> at runtime. Browsers may hide some adapter details for privacy.
            The graphics backend (e.g. Direct3D 12 on Windows) is not exposed to web pages; see <code>chrome://gpu</code>.
          </p>
        </div>
        <div className="card">
          <h2>Engine status</h2>
          <dl className="kv">
            <dt>Status</dt><dd data-testid="engine-status">{s.status}</dd>
            <dt>Executing on</dt><dd data-testid="executing-on">{s.backend === 'webgpu' ? 'GPU (WebGPU compute shaders)' : s.backend === 'cpu' ? 'CPU (TypeScript reference)' : '—'}</dd>
            <dt>CPU fallback</dt><dd>{s.fallbackReason ? `ACTIVE — ${s.fallbackReason}` : s.backend === 'cpu' ? 'CPU selected manually' : 'not active'}</dd>
            <dt>Engine</dt><dd>{s.engine?.description ?? '—'}</dd>
            <dt>Device losses</dt><dd>{s.deviceLostCount}</dd>
          </dl>
          <h2 style={{ marginTop: 14 }}>Optional features</h2>
          <div className="chips">
            {OPTIONAL_FEATURES.map((f) => (
              <span key={f} className={`chip ${cap?.enabledFeatures.includes(f) ? 'on' : ''}`} title={cap?.adapterFeatures.includes(f) ? 'supported by adapter' : 'not supported by adapter'}>
                {cap?.enabledFeatures.includes(f) ? '✓' : '✗'} {f}
              </span>
            ))}
          </div>
          <p className="faint small">All features exposed by the adapter:</p>
          <div className="chips">{cap?.adapterFeatures.map((f) => <span key={f} className="chip">{f}</span>)}</div>
        </div>
      </div>

      <div className="grid cols-2">
        <div className="card">
          <h2>Device limits</h2>
          <table className="data">
            <tbody>
              {Object.entries(cap?.limits ?? {}).map(([k, v]) => (
                <tr key={k}><td>{k}</td><td className="num">{v >= 1 << 20 ? `${v.toLocaleString()} (${fmtBytes(v)})` : v.toLocaleString()}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="card">
          <h2>Runtime log</h2>
          <pre className="log" data-testid="runtime-log">{s.log.join('\n') || '—'}</pre>
        </div>
      </div>

      <div className="card">
        <h2>
          GPU numerical self-test <span className="sub">{SELF_TESTS.length} checks: every kernel and the full model vs CPU / NumPy references, on this GPU</span>
        </h2>
        <div className="row">
          <button className="btn primary" onClick={() => void selfTest()} disabled={running} data-testid="run-selftest">
            {running ? `Running… ${results.length}/${SELF_TESTS.length}` : 'Run GPU self-test'}
          </button>
          {results.length > 0 && (
            <>
              <span className="status-pass">{passed} passed</span>
              <span className="status-fail">{failed} failed</span>
              <span className="status-unsupported">{unsupported} unsupported</span>
              <button className="btn small" onClick={() => download('iris-gpt-selftest.json', JSON.stringify({ capability: cap, results }, null, 1), 'application/json')}>
                Export report (JSON)
              </button>
            </>
          )}
        </div>
        {error && <div className="banner err" style={{ marginTop: 10 }}>{error}</div>}
        {results.length > 0 && (
          <div style={{ maxHeight: 420, overflow: 'auto', marginTop: 12 }}>
            <table className="data" data-testid="selftest-results">
              <thead>
                <tr><th>Status</th><th>Check</th><th>Max |error|</th><th>Tolerance</th><th>Time</th><th>Details</th></tr>
              </thead>
              <tbody>
                {results.map((r) => (
                  <tr key={r.name}>
                    <td className={`status-${r.status}`}>{r.status}</td>
                    <td>{r.name}</td>
                    <td className="num">{r.maxError !== undefined ? r.maxError.toExponential(2) : '—'}</td>
                    <td className="mono small">{r.tolerance ?? ''}</td>
                    <td className="num">{r.ms.toFixed(0)} ms</td>
                    <td className="small muted">{r.details}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
