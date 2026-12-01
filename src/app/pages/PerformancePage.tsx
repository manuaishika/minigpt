import { useState } from 'react';
import { GpuEngine, type KernelTiming } from '../../gpu/model/gpuEngine';
import { Stat } from '../components/Stat';
import { fmtBytes, fmtMs, manager, useManager, useStatsHistory } from '../hooks/store';

interface ProfileResult {
  categories: { category: string; ms: number }[];
  kernels: KernelTiming[];
  totalMs: number;
  steps: number;
}

export function PerformancePage() {
  const s = useManager();
  const history = useStatsHistory();
  const last = history[0];
  const mem = s.engine?.memory();
  const [profile, setProfile] = useState<ProfileResult | null>(null);
  const [profErr, setProfErr] = useState<string | null>(null);
  const [profiling, setProfiling] = useState(false);
  const canProfile = s.backend === 'webgpu' && !!manager.runtime?.has('timestamp-query');

  async function runProfile() {
    if (!s.model || !manager.runtime) return;
    setProfiling(true);
    setProfErr(null);
    const opts = s.engine instanceof GpuEngine ? s.engine.options : {};
    let e: GpuEngine | null = null;
    try {
      e = await GpuEngine.create(manager.runtime, s.model, { ...opts, profileKernels: true });
      await e.forward(Array.from({ length: 64 }, (_, i) => (i * 13) % s.model!.config.vocabSize), { kind: 'argmax' });
      const steps = 8;
      const acc = new Map<string, KernelTiming>();
      for (let i = 0; i < steps + 2; i++) {
        await e.forward([i + 1], { kind: 'argmax' });
        if (i < 2) continue;
        for (const t of e.lastKernelTimings) {
          const prev = acc.get(t.label);
          acc.set(t.label, { ...t, ms: (prev?.ms ?? 0) + t.ms / steps });
        }
      }
      const kernels = [...acc.values()];
      const byCat = new Map<string, number>();
      for (const k of kernels) byCat.set(k.category, (byCat.get(k.category) ?? 0) + k.ms);
      setProfile({
        kernels: kernels.sort((a, b) => b.ms - a.ms),
        categories: [...byCat].map(([category, ms]) => ({ category, ms })).sort((a, b) => b.ms - a.ms),
        totalMs: kernels.reduce((x, k) => x + k.ms, 0),
        steps,
      });
    } catch (err) {
      setProfErr((err as Error).message);
    } finally {
      e?.dispose();
      setProfiling(false);
    }
  }

  const maxCat = Math.max(...(profile?.categories.map((c) => c.ms) ?? [1]));
  return (
    <div className="page">
      <section>
        <div className="eyebrow">Performance</div>
        <h1 className="display">Where the <i>milliseconds</i> go.</h1>
        <p className="lede">Live measurements from your last generation, the GPU memory the engine allocated, and a per-dispatch timestamp profile of a single decode step.</p>
      </section>
      <div className="banner info small">
        Figures below are measured on this machine during your last generation. “GPU time” comes from WebGPU timestamp queries and is only shown when the device
        supports them; wall-clock figures include JavaScript, command submission and readback and are never presented as pure GPU time.
      </div>
      <div className="grid cols-4" data-testid="perf-stats">
        <Stat label="Decode throughput" value={last ? last.decodeTokensPerSecond.toFixed(1) : '—'} unit="tok/s" hint="tokens after the first / decode wall time" />
        <Stat label="Time to first token" value={last ? fmtMs(last.timeToFirstTokenMs) : '—'} hint="tokenise + prefill + first sample" />
        <Stat label="Prefill" value={last ? fmtMs(last.prefillMs) : '—'} hint={last ? `${last.prefillTokens} tokens (${last.reusedTokens} reused from cache)` : ''} />
        <Stat label="Decode duration" value={last ? fmtMs(last.decodeMs) : '—'} hint={last ? `${last.generatedTokens} tokens generated` : ''} />
        <Stat label="GPU execution time" value={last?.gpuMs !== undefined ? fmtMs(last.gpuMs) : '—'} hint={last && last.gpuMs === undefined ? 'unavailable (CPU backend or no timestamp-query)' : 'sum of timestamp-query intervals'} />
        <Stat label="Engine memory" value={mem ? fmtBytes(mem.totalBytes) : '—'} hint={mem?.budgetBytes ? `budget ${fmtBytes(mem.budgetBytes)}` : ''} />
        <Stat label="KV-cache memory" value={mem ? fmtBytes(mem.kvCacheBytes) : '—'} hint={s.model ? `2 × ${s.model.config.nLayers} layers × ${s.model.config.contextLength} pos × ${s.model.config.dModel} × 4 B` : ''} />
        <Stat label="Weights" value={mem ? fmtBytes(mem.weightsBytes) : '—'} hint={s.engine?.description} />
      </div>

      {mem && (
        <div className="card">
          <h2>Memory allocation <span className="sub">{s.backend === 'webgpu' ? 'GPU buffers tracked by the memory manager' : 'CPU typed arrays'}</span></h2>
          {(
            [
              ['weights', mem.weightsBytes],
              ['activations + uniforms', mem.activationsBytes],
              ['KV cache', mem.kvCacheBytes],
              ['scratch + staging', mem.scratchBytes],
            ] as const
          ).map(([k, v]) => (
            <div key={k} className="row" style={{ marginBottom: 8 }}>
              <span style={{ width: 170 }} className="small muted">{k}</span>
              <div className="bar grow"><div style={{ width: `${(100 * v) / Math.max(1, mem.totalBytes)}%` }} /></div>
              <span className="mono small" style={{ width: 90, textAlign: 'right' }}>{fmtBytes(v)}</span>
            </div>
          ))}
        </div>
      )}

      <div className="card">
        <h2>Per-kernel GPU profile <span className="sub">one decode step at position ~64, averaged over 8 steps</span></h2>
        <div className="row">
          <button className="btn primary" disabled={!canProfile || profiling} onClick={() => void runProfile()} data-testid="run-profile">
            {profiling ? 'Profiling…' : 'Profile decode step'}
          </button>
          {!canProfile && <span className="small muted">Requires the WebGPU backend with the timestamp-query feature.</span>}
        </div>
        {profErr && <div className="banner err" style={{ marginTop: 10 }}>{profErr}</div>}
        {profile && (
          <>
            <p className="small muted">
              Sum of per-dispatch GPU time: <b>{fmtMs(profile.totalMs)}</b> per token. Each dispatch runs in its own compute pass for measurement, which adds overhead;
              Chrome also quantises timestamps (100 µs) unless started with <code>--enable-webgpu-developer-features</code>.
            </p>
            {profile.categories.map((c) => (
              <div key={c.category} className="row" style={{ marginBottom: 6 }}>
                <span style={{ width: 170 }} className="small mono">{c.category}</span>
                <div className="bar grow"><div style={{ width: `${(100 * c.ms) / maxCat}%` }} /></div>
                <span className="mono small" style={{ width: 90, textAlign: 'right' }}>{fmtMs(c.ms)}</span>
              </div>
            ))}
            <details style={{ marginTop: 10 }}>
              <summary className="small muted">All {profile.kernels.length} dispatches</summary>
              <table className="data"><thead><tr><th>Dispatch</th><th>Category</th><th>GPU ms</th></tr></thead>
                <tbody>{profile.kernels.map((k) => <tr key={k.label}><td className="mono">{k.label}</td><td>{k.category}</td><td className="num">{k.ms.toFixed(4)}</td></tr>)}</tbody>
              </table>
            </details>
          </>
        )}
      </div>

      <div className="card">
        <h2>Generation history</h2>
        {history.length === 0 ? (
          <div className="muted small">No generations yet. Use the Playground.</div>
        ) : (
          <table className="data">
            <thead><tr><th>Time</th><th>Backend</th><th>Prompt</th><th>Gen</th><th>tok/s</th><th>TTFT</th><th>Prefill</th><th>Decode</th><th>GPU</th><th>Stop</th></tr></thead>
            <tbody>
              {history.map((h) => (
                <tr key={h.at}>
                  <td className="mono small">{h.at.slice(11, 19)}</td>
                  <td className="small">{h.backend.split(' (')[0]}</td>
                  <td className="num">{h.promptTokens}</td>
                  <td className="num">{h.generatedTokens}</td>
                  <td className="num">{h.decodeTokensPerSecond.toFixed(1)}</td>
                  <td className="num">{fmtMs(h.timeToFirstTokenMs)}</td>
                  <td className="num">{fmtMs(h.prefillMs)}</td>
                  <td className="num">{fmtMs(h.decodeMs)}</td>
                  <td className="num">{fmtMs(h.gpuMs)}</td>
                  <td className="small">{h.stopReason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
