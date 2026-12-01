import { fmtBytes, useManager, useStatsHistory, useTranscript } from '../hooks/store';

/** Always-visible strip of live engine telemetry. Every value is measured; unknown values show "—". */
export function Telemetry() {
  const s = useManager();
  const t = useTranscript();
  const last = useStatsHistory()[0];
  const ev = t.events;
  const recent = ev.slice(-16).slice(1);
  const liveTps = recent.length >= 3 ? 1000 / (recent.reduce((a, e) => a + e.wallMs, 0) / recent.length) : last?.decodeTokensPerSecond;
  const gpuPer = ev.length && ev.at(-1)!.gpuMs !== undefined ? ev.at(-1)!.gpuMs : last?.gpuMs !== undefined && last.generatedTokens ? last.gpuMs / last.generatedTokens : undefined;
  const ctx = s.model?.config.contextLength ?? 0;
  const pos = s.engine?.position ?? 0;
  const mem = s.engine?.memory();
  const tune =
    s.tuningStatus === 'running' ? `tuning ${Math.round((s.tuningProgress ?? 0) * 100)}%` : s.tuningStatus === 'measured' ? 'autotuned' : s.tuningStatus === 'cached' ? 'autotuned (cached)' : s.tuningStatus === 'defaults' ? 'defaults' : s.tuningStatus === 'failed' ? 'defaults (tune failed)' : 'manual';
  return (
    <div className="telemetry" data-testid="telemetry">
      <div className="tele"><div className="k">Device</div><div className="v">{s.backend === 'webgpu' ? `${s.capability?.adapter?.vendor} ${s.capability?.adapter?.architecture}` : s.backend === 'cpu' ? 'CPU (TypeScript)' : '—'}</div></div>
      <div className="tele"><div className="k">Model</div><div className="v">{s.model ? <><b>{s.model.manifest.name}</b> · {(s.model.manifest.parameterCount / 1e6).toFixed(2)}M</> : '—'}</div></div>
      <div className="tele"><div className="k">Decode</div><div className="v"><b>{liveTps ? liveTps.toFixed(1) : '—'}</b> tok/s</div></div>
      <div className="tele"><div className="k">GPU / token</div><div className="v"><b>{gpuPer !== undefined ? gpuPer.toFixed(2) : '—'}</b> ms</div></div>
      <div className="tele"><div className="k">KV cache</div><div className="v"><b>{pos}</b>/{ctx || '—'}<span className="meter"><span style={{ width: `${ctx ? (100 * pos) / ctx : 0}%` }} /></span></div></div>
      <div className="tele"><div className="k">Memory</div><div className="v">{mem ? fmtBytes(mem.totalBytes) : '—'}</div></div>
      <div className="tele"><div className="k">Weights</div><div className="v">{s.engine ? (s.backend === 'webgpu' ? (s.engine.description.match(/\((\w+) weights/)?.[1] ?? '—') : 'f32') : '—'}</div></div>
      <div className="tele"><div className="k">Kernels</div><div className="v" data-testid="tuning-status">{s.backend === 'webgpu' ? tune : '—'}</div></div>
    </div>
  );
}
