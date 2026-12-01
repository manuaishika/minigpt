import { useEffect, useState } from 'react';
import { kvCacheBytes } from '../../core/config/modelConfig';
import { loadModelFromFiles, loadModelFromUrl } from '../../core/model/modelFormat';
import { type GpuEngineOptions, OPTIMIZED_OPTIONS, estimateGpuMemory } from '../../gpu/model/gpuEngine';
import type { WeightFormat } from '../../gpu/pipelines/shaderTemplate';
import { type ModelEntry, fetchModelIndex, fmtBytes, manager, useManager } from '../hooks/store';

export function ModelsPage() {
  const s = useManager();
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [opts, setOpts] = useState<Partial<GpuEngineOptions>>({ ...manager.gpuOptions });
  const [prefer, setPrefer] = useState<'webgpu' | 'cpu'>(s.backend ?? 'webgpu');
  const [tune, setTune] = useState(manager.autotune);
  useEffect(() => {
    fetchModelIndex().then(setModels).catch((e) => setError(e.message));
  }, []);

  const caps = s.capability;
  const has = (f: string) => !!caps?.enabledFeatures.includes(f);
  const eff = { ...OPTIMIZED_OPTIONS, ...opts };

  async function wrap(fn: () => Promise<void>) {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const apply = () => wrap(async () => {
    manager.gpuOptions = opts;
    manager.autotune = tune;
    await manager.reload(prefer);
  });

  const m = s.model;
  const est = m ? estimateGpuMemory(m.config, eff) : null;
  return (
    <div className="page">
      <section>
        <div className="eyebrow">Models</div>
        <h1 className="display">Weights, formats and <i>engine configuration</i>.</h1>
        <p className="lede">Load bundled or local models, inspect their metadata and memory footprint, and rebuild the engine with different numerical formats and kernel strategies.</p>
      </section>
      {error && <div className="banner err">{error}</div>}
      <div className="grid cols-2">
        <div className="card">
          <h2>Available models</h2>
          {models.map((x) => (
            <div key={x.id} style={{ borderBottom: '1px solid var(--border)', padding: '10px 0' }}>
              <div className="row">
                <b>{x.name}</b>
                {x.kind === 'test' && <span className="badge cpu">test fixture</span>}
                {m?.manifest.name === x.id && <span className="badge gpu"><span className="dot" />loaded</span>}
                <span className="grow" />
                <button className="btn small" disabled={busy} onClick={() => void wrap(async () => manager.load(await loadModelFromUrl(x.path), prefer))} data-testid={`load-${x.id}`}>
                  Load
                </button>
              </div>
              <div className="small muted">{x.description}</div>
            </div>
          ))}
          <div className="row" style={{ marginTop: 12 }}>
            <label className="btn small">
              Load from files…
              <input type="file" multiple hidden accept=".json,.bin" onChange={(e) => {
                const files = [...(e.target.files ?? [])];
                void wrap(async () => manager.load(await loadModelFromFiles(files), prefer));
              }} />
            </label>
            <button className="btn small danger" disabled={!m || busy} onClick={() => manager.unload()} data-testid="unload">Unload</button>
            <span className="small faint">Select model.json + weights.bin + tokenizer.json produced by the converter.</span>
          </div>
        </div>

        <div className="card">
          <h2>Loaded model</h2>
          {!m ? <div className="muted">None</div> : (
            <dl className="kv" data-testid="model-meta">
              <dt>Name</dt><dd>{m.manifest.name}</dd>
              <dt>Description</dt><dd style={{ fontFamily: 'var(--sans)' }}>{m.manifest.description}</dd>
              <dt>Parameters</dt><dd data-testid="param-count">{m.manifest.parameterCount.toLocaleString()}</dd>
              <dt>Architecture</dt><dd>{m.manifest.architecture} (pre-LN decoder, tied embeddings)</dd>
              <dt>Config</dt><dd>vocab {m.config.vocabSize} · d {m.config.dModel} · layers {m.config.nLayers} · heads {m.config.nHeads} · ctx {m.config.contextLength} · ff {m.config.dFF}</dd>
              <dt>Stored dtype</dt><dd>{m.storedDType} · {fmtBytes(m.manifest.weights.byteLength)} on disk</dd>
              <dt>KV cache (f32)</dt><dd>{fmtBytes(kvCacheBytes(m.config))}</dd>
              <dt>Provenance</dt><dd>{JSON.stringify(m.manifest.provenance ?? {})}</dd>
            </dl>
          )}
        </div>
      </div>

      <div className="card">
        <h2>Engine configuration <span className="sub">applied when the model is (re)loaded</span></h2>
        <div className="grid cols-3">
          <div className="field">
            <label>Backend</label>
            <select value={prefer} onChange={(e) => setPrefer(e.target.value as 'webgpu' | 'cpu')} data-testid="backend-select">
              <option value="webgpu">WebGPU (falls back to CPU only if unavailable — shown in the UI)</option>
              <option value="cpu">CPU reference</option>
            </select>
          </div>
          <div className="field">
            <label>Weight format</label>
            <select value={eff.weightFormat} onChange={(e) => setOpts({ ...opts, weightFormat: e.target.value as WeightFormat })} data-testid="weight-format">
              <option value="f32">FP32</option>
              <option value="f16">FP16 storage (packed, portable)</option>
              <option value="f16native" disabled={!has('shader-f16')}>FP16 native loads {has('shader-f16') ? '' : '(needs shader-f16)'}</option>
              <option value="int8">INT8 per-channel (experimental)</option>
            </select>
          </div>
          <div className="field">
            <label>Matmul kernels</label>
            <select value={eff.matmul} onChange={(e) => setOpts({ ...opts, matmul: e.target.value as GpuEngineOptions['matmul'] })}>
              <option value="auto">auto: matvec (decode) + tiled (prefill)</option>
              <option value="tiled">tiled everywhere</option>
              <option value="naive">naive (baseline)</option>
            </select>
          </div>
          <div className="field">
            <label>Attention</label>
            <select value={eff.attention} onChange={(e) => setOpts({ ...opts, attention: e.target.value as 'fused' | 'unfused' })}>
              <option value="fused">fused (scores in workgroup memory)</option>
              <option value="unfused">unfused (scores / mask / softmax / AV)</option>
            </select>
          </div>
          <label className="row small"><input type="checkbox" checked={eff.fuseEpilogues} onChange={(e) => setOpts({ ...opts, fuseEpilogues: e.target.checked })} /> fuse bias / GELU / residual into matmul</label>
          <label className="row small"><input type="checkbox" disabled={!has('subgroups')} checked={eff.useSubgroups} onChange={(e) => setOpts({ ...opts, useSubgroups: e.target.checked })} /> subgroup reductions in LayerNorm {has('subgroups') ? '' : '(needs subgroups)'}</label>
          <label className="row small"><input type="checkbox" checked={tune} onChange={(e) => setTune(e.target.checked)} data-testid="autotune" /> autotune kernel workgroup shapes on this GPU (measured, cached per adapter)</label>
          <div className="field">
            <label>GPU memory budget <b>{fmtBytes(eff.budgetBytes)}</b></label>
            <input type="range" min={64} max={4096} step={64} value={eff.budgetBytes / 2 ** 20} onChange={(e) => setOpts({ ...opts, budgetBytes: +e.target.value * 2 ** 20 })} />
          </div>
        </div>
        {est && (
          <p className="small muted">
            Estimated GPU memory for this configuration: <b>{fmtBytes(est.totalBytes)}</b> (weights {fmtBytes(est.weightsBytes)}, KV cache {fmtBytes(est.kvCacheBytes)},
            activations {fmtBytes(est.activationsBytes)}, scratch {fmtBytes(est.scratchBytes)}).
            {est.totalBytes > eff.budgetBytes && <span className="status-fail"> Exceeds the budget — loading will be refused.</span>}
            {est.totalBytes > 512 * 2 ** 20 && est.totalBytes <= eff.budgetBytes && <span className="status-unsupported"> Large allocation on an integrated GPU shares system RAM.</span>}
          </p>
        )}
        {s.tuning && (
          <p className="small muted" data-testid="tuning">
            Autotuned ({s.tuning.fromCache ? 'cached' : 'measured'} with {s.tuning.timing}, {s.tuning.at.slice(0, 19)}): kernels decode={s.tuning.kernels.decode}, LM head={s.tuning.kernels.lmHead}, prefill={s.tuning.kernels.prefill}; matvec {s.tuning.matvec.WG_X}×{s.tuning.matvec.WG_Y},
            LM head {s.tuning.matvecBT.WG_X}×{s.tuning.matvecBT.WG_Y}, tiled {s.tuning.tiled.WG_X}×{s.tuning.tiled.WG_Y} (regs {s.tuning.tiled.TM}×{s.tuning.tiled.TN}, BK {s.tuning.tiled.BK}).
          </p>
        )}
        <button className="btn primary" disabled={busy || !m} onClick={() => void apply()} data-testid="apply-engine">Apply &amp; rebuild engine</button>
      </div>
    </div>
  );
}
